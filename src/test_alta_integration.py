"""Synthetic integration test for the untouched ALTA implementation."""

import importlib.util
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from src.alta_experiments import configure_alta_strategy
from src.evaluate_alta import evaluate_model
from src.train_alta import normalize_optional_views, train_one_epoch


HAS_EXPERIMENT_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("transformers", "einops", "pandas")
)


@unittest.skipUnless(HAS_EXPERIMENT_DEPS, "Install requirements-experiment.txt")
class ALTASyntheticIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import BertTokenizer

        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        previous_cwd = os.getcwd()
        cls.addClassCleanup(os.chdir, previous_cwd)
        os.chdir(cls.temp.name)
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "alta_repo"))
        cls.addClassCleanup(sys.path.remove, str(root / "alta_repo"))

        bert_dir = Path("BiomedVLP-CXR-BERT-specialized")
        bert_dir.mkdir()
        vocab = bert_dir / "vocab.txt"
        vocab.write_text(
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nnormal\nchest\n", encoding="utf-8"
        )
        BertTokenizer(vocab_file=str(vocab)).save_pretrained(str(bert_dir))
        tokenizer_config = bert_dir / "tokenizer_config.json"
        tokenizer_settings = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        tokenizer_settings["tokenizer_class"] = "CXRBertTokenizer"
        tokenizer_config.write_text(json.dumps(tokenizer_settings), encoding="utf-8")
        import cxrbert
        config = cxrbert.CXRBertConfig(
            vocab_size=7, hidden_size=16, num_hidden_layers=1,
            num_attention_heads=4, intermediate_size=32,
            max_position_embeddings=128, projection_size=128,
        )
        cxrbert.CXRBertModel(config).save_pretrained(str(bert_dir))
        import model
        import pretrain_datasets
        cls.alta_class = model.ALTA
        cls.dataset_class = pretrain_datasets.ALTADataset
        cls.tokenizer_class = pretrain_datasets.CXRBertTokenizer

        if dist.is_initialized():
            raise RuntimeError("The synthetic integration test requires an isolated process group")
        dist.init_process_group(
            "gloo", init_method="file://" + str(Path(cls.temp.name) / "rendezvous"),
            rank=0, world_size=1,
        )
        cls.addClassCleanup(dist.destroy_process_group)

    def test_upstream_dataset_accepts_all_missing_optional_views(self):
        from PIL import Image

        image_path = Path(self.temp.name) / "image.png"
        Image.new("RGB", (16, 16), color="white").save(image_path)
        csv_path = Path(self.temp.name) / "train.csv"
        fields = (
            "image_path", "auxview_image_path", "last_image_path",
            "last_auxview_image_path", "report",
        )
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerow({
                "image_path": str(image_path), "auxview_image_path": "-1",
                "last_image_path": "-1", "last_auxview_image_path": "-1",
                "report": "normal chest",
            })
        dataset = self.dataset_class(self.temp.name, is_train=True, args=SimpleNamespace())
        normalize_optional_views(dataset)
        sample = dataset[0]
        self.assertEqual(tuple(sample[0].shape), (3, 448, 448))
        self.assertEqual(torch.count_nonzero(sample[1]).item(), 0)

    def test_original_and_visual_variants_run_four_losses_and_backward(self):
        ids = torch.zeros(2, 128, dtype=torch.long)
        ids[:, :4] = torch.tensor([2, 5, 6, 3])
        labels = torch.full_like(ids, -100)
        labels[:, 1] = ids[:, 1]
        masked = ids.clone()
        masked[:, 1] = 4
        batch = {
            "img": torch.randn(2, 3, 448, 448),
            "a_img": torch.randn(2, 3, 224, 224),
            "l_img": torch.randn(2, 3, 224, 224),
            "la_img": torch.randn(2, 3, 224, 224),
            "inputs": masked, "labels": labels, "ids": ids,
            "attention_mask": (ids != 0).long(),
        }
        for strategy in ("alta", "visual_full", "visual_lora"):
            with self.subTest(strategy=strategy):
                torch.manual_seed(42)
                network = self.alta_class(
                    embed_dim=16, depth=1, num_heads=4, decoder_embed_dim=16,
                    decoder_depth=1, decoder_num_heads=4,
                    args=SimpleNamespace(rank=0, world_size=1),
                )
                # The upstream missing token is FP16 for CUDA autocast.
                network.missing_token = torch.nn.Parameter(network.missing_token.detach().float())
                configure_alta_strategy(
                    network, strategy, lora_rank=2 if strategy == "visual_lora" else 0
                )
                losses, _, _ = network(batch)
                self.assertEqual(len(losses), 4)
                self.assertTrue(all(torch.isfinite(loss).item() for loss in losses))
                sum(losses).backward()
                self.assertTrue(any(p.grad is not None for p in network.parameters() if p.requires_grad))
                optimizer = torch.optim.AdamW(
                    [p for p in network.parameters() if p.requires_grad], lr=1e-4
                )
                stats = train_one_epoch(
                    network, [batch], optimizer, torch.device("cpu"), accumulation=2
                )
                self.assertEqual(stats["optimizer_steps"], 1)

    def test_real_alta_features_and_lora_checkpoint_with_synthetic_inputs(self):
        torch.manual_seed(42)
        network = self.alta_class(
            embed_dim=16, depth=1, num_heads=4, decoder_embed_dim=16,
            decoder_depth=1, decoder_num_heads=4, args=SimpleNamespace(rank=0, world_size=1),
        )
        configure_alta_strategy(network, "visual_lora", lora_rank=2)
        checkpoint = io.BytesIO()
        torch.save({"model": network.state_dict()}, checkpoint)
        checkpoint.seek(0)
        restored = self.alta_class(
            embed_dim=16, depth=1, num_heads=4, decoder_embed_dim=16,
            decoder_depth=1, decoder_num_heads=4, args=SimpleNamespace(rank=0, world_size=1),
        )
        configure_alta_strategy(restored, "visual_lora", lora_rank=2)
        restored.load_state_dict(torch.load(checkpoint, weights_only=True)["model"], strict=True)
        tokenizer = self.tokenizer_class.from_pretrained("./BiomedVLP-CXR-BERT-specialized")
        loader = [{
            "images": torch.randn(2, 3, 224, 224),
            "reports": ["normal chest", "chest normal"],
            "studies": [("p1", "s1"), ("p2", "s2")],
            "patients": ["p1", "p2"],
        }]
        # The original feature method calls .cuda(); this patch is limited to the CPU smoke test.
        with patch.object(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor):
            metrics, ranks = evaluate_model(restored, loader, tokenizer, torch.device("cpu"))
        self.assertIn("i2t_recall@5", metrics)
        self.assertIn("t2i_recall@5", metrics)
        self.assertEqual(len(ranks), 2)


if __name__ == "__main__":
    unittest.main()
