"""Tests for the external ALTA training loop and collator."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

from src.test_alta_experiments import TinyALTA
from src.train_alta import (
    _load_mrm_checkpoint, collate_alta_examples, normalize_optional_views,
    resolve_learning_rate, train_one_epoch,
)


class ToyLossModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, batch, mask_ratio):
        loss = self.weight * batch["img"].mean()
        return (loss, loss * 0, loss * 0, loss * 0), None, None


class ALTAOuterLoopTests(unittest.TestCase):
    def test_collator_preserves_one_sample_batch_dimension(self):
        sample = (torch.zeros(3, 2, 2),) * 4 + (torch.zeros(1, 128),) * 4
        batch = collate_alta_examples([sample])
        self.assertEqual(tuple(batch["ids"].shape), (1, 128))

    def test_numeric_missing_view_sentinels_are_normalized(self):
        class Dataset:
            auxview_images_list = pd.Series([-1, -1])
            last_images_list = pd.Series([-1, -1])
            last_auxview_images_list = pd.Series([-1, -1])

        dataset = Dataset()
        normalize_optional_views(dataset)
        self.assertEqual(dataset.auxview_images_list.tolist(), ["-1", "-1"])
        self.assertEqual(dataset.last_images_list.tolist(), ["-1", "-1"])

    def test_partial_accumulation_is_not_dropped(self):
        model = ToyLossModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loader = [{"img": torch.ones(2, 1)} for _ in range(3)]
        result = train_one_epoch(model, loader, optimizer, torch.device("cpu"), accumulation=2)
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual(result["samples"], 6)
        self.assertAlmostEqual(model.weight.item(), 0.8, places=5)
        self.assertIsNone(model.weight.grad)
        self.assertNotIn("peak_allocated_mib", result)

    def test_accumulation_weights_unequal_microbatches_by_sample_count(self):
        model = ToyLossModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loader = [
            {"img": torch.ones(2, 1)},
            {"img": torch.full((3, 1), 2.0)},
        ]
        train_one_epoch(model, loader, optimizer, torch.device("cpu"), accumulation=2)
        self.assertAlmostEqual(model.weight.item(), 0.84, places=5)

    def test_rejects_nonfinite_loss_and_single_record_batch(self):
        model = ToyLossModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            train_one_epoch(
                model, [{"img": torch.full((2, 1), float("nan"))}],
                optimizer, torch.device("cpu"),
            )
        with self.assertRaisesRegex(ValueError, "at least two"):
            train_one_epoch(
                model, [{"img": torch.ones(1, 1)}], optimizer, torch.device("cpu")
            )

    def test_pretrained_backbone_coverage_is_checked(self):
        source = TinyALTA()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "mrm.pth"
            state = source.state_dict()
            torch.save({"model": state}, checkpoint)
            _load_mrm_checkpoint(TinyALTA(), checkpoint)
            del state["blocks.0.attn.qkv.weight"]
            torch.save({"model": state}, checkpoint)
            with self.assertRaisesRegex(ValueError, "required backbone tensors"):
                _load_mrm_checkpoint(TinyALTA(), checkpoint)

    def test_resolve_learning_rate_scales_blr_or_uses_explicit_lr(self):
        self.assertAlmostEqual(resolve_learning_rate(None, 1.5e-4, 24, 4), 5.625e-5, places=12)
        self.assertAlmostEqual(resolve_learning_rate(3e-4, 1.5e-4, 2, 1), 3e-4, places=12)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            resolve_learning_rate(-1e-4, 1.5e-4, 2, 1)


if __name__ == "__main__":
    unittest.main()
