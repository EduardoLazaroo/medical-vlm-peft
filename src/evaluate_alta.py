"""Evaluate current-frontal-image/report retrieval from ALTA checkpoints."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from src.alta_experiments import configure_alta_strategy
from src.metrics import compute_category_precision, compute_retrieval_ranks, summarize_retrieval_ranks
from src.provenance import (
    EVALUATION_FILES, TRAINING_FILES, directory_sha256, file_sha256, files_sha256,
)
from src.validate_data import validate_splits


class StudyDataset(Dataset):
    def __init__(self, path: Path, category_column: str = ""):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            self.rows = list(csv.DictReader(stream))
        if category_column and any(not row.get(category_column, "").strip() for row in self.rows):
            raise ValueError("The requested category column must be present for every record")
        self.category_column = category_column
        self.transform = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4785], std=[0.2834]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["image_path"]) as image:
            pixels = self.transform(image.convert("RGB"))
        patient, study = row["subject_id"].strip(), row["study_id"].strip()
        category = row[self.category_column].strip() if self.category_column else None
        return pixels, row["report"], (patient, study), patient, category


def collate_studies(examples):
    images, reports, studies, patients, categories = zip(*examples)
    if any((value is None) != (categories[0] is None) for value in categories):
        raise ValueError("Category labels must be supplied for every study or none")
    return {
        "images": torch.stack(images),
        "reports": list(reports),
        "studies": list(studies),
        "patients": list(patients),
        "categories": list(categories) if categories[0] is not None else None,
    }


def evaluate_model(
    model: nn.Module, loader: Iterable, tokenizer, device: torch.device,
    category_ranks: Tuple[int, ...] = (5, 10, 100),
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    """Evaluate exact-study Recall@K; raw reports are never returned."""
    model.eval()
    image_embeddings = []
    text_embeddings = []
    studies = []
    patients = []
    categories = []
    category_mode = None
    with torch.inference_mode():
        for batch in loader:
            tokenized = tokenizer(
                batch["reports"], padding="max_length", max_length=128,
                truncation=True, return_tensors="pt",
            )
            tokenized = {name: value.to(device) for name, value in tokenized.items()}
            image_embeddings.append(model.forward_img_feature(batch["images"].to(device), 1).cpu())
            text_embeddings.append(model.forward_txt_feature_single(tokenized).cpu())
            studies.extend(batch["studies"])
            patients.extend(batch["patients"])
            batch_categories = batch.get("categories")
            if category_mode is None:
                category_mode = batch_categories is not None
            if category_mode != (batch_categories is not None):
                raise ValueError("Category labels must be supplied for every batch or none")
            if batch_categories is not None:
                categories.extend(batch_categories)
    if not studies:
        raise ValueError("The evaluation loader must not be empty")
    images = torch.cat(image_embeddings)
    texts = torch.cat(text_embeddings)
    ranks = compute_retrieval_ranks(images, texts, image_ids=studies, text_ids=studies)
    metrics = summarize_retrieval_ranks(ranks)
    if category_mode:
        category_metrics = compute_category_precision(
            images, texts, categories, categories, ranks=category_ranks
        )
        metrics.update({f"i2t_category_{key}": value for key, value in category_metrics.items()})
    private_ranks = [
        {
            "patient_id": patient, "study_id": study[1],
            "i2t_rank": int(i2t), "t2i_rank": int(t2i),
        }
        for patient, study, i2t, t2i in zip(patients, studies, ranks["i2t"], ranks["t2i"])
    ]
    return metrics, private_ranks


def main():
    parser = argparse.ArgumentParser(description="Evaluate an ALTA checkpoint on validated splits.")
    for name in ("train", "valid", "test", "image-index", "checkpoint", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument(
        "--confirm-final-protocol", action="store_true",
        help="Confirm that the rank, margin and analysis were fixed before testing",
    )
    parser.add_argument(
        "--strategy", choices=("frozen", "alta", "visual_full", "visual_lora"), required=True
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-scope", choices=("attn", "attn_mlp"), default="attn")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--category-column", default="",
        help="Optional single-category column for separate image-to-text P@5/10/100",
    )
    parser.add_argument(
        "--trust-checkpoint-pickle", action="store_true",
        help="Allow pickle deserialization only for a checkpoint whose source you trust",
    )
    parser.add_argument(
        "--save-private-ranks", action="store_true",
        help="Save patient/study identifiers and per-query ranks outside the repository",
    )
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_protocol:
        parser.error("Confirm the final protocol before evaluating the held-out test split")
    if not torch.cuda.is_available():
        parser.error("CUDA is required by the original ALTA image feature method")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers non-negative")
    if args.strategy == "visual_lora" and args.rank <= 0:
        parser.error("visual_lora requires a positive rank")
    if args.strategy != "visual_lora" and args.lora_scope != "attn":
        parser.error("--lora-scope is only valid for visual_lora")
    project = Path(__file__).resolve().parents[1]
    alta_dir = project / "alta_repo"
    if not (alta_dir / "BiomedVLP-CXR-BERT-specialized").is_dir():
        parser.error("Place the authorized CXR-BERT files in alta_repo/BiomedVLP-CXR-BERT-specialized")
    output = args.output_dir.expanduser().resolve()
    if output == project or project in output.parents:
        parser.error("Choose a new output directory outside the repository")
    if output.exists():
        parser.error("The output directory must not already exist")
    split_paths = {
        "train": args.train.expanduser().resolve(),
        "valid": args.valid.expanduser().resolve(),
        "test": args.test.expanduser().resolve(),
    }
    validate_splits(split_paths, args.image_index.expanduser().resolve())
    checkpoint_path = args.checkpoint.expanduser().resolve(strict=True)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=not args.trust_checkpoint_pickle
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a model state dictionary")
    if "strategy" in checkpoint and checkpoint["strategy"] != args.strategy:
        raise ValueError("Checkpoint strategy does not match the requested strategy")
    if args.strategy == "visual_lora" and "rank" in checkpoint and checkpoint["rank"] != args.rank:
        raise ValueError("Checkpoint LoRA rank does not match the requested rank")
    if (
        args.strategy == "visual_lora"
        and "lora_scope" in checkpoint
        and checkpoint["lora_scope"] != args.lora_scope
    ):
        raise ValueError("Checkpoint LoRA scope does not match the requested lora_scope")
    provenance = checkpoint.get("provenance")
    protocol = checkpoint.get("protocol")
    if provenance is not None:
        current = {
            "cxrbert_sha256": directory_sha256(alta_dir / "BiomedVLP-CXR-BERT-specialized"),
            "image_index_sha256": file_sha256(args.image_index.expanduser().resolve()),
            "split_sha256": {name: file_sha256(path) for name, path in split_paths.items()},
            "training_code_sha256": files_sha256(project, TRAINING_FILES),
        }
        if not isinstance(provenance, dict) or any(
            provenance.get(name) != value for name, value in current.items()
        ):
            raise ValueError("Evaluation inputs do not match checkpoint provenance")
    if args.save_private_ranks and (
        not isinstance(checkpoint.get("seed"), int)
        or not isinstance(provenance, dict)
        or not isinstance(protocol, dict)
    ):
        parser.error("Private ranks for paired analysis require a checkpoint from train_alta")
    weights = checkpoint.get("model", checkpoint)
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint model state must be a dictionary")

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(alta_dir))
    os.chdir(alta_dir)
    from model import alta
    from pretrain_datasets import CXRBertTokenizer

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model = alta(norm_pix_loss=True)
    configure_alta_strategy(
        model,
        args.strategy,
        lora_rank=args.rank if args.strategy == "visual_lora" else 0,
        lora_scope=args.lora_scope if args.strategy == "visual_lora" else "attn",
    )
    model.load_state_dict(weights, strict=True)
    model.to(device)
    tokenizer = CXRBertTokenizer.from_pretrained("./BiomedVLP-CXR-BERT-specialized")
    loader = DataLoader(
        StudyDataset(split_paths[args.split], args.category_column),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=collate_studies,
    )
    metrics, private_ranks = evaluate_model(model, loader, tokenizer, device)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "split": args.split,
        "strategy": args.strategy,
        "lora_scope": args.lora_scope if args.strategy == "visual_lora" else None,
        "queries": len(private_ranks),
        "metrics": metrics,
        "protocol": "exact-study recall; current frontal image; optional separate category P@K",
        "category_column": args.category_column or None,
        "current_inputs_match_checkpoint": provenance is not None,
    }
    (output / "retrieval.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if args.save_private_ranks:
        private_file = output / "private-ranks.json"
        descriptor = os.open(private_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                {"seed": checkpoint.get("seed"), "strategy": args.strategy,
                 "rank": args.rank if args.strategy == "visual_lora" else 0,
                 "lora_scope": args.lora_scope if args.strategy == "visual_lora" else "attn",
                 "split": args.split, "provenance": provenance,
                 "evaluation_code_sha256": files_sha256(project, EVALUATION_FILES),
                 "training_protocol": protocol, "queries": private_ranks},
                stream, allow_nan=False,
            )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
