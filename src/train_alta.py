"""Single-GPU ALTA experiments using the original model and four losses."""

import argparse
import importlib.metadata
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, default_collate

from alta_repo.util.lr_sched import adjust_learning_rate
from src.alta_experiments import configure_alta_strategy
from src.provenance import TRAINING_FILES, directory_sha256, file_sha256, files_sha256
from src.validate_data import validate_splits


def collate_alta_examples(examples):
    """Keep the batch dimension when collating upstream ALTA samples."""
    values = default_collate(examples)
    if len(values) != 8:
        raise ValueError("ALTA samples must contain four views and four text tensors")
    names = ("img", "a_img", "l_img", "la_img", "inputs", "labels", "ids", "attention_mask")
    batch = dict(zip(names, values))
    for name in names[4:]:
        if batch[name].ndim != 3 or batch[name].shape[1] != 1:
            raise ValueError(f"{name} must have shape (batch, 1, tokens)")
        batch[name] = batch[name].squeeze(1)
    return batch


def normalize_optional_views(dataset):
    """Keep the upstream '-1' missing-view sentinel as a string after CSV loading."""
    for name in ("auxview_images_list", "last_images_list", "last_auxview_images_list"):
        values = getattr(dataset, name)
        if values.isna().any():
            raise ValueError("Optional image paths must use the '-1' sentinel when missing")
        setattr(dataset, name, values.astype(str))


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    accumulation: int = 1,
    mask_ratio: float = 0.75,
    use_amp: bool = False,
    epoch: int = 0,
    scheduler: Optional[Callable[[torch.optim.Optimizer, float], None]] = None,
) -> Dict[str, float]:
    """Train with four ALTA losses, including a partial accumulation window."""
    if accumulation <= 0 or not 0.0 < mask_ratio < 1.0:
        raise ValueError("accumulation must be positive and mask_ratio must be in (0, 1)")
    if use_amp and device.type != "cuda":
        raise ValueError("This experiment uses CUDA AMP")
    batches = len(loader)
    if batches == 0:
        raise ValueError("The training loader must not be empty")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    samples = 0
    optimizer_steps = 0
    window_samples = 0
    loss_totals = np.zeros(4, dtype=np.float64)

    for step, batch in enumerate(loader):
        if not isinstance(batch, dict) or not isinstance(batch.get("img"), torch.Tensor):
            raise ValueError("Each batch must contain an img tensor")
        batch_size = batch["img"].shape[0]
        if batch_size < 2:
            raise ValueError("A single-process contrastive batch needs at least two records")
        if scheduler is not None and step % accumulation == 0:
            scheduler(optimizer, epoch + step / batches)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.cuda.amp.autocast(enabled=use_amp):
            output = model(batch, mask_ratio=mask_ratio)
            losses = output[0]
            if not isinstance(losses, (tuple, list)) or len(losses) != 4:
                raise ValueError("ALTA must return its four component losses")
            if any(not isinstance(loss, torch.Tensor) or loss.ndim != 0 for loss in losses):
                raise ValueError("Each ALTA loss must be a scalar tensor")
            stacked_losses = torch.stack(losses)
            if not torch.isfinite(stacked_losses).all().item():
                raise FloatingPointError("A non-finite ALTA loss stopped training")
            loss = stacked_losses.sum() * batch_size
        scaler.scale(loss).backward()
        samples += batch_size
        window_samples += batch_size
        loss_totals += stacked_losses.detach().float().cpu().numpy() * batch_size

        if (step + 1) % accumulation == 0 or step + 1 == batches:
            scaler.unscale_(optimizer)
            parameters = [
                parameter for group in optimizer.param_groups
                for parameter in group["params"] if parameter.grad is not None
            ]
            if not parameters:
                raise RuntimeError("No trainable parameters received gradients")
            for parameter in parameters:
                parameter.grad.div_(window_samples)
            torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            window_samples = 0
            with torch.no_grad():
                for name in ("logit_scale", "logit_scale_local1", "logit_scale_local2", "logit_scale_local3"):
                    parameter = getattr(model, name, None)
                    if parameter is not None:
                        parameter.clamp_(0, math.log(100))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    report = {
        "samples": samples,
        "optimizer_steps": optimizer_steps,
        "seconds": elapsed,
        "samples_per_second": samples / elapsed,
        "loss_global": float(loss_totals[0] / samples),
        "loss_local": float(loss_totals[1] / samples),
        "loss_image_reconstruction": float(loss_totals[2] / samples),
        "loss_text_reconstruction": float(loss_totals[3] / samples),
    }
    if device.type == "cuda":
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        report["gpu_hours"] = elapsed / 3600.0
    return report


def _load_mrm_checkpoint(model: nn.Module, path: Path, trust_pickle: bool = False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=not trust_pickle)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError("The MRM checkpoint must contain a model state dictionary")
    weights = checkpoint["model"]
    prefixes = (
        "patch_embed.", "blocks.", "norm.", "bert_embed.", "decoder_embed.",
        "decoder_blocks.", "decoder_norm.", "decoder_pred.",
    )
    required = [
        name for name in model.state_dict()
        if (
            name.startswith(prefixes)
            and "adapter" not in name
        ) or name in {"cls_token", "pos_embed", "mask_token", "decoder_pos_embed"}
    ]
    missing = [name for name in required if name not in weights]
    if missing:
        raise ValueError(f"MRM checkpoint is missing {len(missing)} required backbone tensors")
    return model.load_state_dict(weights, strict=False)


def _worker_seed(_worker_id: int):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def main():
    parser = argparse.ArgumentParser(description="Run controlled ALTA experiments on one CUDA GPU.")
    for name in ("train", "valid", "test", "image-index", "mrm-checkpoint", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--strategy", choices=("frozen", "alta", "visual_full", "visual_lora"), required=True
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--trust-checkpoint-pickle", action="store_true",
        help="Allow pickle deserialization only for a checkpoint whose source you trust",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA is required for the unmodified ALTA training path")
    if args.batch_size < 2 or args.accumulation < 1 or args.epochs < 1:
        parser.error("Use batch-size >= 2, accumulation >= 1 and epochs >= 1")
    if not 0 <= args.warmup_epochs < args.epochs or args.workers < 0:
        parser.error("warmup-epochs must be less than epochs; workers must be non-negative")
    if (
        not all(math.isfinite(value) for value in (args.lr, args.min_lr, args.weight_decay))
        or args.lr <= 0 or not 0 <= args.min_lr <= args.lr or args.weight_decay < 0
    ):
        parser.error("Use a positive learning rate, a valid minimum rate and non-negative weight decay")
    if args.strategy == "visual_lora" and args.rank <= 0:
        parser.error("visual_lora requires a positive rank")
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
    split_report = validate_splits(split_paths, args.image_index.expanduser().resolve())
    if split_paths["train"].name != "train.csv":
        parser.error("The original ALTA loader expects the training file to be named train.csv")
    checkpoint_path = args.mrm_checkpoint.expanduser().resolve(strict=True)
    provenance = {
        "mrm_sha256": file_sha256(checkpoint_path),
        "cxrbert_sha256": directory_sha256(alta_dir / "BiomedVLP-CXR-BERT-specialized"),
        "image_index_sha256": file_sha256(args.image_index.expanduser().resolve()),
        "split_sha256": {name: file_sha256(path) for name, path in split_paths.items()},
        "training_code_sha256": files_sha256(project, TRAINING_FILES),
    }

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(alta_dir))
    os.chdir(alta_dir)
    from model import alta
    from pretrain_datasets import ALTADataset
    from timm.optim.optim_factory import param_groups_weight_decay

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model_args = SimpleNamespace(rank=0, world_size=1)
    model = alta(norm_pix_loss=True, args=model_args)
    checkpoint_report = _load_mrm_checkpoint(model, checkpoint_path, args.trust_checkpoint_pickle)
    strategy_report = configure_alta_strategy(
        model, args.strategy, lora_rank=args.rank if args.strategy == "visual_lora" else 0
    )
    model.to(device)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "batch_size": args.batch_size, "accumulation": args.accumulation,
        "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
        "lr": args.lr, "min_lr": args.min_lr, "weight_decay": args.weight_decay,
        "mask_ratio": 0.75, "norm_pix_loss": True, "amp": True,
        "optimizer": "AdamW", "betas": [0.9, 0.95], "workers": args.workers,
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "torchvision", "timm", "transformers", "pandas", "einops")
        },
    }
    config = {
        "strategy": args.strategy, "rank": args.rank if args.strategy == "visual_lora" else None,
        "protocol": protocol, "provenance": provenance,
        "seed": args.seed, "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
        "splits": split_report, "strategy_parameters": strategy_report,
        "checkpoint_missing_keys": checkpoint_report.missing_keys,
        "checkpoint_unexpected_keys": checkpoint_report.unexpected_keys,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")
    if args.strategy == "frozen":
        torch.save(
            {"model": model.state_dict(), "epoch": -1, "strategy": "frozen", "seed": args.seed,
             "rank": 0, "protocol": protocol, "provenance": provenance},
            output / "checkpoint-latest.pt",
        )
        print("Saved the frozen starting model without training.")
        return
    optimizer = torch.optim.AdamW(
        param_groups_weight_decay(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95)
    )
    dataset = ALTADataset(str(split_paths["train"].parent), is_train=True, args=model_args)
    normalize_optional_views(dataset)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=True, collate_fn=collate_alta_examples,
        worker_init_fn=_worker_seed, generator=generator,
    )
    if not len(loader):
        parser.error("The training split is smaller than the physical batch size")
    schedule_args = SimpleNamespace(
        warmup_epochs=args.warmup_epochs, epochs=args.epochs, lr=args.lr, min_lr=args.min_lr
    )
    with tempfile.TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", init_method="file://" + str(Path(rendezvous) / "store"), rank=0, world_size=1
        )
        try:
            for epoch in range(args.epochs):
                stats = train_one_epoch(
                    model, loader, optimizer, device, args.accumulation, use_amp=True,
                    epoch=epoch, scheduler=lambda opt, progress: adjust_learning_rate(opt, progress, schedule_args),
                )
                stats["epoch"] = epoch
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(stats, allow_nan=False) + "\n")
                temporary_checkpoint = output / "checkpoint.tmp"
                torch.save(
                    {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "epoch": epoch, "strategy": args.strategy, "seed": args.seed,
                     "rank": args.rank if args.strategy == "visual_lora" else 0,
                     "protocol": protocol, "provenance": provenance},
                    temporary_checkpoint,
                )
                os.replace(temporary_checkpoint, output / "checkpoint-latest.pt")
                print(json.dumps(stats, allow_nan=False))
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
