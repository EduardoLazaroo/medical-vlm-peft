"""Controlled visual alternatives while preserving the original ALTA baseline."""

import math
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn

from alta_repo.util.trainable_params import mark_only_ALTA_as_trainable
from src.peft_modules import inject_lora


class VisualBlockWithoutAdapters(nn.Module):
    """Reuse an ALTA block's backbone modules without its visual adapters."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.norm1 = block.norm1
        self.attn = block.attn
        self.ls1 = block.ls1
        self.drop_path1 = block.drop_path1
        self.norm2 = block.norm2
        self.mlp = block.mlp
        self.ls2 = block.ls2
        self.drop_path2 = block.drop_path2

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        attention = self.ls1(self.attn(self.norm1(x), attention_mask=attention_mask))
        x = x + self.drop_path1(attention)
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))


def configure_alta_strategy(
    model: nn.Module,
    strategy: str,
    lora_rank: int = 0,
    lora_alpha: Optional[float] = None,
    lora_dropout: float = 0.0,
    lora_scope: str = "attn",
) -> Dict[str, Union[str, int, float, Optional[str], List[str]]]:
    """Configure an ALTA instance after loading the shared starting checkpoint.

    ``alta`` uses the original trainable-parameter policy in both encoders.
    ``visual_full`` and ``visual_lora`` remove only visual adapters and keep the
    original text/auxiliary policy. ``frozen`` retains the original topology.
    ``lora_scope`` selects ``"attn"`` (QKV and output projection) or
    ``"attn_mlp"`` (attention projections plus visual MLP ``fc1``/``fc2``).
    """
    if strategy not in {"alta", "visual_full", "visual_lora", "frozen"}:
        raise ValueError(f"Unknown ALTA strategy: {strategy}")
    if lora_scope not in {"attn", "attn_mlp"}:
        raise ValueError(f"Unknown LoRA scope: {lora_scope}")
    if strategy == "visual_lora":
        if isinstance(lora_rank, bool) or not isinstance(lora_rank, int) or lora_rank <= 0:
            raise ValueError("visual_lora requires a positive rank")
        if lora_alpha is None:
            lora_alpha = 2.0 * lora_rank
        if not math.isfinite(lora_alpha) or lora_alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")
        if not 0.0 <= lora_dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1)")
    elif lora_rank != 0 or lora_alpha is not None or lora_dropout != 0.0 or lora_scope != "attn":
        raise ValueError("LoRA configuration is only valid for visual_lora")

    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        raise ValueError("The model must contain the original ALTA visual blocks")
    block_components = (
        "norm1", "attn", "ls1", "drop_path1", "norm2", "mlp", "ls2",
        "drop_path2", "attn_adapter", "mlp_adapter",
    )
    if not all(
        all(isinstance(getattr(block, name, None), nn.Module) for name in block_components)
        for block in blocks
    ):
        raise ValueError("Each visual block must have the original ALTA components")
    if not all(
        isinstance(getattr(adapter, "D_fc2", None), nn.Linear)
        for block in blocks
        for adapter in (block.attn_adapter, block.mlp_adapter)
    ):
        raise ValueError("Visual adapters must have the original output projections")
    for name in ("patch_embed", "norm", "bert_encoder", "decoder_blocks"):
        if not isinstance(getattr(model, name, None), nn.Module):
            raise ValueError(f"The ALTA model is missing {name}")
    text_names = [name for name, _ in model.bert_encoder.named_parameters()]
    if not any("attn_adapter" in name for name in text_names) or not any(
        "mlp_adapter" in name for name in text_names
    ):
        raise ValueError("The ALTA text encoder must retain both original adapter types")

    if strategy in {"visual_full", "visual_lora"}:
        for block in blocks:
            for adapter in (block.attn_adapter, block.mlp_adapter):
                if torch.count_nonzero(adapter.D_fc2.weight).item() or (
                    adapter.D_fc2.bias is not None
                    and torch.count_nonzero(adapter.D_fc2.bias).item()
                ):
                    raise ValueError(
                        "Visual adapters must have zero output before comparison; "
                        "use a shared pre-adaptation checkpoint"
                    )
        if strategy == "visual_lora":
            for block in blocks:
                if not isinstance(block.attn.qkv, nn.Linear) or not isinstance(
                    block.attn.proj, nn.Linear
                ):
                    raise ValueError("Visual attention projections must be linear layers")
                if lora_scope == "attn_mlp" and (
                    not isinstance(getattr(block.mlp, "fc1", None), nn.Linear)
                    or not isinstance(getattr(block.mlp, "fc2", None), nn.Linear)
                ):
                    raise ValueError("Visual MLP projections must be linear layers for attn_mlp")
        model.blocks = nn.ModuleList(VisualBlockWithoutAdapters(block) for block in blocks)

    if strategy == "frozen":
        for parameter in model.parameters():
            parameter.requires_grad = False
    else:
        mark_only_ALTA_as_trainable(model)

    targets: List[str] = []
    if strategy == "visual_full":
        for module in (model.patch_embed, model.blocks, model.norm):
            for parameter in module.parameters():
                parameter.requires_grad = True
    elif strategy == "visual_lora":
        if lora_alpha is None:
            raise RuntimeError("LoRA alpha was not configured")
        targets = [
            f"blocks.{index}.attn.{name}"
            for index in range(len(model.blocks))
            for name in ("qkv", "proj")
        ]
        if lora_scope == "attn_mlp":
            targets.extend(
                f"blocks.{index}.mlp.{name}"
                for index in range(len(model.blocks))
                for name in ("fc1", "fc2")
            )
        injected = inject_lora(
            model, target_names=targets, r=lora_rank,
            lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        )
        for layer in injected.values():
            layer.lora_A.requires_grad = True
            layer.lora_B.requires_grad = True

    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "strategy": strategy,
        "lora_scope": lora_scope if strategy == "visual_lora" else None,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100.0 * trainable / total if total else 0.0,
        "trainable_names": trainable_names,
        "lora_targets": targets,
    }
