"""
PEFT Modules for Medical Vision-Language Alignment (ALTA + LoRA / Adapters).
Implements Low-Rank Adaptation (LoRA), Bottleneck Adapters, and parameter lifecycle utilities.
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) implementation for Linear layers.
    Replaces nn.Linear without nesting modules, parameterizing weight updates as:
        W = W0 + (alpha / r) * B * A,
    where W0 is frozen, A ~ N(0, sigma^2), and B is initialized to 0.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        # Clone and freeze base weight and bias (no nested submodules)
        self.weight = nn.Parameter(base_linear.weight.data.clone(), requires_grad=False)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.data.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        if r > 0:
            self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, self.bias)
        if self.r > 0 and not self.merged:
            lora_out = self.lora_dropout(x) @ self.lora_A.t()
            lora_out = lora_out @ self.lora_B.t()
            return result + lora_out * self.scaling
        return result

    def merge(self):
        """Merges LoRA weights into base weights for zero-overhead inference."""
        if self.r > 0 and not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data += delta_w
            self.merged = True

    def unmerge(self):
        """Unmerges LoRA weights to restore base weights for further training."""
        if self.r > 0 and self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data -= delta_w
            self.merged = False


def inject_lora(
    model: nn.Module,
    target_names: Optional[List[str]] = None,
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
) -> Dict[str, LoRALinear]:
    """
    Recursively scans model modules and replaces nn.Linear matching target_names with LoRALinear.
    By default targets attention projection layers ('qkv', 'proj').
    Collects replacement targets first to prevent iteration tree mutations.
    """
    if target_names is None:
        target_names = ["qkv", "proj"]

    replacements: List[Tuple[nn.Module, str, nn.Linear]] = []
    for parent_name, module in model.named_modules():
        for child_name, child_module in module.named_children():
            if isinstance(child_module, nn.Linear) and not isinstance(child_module, LoRALinear):
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                if any(t in child_name.lower() or t in full_name.lower() for t in target_names):
                    replacements.append((module, child_name, child_module))

    injected: Dict[str, LoRALinear] = {}
    for parent_module, child_name, old_linear in replacements:
        lora_layer = LoRALinear(
            base_linear=old_linear,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        setattr(parent_module, child_name, lora_layer)
        injected[child_name] = lora_layer

    return injected


def configure_trainable_parameters(
    model: nn.Module,
    mode: str = "lora",
    extra_trainable: Optional[List[str]] = None,
) -> Dict[str, int]:
    """
    Configures parameter requires_grad flags according to experimental mode:
    - 'full_ft': all parameters trainable
    - 'adapters': only adapters and auxiliary heads trainable (ALTA style)
    - 'lora': only LoRA parameters (lora_A, lora_B) and auxiliary heads trainable
    - 'frozen': completely frozen
    """
    if extra_trainable is None:
        extra_trainable = [
            "head",
            "norm",
            "Norm",
            "logit_scale",
            "cls_token",
            "temporal_embedding",
            "view_embedding",
            "decoder_embed",
            "mask_token",
            "decoder_pred",
            "projection_head",
        ]

    trainable_count = 0
    frozen_count = 0

    for name, param in model.named_parameters():
        if mode == "full_ft":
            param.requires_grad = True
        elif mode == "adapters":
            is_trainable = any(key in name for key in extra_trainable + ["adapter", "Adapter"])
            param.requires_grad = is_trainable
        elif mode == "lora":
            is_lora = "lora_A" in name or "lora_B" in name
            is_aux = any(key in name for key in extra_trainable)
            param.requires_grad = is_lora or is_aux
        elif mode == "frozen":
            param.requires_grad = False
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if param.requires_grad:
            trainable_count += param.numel()
        else:
            frozen_count += param.numel()

    total = trainable_count + frozen_count
    return {
        "trainable_params": trainable_count,
        "frozen_params": frozen_count,
        "total_params": total,
        "trainable_pct": (trainable_count / total * 100.0) if total > 0 else 0.0,
    }
