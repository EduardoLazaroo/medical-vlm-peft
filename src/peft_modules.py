"""
PEFT Modules for Medical Vision-Language Alignment (ALTA + LoRA / Adapters).
Implements Low-Rank Adaptation (LoRA), Bottleneck Adapters, and parameter lifecycle utilities.
"""

import math
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) implementation for Linear layers.
    Replaces nn.Linear without nesting modules, parameterizing weight updates as:
        W = W0 + (alpha / r) * B * A,
    where W0 is frozen, A uses Kaiming-uniform initialization, and B starts at 0.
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
        if isinstance(r, bool) or not isinstance(r, int) or r < 0:
            raise ValueError("LoRA rank must be non-negative")
        if not math.isfinite(lora_alpha) or lora_alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        # Clone and freeze base weight and bias (no nested submodules)
        self.weight = nn.Parameter(base_linear.weight.detach().clone(), requires_grad=False)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        if not 0.0 <= lora_dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1)")
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        if r > 0:
            self.lora_A = nn.Parameter(base_linear.weight.new_empty(r, self.in_features))
            self.lora_B = nn.Parameter(base_linear.weight.new_zeros(self.out_features, r))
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

    @torch.no_grad()
    def merge(self):
        """Merge the update for evaluation; checkpoints remain unmerged."""
        if self.training:
            raise RuntimeError("Switch the LoRA layer to evaluation mode before merging")
        if self.r > 0 and not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.add_(delta_w)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """Unmerges LoRA weights to restore base weights for further training."""
        if self.r > 0 and self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.sub_(delta_w)
            self.merged = False

    def train(self, mode: bool = True):
        if mode and self.merged:
            self.unmerge()
        return super().train(mode)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.merged:
            with torch.no_grad():
                weight = self.weight - (self.lora_B @ self.lora_A) * self.scaling
            destination[prefix + "weight"] = weight if keep_vars else weight.detach()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        if self.merged:
            self.unmerge()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )


def inject_lora(
    model: nn.Module,
    target_names: Optional[List[str]] = None,
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
) -> Dict[str, LoRALinear]:
    """
    Replace explicitly named linear modules. Names are complete paths relative
    to ``model``; this avoids accidentally adapting a decoder or text encoder.
    Every requested target must exist before the model is changed.
    """
    if not target_names or any(not name for name in target_names):
        raise ValueError("Explicit full paths for LoRA targets are required")
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0:
        raise ValueError("LoRA injection requires a positive rank")
    if not math.isfinite(lora_alpha) or lora_alpha <= 0:
        raise ValueError("LoRA alpha must be finite and positive")
    if not 0.0 <= lora_dropout < 1.0:
        raise ValueError("LoRA dropout must be in [0, 1)")

    replacements: List[Tuple[str, nn.Module, str, nn.Linear]] = []
    matched_targets = set()
    for parent_name, module in model.named_modules():
        for child_name, child_module in module.named_children():
            if isinstance(child_module, nn.Linear):
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                if full_name in target_names:
                    replacements.append((full_name, module, child_name, child_module))
                    matched_targets.add(full_name)

    unmatched = [target for target in target_names if target not in matched_targets]
    if unmatched:
        raise ValueError(f"No linear layer matched LoRA targets: {', '.join(unmatched)}")

    injected: Dict[str, LoRALinear] = {}
    for full_name, parent_module, child_name, old_linear in replacements:
        lora_layer = LoRALinear(
            base_linear=old_linear,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        lora_layer.train(old_linear.training)
        setattr(parent_module, child_name, lora_layer)
        injected[full_name] = lora_layer

    return injected


def configure_trainable_parameters(
    model: nn.Module,
    mode: str = "lora",
    extra_trainable: Optional[List[str]] = None,
) -> Dict[str, Union[int, float]]:
    """
    Configures parameter requires_grad flags according to experimental mode:
    - 'full_ft': all parameters of the supplied model trainable
    - 'adapters': adapter parameters and explicitly named auxiliary modules
    - 'lora': LoRA parameters and explicitly named auxiliary modules
    - 'frozen': completely frozen
    Auxiliary names must be full parameter or module paths, not substrings.
    For the original ALTA policy, use its own trainable-parameter function.
    """
    if mode not in {"full_ft", "adapters", "lora", "frozen"}:
        raise ValueError(f"Unknown mode: {mode}")
    extra_trainable = extra_trainable or []
    parameters = list(model.named_parameters())

    def matches_path(name: str, path: str) -> bool:
        return name == path or name.startswith(path + ".")

    unmatched = [
        path for path in extra_trainable
        if not path or not any(matches_path(name, path) for name, _ in parameters)
    ]
    if unmatched:
        raise ValueError(f"No parameters matched auxiliary paths: {', '.join(unmatched)}")

    def is_adapter(name: str) -> bool:
        return any(part == "adapter" or part.endswith("_adapter") for part in name.split("."))

    def is_lora(name: str) -> bool:
        return name.split(".")[-1] in {"lora_A", "lora_B"}

    if mode == "adapters" and not any(is_adapter(name) for name, _ in parameters):
        raise ValueError("Adapter mode requires adapter parameters")
    if mode == "lora" and not any(is_lora(name) for name, _ in parameters):
        raise ValueError("LoRA mode requires injected LoRA parameters")

    trainable_count = 0
    frozen_count = 0

    for name, param in parameters:
        if mode == "full_ft":
            param.requires_grad = True
        elif mode == "adapters":
            param.requires_grad = is_adapter(name) or any(
                matches_path(name, path) for path in extra_trainable
            )
        elif mode == "lora":
            param.requires_grad = is_lora(name) or any(
                matches_path(name, path) for path in extra_trainable
            )
        elif mode == "frozen":
            param.requires_grad = False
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
