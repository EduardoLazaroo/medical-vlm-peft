"""
Computational Profiler for PEFT and VLM Training.
Tracks parameters, memory footprints, theoretical VRAM requirements, and latency.
"""

import os
import time
from typing import Any, Dict, Optional
import torch
import torch.nn as nn


class ModelProfiler:
    """
    Analyzes parameters, memory requirements, and execution speed of PyTorch models.
    """

    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

    def count_parameters(self) -> Dict[str, Any]:
        """Calculates total, trainable, and frozen parameter counts."""
        total_params = 0
        trainable_params = 0
        frozen_params = 0
        trainable_layers = []

        for name, param in self.model.named_parameters():
            num = param.numel()
            total_params += num
            if param.requires_grad:
                trainable_params += num
                trainable_layers.append((name, num))
            else:
                frozen_params += num

        trainable_pct = (trainable_params / total_params * 100.0) if total_params > 0 else 0.0

        # Memory calculations:
        # Assuming FP32 (4 bytes per param) for parameters
        model_size_mb = (total_params * 4) / (1024 * 1024)
        trainable_size_mb = (trainable_params * 4) / (1024 * 1024)

        # AdamW stores 2 states per trainable param (first and second moments) = 8 bytes
        # Gradients take 4 bytes per trainable param
        # Total optimizer + grad memory for trainable parameters: 12 bytes / param
        optimizer_overhead_mb = (trainable_params * 12) / (1024 * 1024)

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "trainable_pct": trainable_pct,
            "model_size_mb": model_size_mb,
            "trainable_size_mb": trainable_size_mb,
            "optimizer_overhead_mb": optimizer_overhead_mb,
            "num_trainable_tensors": len(trainable_layers),
        }

    def measure_latency(
        self,
        dummy_input: Any,
        num_warmup: int = 5,
        num_runs: int = 20,
        is_training: bool = False,
    ) -> Dict[str, float]:
        """
        Measures forward (and optionally backward) execution latency.
        """
        self.model.train() if is_training else self.model.eval()

        # Warmup
        with torch.set_grad_enabled(is_training):
            for _ in range(num_warmup):
                if isinstance(dummy_input, dict):
                    _ = self.model(**dummy_input)
                elif isinstance(dummy_input, (list, tuple)):
                    _ = self.model(*dummy_input)
                else:
                    _ = self.model(dummy_input)

        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        with torch.set_grad_enabled(is_training):
            for _ in range(num_runs):
                if isinstance(dummy_input, dict):
                    out = self.model(**dummy_input)
                elif isinstance(dummy_input, (list, tuple)):
                    out = self.model(*dummy_input)
                else:
                    out = self.model(dummy_input)

                if is_training and isinstance(out, torch.Tensor):
                    loss = out.sum()
                    loss.backward()

        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time
        avg_latency_ms = (elapsed / num_runs) * 1000.0

        peak_vram_mb = 0.0
        if torch.cuda.is_available() and self.device.type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

        return {
            "avg_latency_ms": avg_latency_ms,
            "throughput_samples_per_sec": (1000.0 / avg_latency_ms) if avg_latency_ms > 0 else 0.0,
            "peak_vram_mb": peak_vram_mb,
        }

