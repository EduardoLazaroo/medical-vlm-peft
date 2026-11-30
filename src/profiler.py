"""
Computational Profiler for PEFT and VLM Training.
Tracks parameters, memory footprints, theoretical VRAM requirements, and latency.
"""

import time
from typing import Any, Callable, Dict, Optional, TypedDict
import torch
import torch.nn as nn


class LatencyResult(TypedDict):
    avg_latency_ms: float
    throughput_samples_per_sec: float
    peak_vram_mb: Optional[float]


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

        # FP32 estimates only: two AdamW states and one gradient per trainable parameter.
        optimizer_state_mb = (trainable_params * 8) / (1024 * 1024)
        gradient_size_mb = (trainable_params * 4) / (1024 * 1024)
        optimizer_overhead_mb = optimizer_state_mb + gradient_size_mb

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "trainable_pct": trainable_pct,
            "model_size_mb": model_size_mb,
            "trainable_size_mb": trainable_size_mb,
            "optimizer_state_mb": optimizer_state_mb,
            "gradient_size_mb": gradient_size_mb,
            "optimizer_overhead_mb": optimizer_overhead_mb,
            "num_trainable_tensors": len(trainable_layers),
        }

    def measure_latency(
        self,
        dummy_input: Any,
        num_warmup: int = 5,
        num_runs: int = 20,
        is_training: bool = False,
        loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
        batch_size: Optional[int] = None,
    ) -> LatencyResult:
        """
        Measure inference or a supplied forward/backward loss, without optimizer steps.
        For dict/tuple inputs, pass batch_size explicitly. CPU/MPS has no CUDA peak.
        """
        if num_warmup < 0 or num_runs <= 0:
            raise ValueError("num_warmup must be non-negative and num_runs must be positive")
        if is_training and loss_fn is None:
            raise ValueError("A scalar loss_fn is required to profile training")
        if is_training and any(param.grad is not None for param in self.model.parameters()):
            raise ValueError("Clear existing gradients before profiling training")
        if batch_size is None:
            if not isinstance(dummy_input, torch.Tensor) or dummy_input.ndim == 0:
                raise ValueError("Provide batch_size for non-tensor or scalar inputs")
            batch_size = dummy_input.shape[0]
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        def synchronize():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elif self.device.type == "mps":
                torch.mps.synchronize()

        def step():
            if is_training:
                self.model.zero_grad(set_to_none=True)
            if isinstance(dummy_input, dict):
                out = self.model(**dummy_input)
            elif isinstance(dummy_input, (list, tuple)):
                out = self.model(*dummy_input)
            else:
                out = self.model(dummy_input)
            if is_training:
                if loss_fn is None:
                    raise ValueError("A scalar loss_fn is required to profile training")
                loss = loss_fn(out)
                if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                    raise ValueError("loss_fn must return a scalar tensor")
                if not torch.isfinite(loss):
                    raise ValueError("loss_fn returned a non-finite loss")
                loss.backward()

        training_states = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.train(is_training)
            with torch.set_grad_enabled(is_training):
                for _ in range(num_warmup):
                    step()
                synchronize()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                start_time = time.perf_counter()
                for _ in range(num_runs):
                    step()
                synchronize()
            avg_latency_ms = (time.perf_counter() - start_time) / num_runs * 1000.0
            peak_vram_mb = None
            if self.device.type == "cuda":
                peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
            return {
                "avg_latency_ms": avg_latency_ms,
                "throughput_samples_per_sec": batch_size * 1000.0 / avg_latency_ms,
                "peak_vram_mb": peak_vram_mb,
            }
        finally:
            if is_training:
                self.model.zero_grad(set_to_none=True)
            for module, training in training_states:
                module.training = training

