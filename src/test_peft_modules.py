"""Focused tests for LoRA injection and the controlled visual benchmark."""

import io
import unittest

import torch
import torch.nn as nn

from src.peft_modules import LoRALinear, configure_trainable_parameters, inject_lora
from src.profiler import ModelProfiler
from src.run_peft_benchmark import build_model


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(8, 24)
        self.attn.proj = nn.Linear(8, 8)


class LoRATests(unittest.TestCase):
    def test_injection_targets_exact_attention_paths(self):
        model = nn.Module()
        model.blocks = nn.ModuleList([AttentionBlock(), AttentionBlock()])
        model.patch_embed = nn.Module()
        model.patch_embed.proj = nn.Linear(8, 8)
        model.projection_head = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))

        paths = [
            "blocks.0.attn.qkv", "blocks.0.attn.proj",
            "blocks.1.attn.qkv", "blocks.1.attn.proj",
        ]
        injected = inject_lora(model, target_names=paths, r=2)

        self.assertEqual(
            list(injected),
            paths,
        )
        self.assertIsInstance(model.patch_embed.proj, nn.Linear)
        self.assertIsInstance(model.projection_head[0], nn.Linear)
        self.assertIsInstance(model.projection_head[1], nn.Linear)

    def test_unmatched_targets_do_not_partially_modify_model(self):
        model = AttentionBlock()
        with self.assertRaisesRegex(ValueError, "missing"):
            inject_lora(model, target_names=["attn.qkv", "missing"], r=2)
        self.assertIsInstance(model.attn.qkv, nn.Linear)
        with self.assertRaisesRegex(ValueError, "positive rank"):
            inject_lora(model, target_names=["attn.qkv"], r=0)
        with self.assertRaisesRegex(ValueError, "Explicit full paths"):
            inject_lora(model, r=2)
        self.assertIsInstance(model.attn.qkv, nn.Linear)

    def test_injection_preserves_dtype_and_initial_output(self):
        model = AttentionBlock().double().eval()
        x = torch.randn(3, 8, dtype=torch.float64)
        expected = model.attn.qkv(x)

        injected = inject_lora(
            model, target_names=["attn.qkv", "attn.proj"], r=2, lora_dropout=0.1
        )
        actual = model.attn.qkv(x)

        torch.testing.assert_close(actual, expected)
        self.assertEqual(injected["attn.qkv"].lora_A.dtype, torch.float64)
        self.assertEqual(injected["attn.qkv"].lora_B.device, x.device)
        self.assertFalse(injected["attn.qkv"].training)
        actual.sum().backward()
        self.assertIsNotNone(injected["attn.qkv"].lora_B.grad)
        self.assertIsNone(injected["attn.qkv"].weight.grad)

    def test_injection_after_model_moves_to_accelerator(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            self.skipTest("No CUDA or MPS accelerator available")

        model = AttentionBlock().to(device)
        injected = inject_lora(model, target_names=["attn.qkv", "attn.proj"], r=2)
        x = torch.randn(3, 8, device=device)
        model.attn.qkv(x).sum().backward()

        self.assertEqual(injected["attn.qkv"].lora_A.device.type, device.type)
        self.assertEqual(injected["attn.qkv"].lora_B.device.type, device.type)
        self.assertIsNotNone(injected["attn.qkv"].lora_B.grad)

    def test_merge_and_unmerge_preserve_eval_output(self):
        layer = LoRALinear(nn.Linear(8, 4), r=2, lora_alpha=4).eval()
        with torch.no_grad():
            layer.lora_B.normal_()
        x = torch.randn(3, 8)
        expected = layer(x)
        original_weight = layer.weight.clone()

        layer.merge()
        torch.testing.assert_close(layer(x), expected)
        layer.unmerge()
        torch.testing.assert_close(layer(x), expected)
        torch.testing.assert_close(layer.weight, original_weight)

    def test_merged_checkpoint_and_resume_training(self):
        layer = LoRALinear(nn.Linear(8, 4), r=2, lora_alpha=4).eval()
        with torch.no_grad():
            layer.lora_B.normal_()
        x = torch.randn(3, 8)
        expected = layer(x).detach()
        layer.merge()

        checkpoint = io.BytesIO()
        torch.save(layer.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = LoRALinear(nn.Linear(8, 4), r=2, lora_alpha=4).eval()
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        torch.testing.assert_close(restored(x), expected)

        layer.train()
        self.assertFalse(layer.merged)
        layer(x).sum().backward()
        self.assertIsNotNone(layer.lora_B.grad)
        with self.assertRaisesRegex(RuntimeError, "evaluation"):
            layer.merge()

    def test_explicit_targets_and_auxiliary_paths_do_not_unfreeze_other_towers(self):
        model = nn.Module()
        model.blocks = nn.ModuleList([AttentionBlock()])
        model.decoder_blocks = nn.ModuleList([AttentionBlock()])
        model.bert_encoder = nn.Module()
        model.bert_encoder.LayerNorm = nn.LayerNorm(8)
        inject_lora(
            model,
            target_names=["blocks.0.attn.qkv", "blocks.0.attn.proj"],
            r=2,
        )
        configure_trainable_parameters(model, mode="lora")
        self.assertIsInstance(model.decoder_blocks[0].attn.qkv, nn.Linear)
        self.assertFalse(model.bert_encoder.LayerNorm.weight.requires_grad)

    def test_benchmark_variants_share_backbone_without_extra_adapters(self):
        models = {}
        for mode, rank in (("full_ft", 0), ("adapters", 0), ("lora", 2)):
            torch.manual_seed(42)
            models[mode], targets = build_model(
                mode, lora_r=rank, embed_dim=8, depth=2, num_heads=2
            )
        self.assertEqual(len(targets), 4)
        self.assertFalse(any("adapter" in n for n, _ in models["full_ft"].named_parameters()))
        self.assertFalse(any("adapter" in n for n, _ in models["lora"].named_parameters()))
        self.assertTrue(any("adapter" in n for n, _ in models["adapters"].named_parameters()))

        x = torch.randn(2, 4, 8)
        with torch.no_grad():
            baseline = models["full_ft"](x)
            torch.testing.assert_close(models["adapters"](x), baseline)
            torch.testing.assert_close(models["lora"](x), baseline)

        for name, param in models["lora"].named_parameters():
            if "lora_" in name or "projection_head" in name or "norm" in name:
                self.assertTrue(param.requires_grad, name)
            else:
                self.assertFalse(param.requires_grad, name)

    def test_training_updates_only_the_selected_strategy(self):
        for mode, rank in (("full_ft", 0), ("adapters", 0), ("lora", 2)):
            with self.subTest(mode=mode):
                torch.manual_seed(42)
                model, _ = build_model(mode, lora_r=rank, embed_dim=8, depth=2, num_heads=2)
                backbone_weight = model.blocks[0].attn.qkv.weight
                original_weight = backbone_weight.detach().clone()
                if mode == "adapters":
                    adapted_weight = model.blocks[0].attn_adapter.D_fc2.weight
                elif mode == "lora":
                    adapted_weight = model.blocks[0].attn.qkv.lora_B
                else:
                    adapted_weight = backbone_weight
                original_adapted = adapted_weight.detach().clone()

                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                model(torch.randn(2, 4, 8)).square().mean().backward()
                optimizer.step()

                self.assertFalse(torch.equal(adapted_weight, original_adapted))
                if mode != "full_ft":
                    torch.testing.assert_close(backbone_weight, original_weight, rtol=0, atol=0)

    def test_adamw_estimate_distinguishes_states_and_gradients(self):
        model = nn.Linear(4, 2)
        counts = ModelProfiler(model).count_parameters()
        n = counts["trainable_params"]
        self.assertEqual(counts["optimizer_state_mb"], n * 8 / (1024 * 1024))
        self.assertEqual(counts["gradient_size_mb"], n * 4 / (1024 * 1024))
        self.assertEqual(counts["optimizer_overhead_mb"], n * 12 / (1024 * 1024))

    def test_profiler_measures_tuple_loss_and_sample_throughput(self):
        class TupleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 2)

            def forward(self, inputs):
                loss = self.linear(inputs).square().mean()
                return (loss, loss), None

        model = TupleModel().eval()
        profiler = ModelProfiler(model)
        inputs = torch.ones(8, 4)
        with self.assertRaisesRegex(ValueError, "loss_fn"):
            profiler.measure_latency(inputs, num_runs=1, is_training=True)
        result = profiler.measure_latency(
            inputs, num_warmup=1, num_runs=2, is_training=True,
            loss_fn=lambda output: sum(output[0]),
        )
        self.assertAlmostEqual(
            result["throughput_samples_per_sec"], 8 * 1000 / result["avg_latency_ms"]
        )
        self.assertIsNone(result["peak_vram_mb"])
        self.assertIsNone(model.linear.weight.grad)
        self.assertFalse(model.training)

    def test_profiler_synchronizes_available_mps(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS accelerator not available")
        model = nn.Linear(4, 2).to("mps")
        result = ModelProfiler(model, device="mps").measure_latency(
            torch.ones(3, 4, device="mps"), num_warmup=1, num_runs=2
        )
        self.assertGreater(result["throughput_samples_per_sec"], 0)
        self.assertIsNone(result["peak_vram_mb"])


if __name__ == "__main__":
    unittest.main()
