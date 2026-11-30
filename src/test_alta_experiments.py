"""Tests for preserving the ALTA baseline and controlling its visual variants."""

import copy
import unittest

import torch
import torch.nn as nn

from alta_repo.adapter_block import Block
from alta_repo.util.trainable_params import mark_only_ALTA_as_trainable
from src.alta_experiments import configure_alta_strategy
from src.peft_modules import LoRALinear


class TinyALTA(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(8, 8)
        self.blocks = nn.ModuleList([Block(dim=8, num_heads=2, qkv_bias=True) for _ in range(2)])
        self.norm = nn.LayerNorm(8)
        self.pos_embed = nn.Parameter(torch.zeros(1, 4, 8), requires_grad=False)
        self.bert_encoder = nn.Module()
        self.bert_encoder.attn_adapter = nn.Linear(8, 8)
        self.bert_encoder.mlp_adapter = nn.Linear(8, 8)
        self.bert_encoder.LayerNorm = nn.LayerNorm(8)
        self.bert_encoder.backbone = nn.Linear(8, 8)
        self.decoder_blocks = nn.ModuleList([nn.Linear(8, 8)])
        self.projection_head = nn.Linear(8, 8)
        for block in self.blocks:
            for adapter in (block.attn_adapter, block.mlp_adapter):
                nn.init.zeros_(adapter.D_fc2.weight)
                nn.init.zeros_(adapter.D_fc2.bias)


class ALTAExperimentTests(unittest.TestCase):
    def test_original_mode_preserves_architecture_and_official_trainable_policy(self):
        model = TinyALTA()
        expected = copy.deepcopy(model)
        mark_only_ALTA_as_trainable(expected)
        before = {name: value.clone() for name, value in model.state_dict().items()}

        report = configure_alta_strategy(model, "alta")

        self.assertIsInstance(model.blocks[0], Block)
        self.assertEqual(
            [name for name, p in model.named_parameters() if p.requires_grad],
            [name for name, p in expected.named_parameters() if p.requires_grad],
        )
        self.assertEqual(report["lora_targets"], [])
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_visual_variants_keep_original_text_policy_and_starting_output(self):
        original = TinyALTA()
        variants = {name: copy.deepcopy(original) for name in ("alta", "visual_full", "visual_lora")}
        configure_alta_strategy(variants["alta"], "alta")
        configure_alta_strategy(variants["visual_full"], "visual_full")
        report = configure_alta_strategy(variants["visual_lora"], "visual_lora", lora_rank=2)

        expected_text = {
            name: parameter.requires_grad
            for name, parameter in variants["alta"].bert_encoder.named_parameters()
        }
        inputs = torch.randn(2, 4, 8)
        for name, model in variants.items():
            self.assertEqual(
                {n: p.requires_grad for n, p in model.bert_encoder.named_parameters()},
                expected_text,
            )
            self.assertFalse(model.pos_embed.requires_grad)
            torch.testing.assert_close(model.blocks[0](inputs), variants["alta"].blocks[0](inputs))
            if name != "alta":
                self.assertFalse(any("adapter" in n for n, _ in model.blocks.named_parameters()))
        self.assertEqual(len(report["lora_targets"]), 4)
        self.assertIsInstance(variants["visual_lora"].blocks[0].attn.qkv, LoRALinear)
        self.assertNotIsInstance(variants["visual_lora"].decoder_blocks[0], LoRALinear)

    def test_trained_visual_adapters_cannot_be_silently_removed(self):
        model = TinyALTA()
        with torch.no_grad():
            model.blocks[0].attn_adapter.D_fc2.weight.fill_(1)
        with self.assertRaisesRegex(ValueError, "zero output"):
            configure_alta_strategy(model, "visual_lora", lora_rank=2)
        self.assertIsInstance(model.blocks[0], Block)

    def test_frozen_reference_preserves_original_topology(self):
        model = TinyALTA()
        report = configure_alta_strategy(model, "frozen")
        self.assertIsInstance(model.blocks[0], Block)
        self.assertEqual(report["trainable_params"], 0)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_visual_lora_attn_mlp_ablation_targets_both_attention_and_mlp(self):
        original = TinyALTA()
        attn_only = copy.deepcopy(original)
        attn_mlp = copy.deepcopy(original)
        report_attn = configure_alta_strategy(attn_only, "visual_lora", lora_rank=2, lora_scope="attn")
        report_mlp = configure_alta_strategy(attn_mlp, "visual_lora", lora_rank=2, lora_scope="attn_mlp")
        self.assertEqual(report_attn["lora_scope"], "attn")
        self.assertEqual(report_mlp["lora_scope"], "attn_mlp")
        self.assertEqual(len(report_mlp["lora_targets"]), 8)
        self.assertIsInstance(attn_mlp.blocks[0].mlp.fc1, LoRALinear)
        self.assertIsInstance(attn_mlp.blocks[0].mlp.fc2, LoRALinear)
        self.assertGreater(report_mlp["trainable_params"], report_attn["trainable_params"])
        inputs = torch.randn(2, 4, 8)
        torch.testing.assert_close(attn_mlp.blocks[0](inputs), attn_only.blocks[0](inputs))
        with self.assertRaisesRegex(ValueError, "only valid for visual_lora"):
            configure_alta_strategy(copy.deepcopy(original), "alta", lora_scope="attn_mlp")


if __name__ == "__main__":
    unittest.main()
