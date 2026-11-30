"""
Contagem comparativa de parâmetros em um encoder visual simplificado.
Este script não treina nem avalia o modelo multimodal ALTA.
"""

import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "alta_repo")))

from alta_repo.adapter_block import Block as ALTABlock
from src.peft_modules import configure_trainable_parameters, inject_lora
from src.profiler import ModelProfiler


class BaseVisionBlock(ALTABlock):
    """Bloco do ALTA sem as ramificações de adapters."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.attn_adapter
        del self.mlp_adapter

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        attention = self.ls1(self.attn(self.norm1(x), attention_mask=attention_mask))
        x = x + self.drop_path1(attention)
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))


class RepresentativeVisionEncoder(nn.Module):
    """ViT visual simplificado, com adapters opcionais do bloco ALTA."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        use_adapters: bool = False,
    ):
        super().__init__()
        block_type = ALTABlock if use_adapters else BaseVisionBlock
        self.blocks = nn.ModuleList([
            block_type(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.0, qkv_bias=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
        )

        if use_adapters:
            # Match the zero-output adapter initialization in the full ALTA model.
            for block in self.blocks:
                for adapter in (block.attn_adapter, block.mlp_adapter):
                    nn.init.zeros_(adapter.D_fc2.weight)
                    nn.init.zeros_(adapter.D_fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.projection_head(self.norm(x)[:, 0])


def build_model(
    mode: str,
    lora_r: int = 0,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
) -> Tuple[RepresentativeVisionEncoder, List[str]]:
    if mode not in {"full_ft", "adapters", "lora"}:
        raise ValueError(f"Unknown benchmark mode: {mode}")
    if (mode == "lora" and lora_r <= 0) or (mode != "lora" and lora_r != 0):
        raise ValueError("A positive LoRA rank is required only in lora mode")

    model = RepresentativeVisionEncoder(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_adapters=mode == "adapters",
    )
    targets = []
    if mode == "lora":
        expected = [
            f"blocks.{i}.attn.{name}"
            for i in range(depth)
            for name in ("qkv", "proj")
        ]
        targets = list(inject_lora(
            model, target_names=expected, r=lora_r, lora_alpha=lora_r * 2
        ))
        if targets != expected:
            raise RuntimeError(f"Unexpected LoRA target layers: {targets}")

    auxiliary = ["projection_head", "norm"] + [
        f"blocks.{i}.{name}"
        for i in range(depth)
        for name in ("norm1", "norm2")
    ]
    configure_trainable_parameters(
        model, mode=mode, extra_trainable=auxiliary
    )
    return model, targets


def run_benchmark():
    configs = [
        ("E1: Full fine-tuning", "full_ft", 0),
        ("E2: Adapters (blocos ALTA)", "adapters", 0),
        ("E3a: LoRA (r=4)", "lora", 4),
        ("E3b: LoRA (r=8)", "lora", 8),
        ("E3c: LoRA (r=16)", "lora", 16),
    ]

    results = []
    lora_targets = []
    for name, mode, rank in configs:
        print(f"[INFO] Contando parâmetros: {name}")
        torch.manual_seed(42)
        model, targets = build_model(mode=mode, lora_r=rank)
        if targets:
            lora_targets = targets

        counts = ModelProfiler(model, device="cpu").count_parameters()
        results.append((name, counts))
        print(
            f"       Treináveis: {counts['trainable_params']:,} "
            f"({counts['trainable_pct']:.2f}%)"
        )
        del model

    headers = [
        "Configuração",
        "Parâmetros totais",
        "Parâmetros treináveis",
        "Treináveis",
        "Estados AdamW estimados (MiB)",
        "AdamW + gradientes estimados (MiB)",
    ]
    lines = [
        "# Contagem de parâmetros e estimativa de memória (encoder visual simplificado)",
        "",
        "Perfil estático de um ViT visual simplificado (12 blocos, dimensão 768), "
        "com pesos aleatórios e semente 42. A contagem foi executada em CPU; "
        "nenhum treinamento ou inferência foi medido.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + [":---:"] * (len(headers) - 1)) + " |",
    ]
    for name, counts in results:
        lines.append(
            f"| {name} | {counts['total_params']:,} | {counts['trainable_params']:,} | "
            f"{counts['trainable_pct']:.2f}% | {counts['optimizer_state_mb']:.2f} | "
            f"{counts['optimizer_overhead_mb']:.2f} |"
        )

    lines.extend([
        "",
        "## Escopo e limitações",
        "",
        "- E1 e E3 usam o mesmo backbone sem adapters; E2 acrescenta os adapters "
        "dos blocos ALTA. Todas as variantes usam a mesma semente e inicialização "
        "do backbone; os adapters começam com saída nula.",
        "- Em E2 e E3, as camadas de normalização e a cabeça de projeção também "
        "são treináveis. Os números referem-se apenas a este encoder simplificado, "
        "não ao modelo ALTA completo, que também possui adapters textuais.",
        "- LoRA é aplicado à projeção QKV conjunta (consulta, chave e valor) e "
        "à projeção de saída da atenção, não apenas a Q e V.",
        "- A memória é uma estimativa em FP32: 8 bytes por parâmetro treinável "
        "para os dois estados AdamW e mais 4 bytes para seu gradiente, supondo "
        "que todos recebam gradientes. Não inclui pesos, ativações, custos "
        "adicionais do otimizador ou pico de memória real.",
        "- Não foram medidos Recall@K, tempo de treinamento, pico de VRAM, "
        "GPU-hours ou latência de inferência. Sem dados reais, pesos pré-treinados, "
        "encoder textual e treinamento, este perfil não demonstra alinhamento.",
        "",
        "## Camadas LoRA injetadas",
        "",
        *[f"- `{target}`" for target in lora_targets],
        "",
    ])
    output_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "benchmark_results.md")
    )
    with open(output_path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines))
    print(f"\n[OK] Resultados salvos em: {output_path}")


if __name__ == "__main__":
    run_benchmark()
