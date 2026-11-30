# Contagem de parâmetros e estimativa de memória (encoder visual simplificado)

Perfil estático de um ViT visual simplificado (12 blocos, dimensão 768), com pesos aleatórios e semente 42. A contagem foi executada em CPU; nenhum treinamento ou inferência foi medido.

| Configuração | Parâmetros totais | Parâmetros treináveis | Treináveis | Estados AdamW estimados (MiB) | AdamW + gradientes estimados (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| E1: Full fine-tuning | 85,286,272 | 85,286,272 | 100.00% | 650.68 | 976.02 |
| E2: Adapters (blocos ALTA) | 92,387,200 | 7,369,600 | 7.98% | 56.23 | 84.34 |
| E3a: LoRA (r=4) | 85,507,456 | 489,856 | 0.57% | 3.74 | 5.61 |
| E3b: LoRA (r=8) | 85,728,640 | 711,040 | 0.83% | 5.42 | 8.14 |
| E3c: LoRA (r=16) | 86,171,008 | 1,153,408 | 1.34% | 8.80 | 13.20 |

## Escopo e limitações

- E1 e E3 usam o mesmo backbone sem adapters; E2 acrescenta os adapters dos blocos ALTA. Todas as variantes usam a mesma semente e inicialização do backbone; os adapters começam com saída nula.
- Em E2 e E3, as camadas de normalização e a cabeça de projeção também são treináveis. Os números referem-se apenas a este encoder simplificado, não ao modelo ALTA completo, que também possui adapters textuais.
- LoRA é aplicado à projeção QKV conjunta (consulta, chave e valor) e à projeção de saída da atenção, não apenas a Q e V.
- A memória é uma estimativa em FP32: 8 bytes por parâmetro treinável para os dois estados AdamW e mais 4 bytes para seu gradiente, supondo que todos recebam gradientes. Não inclui pesos, ativações, custos adicionais do otimizador ou pico de memória real.
- Não foram medidos Recall@K, tempo de treinamento, pico de VRAM, GPU-hours ou latência de inferência. Sem dados reais, pesos pré-treinados, encoder textual e treinamento, este perfil não demonstra alinhamento.

## Camadas LoRA injetadas

- `blocks.0.attn.qkv`
- `blocks.0.attn.proj`
- `blocks.1.attn.qkv`
- `blocks.1.attn.proj`
- `blocks.2.attn.qkv`
- `blocks.2.attn.proj`
- `blocks.3.attn.qkv`
- `blocks.3.attn.proj`
- `blocks.4.attn.qkv`
- `blocks.4.attn.proj`
- `blocks.5.attn.qkv`
- `blocks.5.attn.proj`
- `blocks.6.attn.qkv`
- `blocks.6.attn.proj`
- `blocks.7.attn.qkv`
- `blocks.7.attn.proj`
- `blocks.8.attn.qkv`
- `blocks.8.attn.proj`
- `blocks.9.attn.qkv`
- `blocks.9.attn.proj`
- `blocks.10.attn.qkv`
- `blocks.10.attn.proj`
- `blocks.11.attn.qkv`
- `blocks.11.attn.proj`
