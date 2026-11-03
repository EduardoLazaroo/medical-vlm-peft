# Resultados do Perfilamento de Parâmetros e Memória (Arquitetura ALTA)

Dados obtidos no perfilamento experimental comparativo sob o modelo Vision Transformer (ViT-B com 12 camadas, dimensão de embedding 768 e cabeças de projeção):

| Configuração | Total de Parâmetros | Parâmetros Treináveis | Treináveis (%) | Memória do Otimizador (MB) | Latência de Inferência (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| E1: Full Fine-Tuning | 92,359,552 | 92,359,552 | 100.00% | 1057.0 MB | 1294.02 ms |
| E2: ALTA Adapters (Original) | 92,359,552 | 7,369,600 | 7.98% | 84.3 MB | 1007.66 ms |
| E3a: LoRA (r=4) | 92,586,368 | 495,488 | 0.54% | 5.7 MB | 924.61 ms |
| E3b: LoRA (r=8) | 92,813,184 | 722,304 | 0.78% | 8.3 MB | 988.00 ms |
| E3c: LoRA (r=16) | 93,266,816 | 1,175,936 | 1.26% | 13.5 MB | 1052.44 ms |

---

## Observações Experimentais

1. **Memória de estado do otimizador (AdamW):** O ajuste convencional completo aloca mais de 1.050 MB de memória apenas para manter os estados de primeiro e segundo momentos dos parâmetros atualizados. A utilização de LoRA com rank $r=8$ reduz essa demanda para 8,3 MB, diminuindo o overhead de otimizador em mais de 99%.
2. **Parâmetros treináveis:** Os adaptadores do ALTA demandam o ajuste de 7.369.600 parâmetros (~7,98% do total). O LoRA com $r=8$ restringe a atualização a 722.304 parâmetros (~0,78%), operando com menos de um décimo dos parâmetros dos adaptadores.
3. **Latência de inferência e fusão de pesos:** Enquanto os adaptadores requerem a passagem sequencial por camadas lineares adicionais durante a inferência, os pesos do LoRA podem ser fundidos na matriz de pesos original antes da execução em ambiente de produção, mantendo a latência equivalente à do modelo base.