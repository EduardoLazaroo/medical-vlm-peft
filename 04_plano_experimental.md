# Plano Experimental e Protocolo de Avaliação

Especificação do protocolo experimental, modelo de referência, estratégias de adaptação, hiperparâmetros de treinamento e métricas avaliativas.

---

## 1. Arquitetura Experimental e Pontos de Adaptação

O estudo adota como base a arquitetura de duplo codificador (*dual-encoder*) do **ALTA**, composta por:
1. **Codificador Visual ($f_{\text{vis}}$):** Vision Transformer (ViT Large/Base) pré-treinado com *Masked Record Modeling* (MRM).
   - Dimensão de embedding visual ($D_{\text{vis}}$): 1024 (ou 768 no ViT-B).
   - Patches: $14 \times 14 = 196$ patches de $16 \times 16$ pixels por imagem de $224 \times 224$.
2. **Codificador Textual ($f_{\text{txt}}$):** `BiomedVLP-CXR-BERT-specialized`.
   - Dimensão de embedding textual ($D_{\text{txt}}$): 768.
   - Vocabulário clínico especializado em radiologia de tórax.
3. **Cabeças de Projeção Multimodal:**
   - Projeção Global de Imagem: $g_{\text{vis}}(x) = \text{LN}(\text{GELU}(W_1 x)) W_2 \in \mathbb{R}^{128}$.
   - Projeção Global de Texto: $g_{\text{txt}}(y) \in \mathbb{R}^{128}$.
   - Normalização $L_2$: $\hat{v} = \frac{g_{\text{vis}}(v)}{\|g_{\text{vis}}(v)\|_2}$, $\hat{u} = \frac{g_{\text{txt}}(u)}{\|g_{\text{txt}}(u)\|_2}$.

---

## 2. Desenho das Estratégias Comparadas

```
┌────────────────────────────────────────────────────────────────────────┐
│                        ESTRATÉGIAS COMPARADAS                          │
├──────────────────┬──────────────────┬─────────────────┬────────────────┤
│ E1: Full FT      │ E2: Adapters     │ E3: LoRA-ViT    │ E3-Sym: LoRA   │
│ (Baseline Densa) │ (ALTA Padrão)    │ (Baixo Posto V) │ Simétrico (V+T)│
├──────────────────┼──────────────────┼─────────────────┼────────────────┤
│ • Todos os pesos │ • Backbone ViT   │ • Backbone ViT  │ • Backbone ViT │
│   do ViT e BERT    congelado          congelado         congelado      │
│   são treináveis │ • Adapters em    │ • LoRA em Wq,   │ • CXR-BERT     │
│ • Projeções e      Attn e MLP         Wv do ViT         congelado      │
│   cabeças ativas │ • Projeções e    │ • Projeções e   │ • LoRA no ViT  │
│ • Custo máximo de  cabeças ativas     cabeças ativas    e no CXR-BERT  │
│   VRAM e FLOPS   │ • ~8% parâmetros │ • ~1-3% params  │ • ~2-4% params │
└──────────────────┴──────────────────┴─────────────────┴────────────────┘
```

### 2.1 E1 — Fine-Tuning Convencional (*Full Fine-Tuning*)
- **Configuração:** Todos os pesos do Vision Transformer e as camadas de projeção são atualizados via retropropagação.
- **Papel Metodológico:** Estabelece o teto empírico (*upper bound*) de capacidade representacional e o limite superior de consumo de memória GPU e tempo computacional.

### 2.2 E2 — Módulos Adaptadores (*Bottleneck Adapters* — ALTA Original)
- **Mecanismo:**
  - *Attention Adapter:* Inserido serialmente após a atenção auto-atentiva com conexão residual interna:
    $$\text{Adapter}(h) = \sigma(h W_{\text{down}}) W_{\text{up}} + h$$
    onde $W_{\text{down}} \in \mathbb{R}^{D \times d}$, $W_{\text{up}} \in \mathbb{R}^{d \times D}$, com taxa de redução $r_{\text{mlp}} = 0.25$ ($d = D / 4$).
  - *MLP Adapter:* Inserido em paralelo ao MLP do ViT escalonado por fator $\alpha = 0.5$.
  - Pesos originais do ViT e CXR-BERT são estritamente congelados (`requires_grad = False`).

### 2.3 E3 — Adaptação de Baixo Posto (*LoRA*)
- **Mecanismo Matemático:**
  Para uma camada linear pré-treinada congelada com peso $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, a atualização é parametrizada por:
  $$W = W_0 + \frac{\alpha_{\text{lora}}}{r} B A$$
  onde $A \in \mathbb{R}^{r \times d_{\text{in}}}$ inicializada com distribuição gaussiana $\mathcal{N}(0, \sigma^2)$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$ inicializada com zeros (garantindo $\Delta W = 0$ no início do treino), $r \ll \min(d_{\text{in}}, d_{\text{out}})$ é o posto (rank), e $\alpha_{\text{lora}}$ é o fator de escala constante.
- **Configuração de Injeção Primária (E3-ViT):**
  - Aplicado nas projeções de consulta ($W_q$) e valor ($W_v$) de cada camada de atenção do Vision Transformer.
  - Ranks avaliados: $r \in \{4, 8, 16\}$, com $\alpha_{\text{lora}} = 2r$.
- **Configuração de Injeção Simétrica (E3-Sym):**
  - Injeção simultânea de LoRA no ViT e nas matrizes de atenção do codificador textual CXR-BERT.

### 2.4 E4 — Estudo de Eficiência com Dados Reduzidos (*Data-Efficiency*)
- O melhor método PEFT identificado em E2 e E3 é comparado com o E1 sob três fatias de treinamento do MIMIC-CXR:
  - $100\%$ dos pares de treino (~227.000 estudos).
  - $50\%$ dos pares de treino (amostragem balanceada por paciente).
  - $25\%$ dos pares de treino.
  - $10\%$ dos pares de treino.
- **Objetivo:** Testar $H_3$ (resiliência ao sobreajuste sob dados limitados).

---

## 3. Matriz de Controle Experimental e Hiperparâmetros

Para garantir que a comparação seja cientificamente justa e imparcial, todos os hiperparâmetros não relacionados ao método de adaptação são fixados rigorosamente:

| Hiperparâmetro | Configuração Padronizada | Justificativa |
| :--- | :--- | :--- |
| **Otimizador** | AdamW ($\beta_1=0.9, \beta_2=0.95$) | Padrão moderno para Transformers |
| **Taxa de Aprendizado Base ($lr$)** | $1.5 \times 10^{-4}$ (com aquecimento linear) | Estabilidade comprovada no ALTA |
| **Warmup Epochs** | 5 épocas | Evita instabilidade inicial |
| **LR Schedule** | Cosine Annealing com decaimento a $10^{-6}$ | Suavização da convergência |
| **Weight Decay** | 0.05 (exceto bias e LayerNorm = 0.0) | Prevenção de regularização espúria |
| **Batch Size Efetivo** | 128 (via *Gradient Accumulation*) | Simula lote grande em GPUs menores |
| **Precisão** | Mista (PyTorch AMP / FP16 ou BF16) | Otimização padrão de VRAM |
| **Número de Épocas** | 30 épocas | Suficiente para convergência de alinhamento |
| **Sementes Aleatórias (Seeds)** | Três repetições: `42`, `123`, `456` | Análise de significância estatística |
| **Resolução de Imagem** | $224 \times 224$ pixels, bicúbica | Compatível com ViT e pesos MRM |
| **Tamanho Máximo de Tokens** | 128 tokens | Cobre $>98\%$ dos laudos do MIMIC-CXR |

---

## 4. Métricas e Protocolo de Coleta de Eficiência

### 4.1 Métricas de Alinhamento Multimodal (Eficácia)
Avaliado nos conjuntos padronizados **CheXpert 5x200** e conjunto de teste isolado do **MIMIC-CXR**:
1. **Recall@K ($K \in \{1, 5, 10\}$):**
   - **Imagem-para-Texto ($I \to T$):** Dada uma radiografia de consulta, calcula a similaridade por cosseno com todos os relatórios do banco de teste. $R@K$ é 1 se o relatório correto estiver entre os $K$ primeiros mais similares, e 0 caso contrário.
   - **Texto-para-Imagem ($T \to I$):** Dado um relatório de consulta, recupera as radiografias mais similares no espaço latente.
2. **Median Rank ($MedR$):**
   - Mediana da posição do par correto no ranqueamento global (valores menores indicam superioridade).

### 4.2 Métricas de Eficiência Computacional (Custo)
Coletadas de forma programática durante o ciclo de treinamento:
1. **Contagem de Parâmetros:**
   $$P_{\text{trainable}} = \sum_{p \in \Theta_{\text{grad}}} \text{numel}(p), \quad \%_{\text{trainable}} = \frac{P_{\text{trainable}}}{P_{\text{total}}} \times 100$$
2. **Pico de Memória GPU (VRAM):**
   Medido com precisão via `torch.cuda.max_memory_allocated(device)` ao término de cada época, monitorando a alocação de gradientes, ativações e estados do otimizador.
3. **Tempo de Treinamento e Throughput:**
   - Segundos por época ($s/\text{epoch}$) e amostras processadas por segundo ($img/s$).
   - Custo total em **GPU-hours** normalizado por arquitetura de GPU.
4. **Latência de Inferência:**
   Tempo médio de passagem direta (*forward pass*) para 1.000 amostras com tamanho de lote unitário ($BS=1$), reportado em milissegundos ($ms$).

---

## 5. Prevenção de Falhas Metodológicas e Riscos

1. **Vazamento de Pacientes (*Patient-level Split*):**
   - A divisão dos dados nunca será feita aleatoriamente por imagem. Todas as radiografias de um mesmo paciente estarão estritamente restritas a um único conjunto (ou treino, ou validação, ou teste).
2. **Estabilidade Numérica da Temperatura Contrastiva:**
   - O parâmetro logit scale ($\tau$) é inicializado em $\log(1/0.07)$ e mantido com clipping para evitar que valores exponenciais causem overflow ou subfluxo numérico.
3. **Reprodutibilidade Exata:**
   - Registro de checkpoints, configuração de ambiente (`conda`/`pip`), versão do driver CUDA e relatório gerado automaticamente por script ao final de cada execução.

