# Matriz Bibliográfica e Análise Comparativa

Este documento consolida a revisão bibliográfica estruturada para a proposta de pesquisa, categorizada em quatro grupos fundamentais (Grupos A, B, C e D), seguida pela Matriz Comparativa e pela identificação formal da lacuna científica.

---

## 1. Organização da Literatura por Grupos Temáticos

### Grupo A — Modelos de Visão e Linguagem Médicos e Estratégias de Alinhamento
Os modelos fundacionais multimodais no domínio biomédico evoluíram a partir da formulação contrastiva do CLIP (Radford et al., 2021). A tabela abaixo sintetiza a linha evolutiva principal:

1. **ConVIRT (Zhang et al., 2022 / MLHC):**
   - *Ideia:* Primeiro trabalho a demonstrar aprendizado de representações visuais médicas via pares radiografia-laudo sem supervisão explícita por classes, utilizando perda contrastiva bidirecional InfoNCE.
   - *Limitação:* Utiliza ResNet-50 convencional e requer pares completos; não modela dependências locais finas nem exames prévios.
2. **GLoRIA (Huang et al., 2021 / ICCV):**
   - *Ideia:* Introduziu alinhamento contrastivo multinível: global (estudo-laudo) e local (sub-regiões da imagem e palavras-chave do relatório).
   - *Limitação:* Alto custo de computação da matriz de atenção cruzada local durante todo o treinamento; treina o modelo de ponta a ponta.
3. **MedCLIP (Wang et al., 2022 / EMNLP):**
   - *Ideia:* Desacopla pares imagem-texto estritos aplicando supervisão semântica via ontologias médicas (UMLS / CheXbert) para mitigar o problema de "falsos negativos" no pareamento contrastivo.
   - *Limitação:* Depende de extratores baseados em regras ou ontologias que podem falhar em nuances descritivas complexas.
4. **BioMedCLIP (Zhang et al., 2023 / arXiv / Microsoft Research):**
   - *Ideia:* Modelo em escala massiva treinado em 15 milhões de figuras biomédicas e legendas do PubMed Central (PMC), usando ViT-B/16 e PubMedBERT.
   - *Limitação:* Treinamento em escala corporativa inviável para reprodução acadêmica; focado em imagens biomédicas gerais (patologia, gráficos, esquemas), perdendo especificidade anatômica radiológica fina de tórax.
5. **ALTA (Lian et al., 2025 / IEEE TMI):**
   - *Ideia:* Adaptação eficiente de um modelo mascarado (MRM) para alinhamento multimodal com relatórios clínicos de tórax, incorporando imagens multi-vista (frontal/lateral) e temporais com ~8% de parâmetros treináveis.
   - *Limitação:* Restrito a uma arquitetura específica de Adapters; não avalia o comportamento sob regimes de restrição severa de dados nem compara com métodos modernos de baixo posto (LoRA/DoRA).

---

### Grupo B — Métodos de Adaptação Eficiente de Parâmetros (PEFT)
A literatura recente de PEFT consolidou-se como padrão em Processamento de Linguagem Natural e rapidamente migrou para Visão Computacional:

1. **Houlsby / Pfeiffer Adapters (Houlsby et al., 2019; Pfeiffer et al., 2020):**
   - *Mecanismo:* Inserção de pequenos blocos MLP residualmente conectados (*bottleneck*: $D \to d \to D$, onde $d \ll D$) após as camadas de atenção ou MLP do Transformer.
   - *Comportamento:* Acrescenta operações na inferência; o efeito na latência deve ser medido.
2. **LoRA — Low-Rank Adaptation (Hu et al., 2021 / ICLR 2022):**
   - *Mecanismo:* Decomposição de postos baixos da variação de pesos: $W = W_0 + \Delta W$, onde $\Delta W = B \cdot A$ ($A \in \mathbb{R}^{r \times d_{in}}$, $B \in \mathbb{R}^{d_{out} \times r}$ com rank $r \ll \min(d_{in}, d_{out})$).
   - *Comportamento:* $\Delta W$ pode ser somado a $W_0$ após o treino, eliminando a operação LoRA separada. A latência efetiva depende da implementação e deve ser medida.
3. **DoRA — Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024 / ICML 2024):**
   - *Mecanismo:* Decompõe o vetor de pesos em magnitude e direção, aplicando LoRA apenas na direção. Atinge estabilidade próxima ao fine-tuning completo.
4. **Estudo Sistemático MIDL 2024 (PMLR 2024 / "Parameter-Efficient Fine-Tuning for Medical Image Analysis: The Missed Opportunity"):**
   - *Evidência:* Avaliou 17 algoritmos de PEFT em 6 conjuntos de dados médicos em mais de 700 experimentos controlados.
   - *Descoberta Fundamental:* O estudo relata ganhos de PEFT em tarefas de classificação de imagens e geração de imagens a partir de texto, especialmente em regimes com poucos dados.
   - *Lacuna Deixada:* Inclui geração texto-imagem, mas não avalia especificamente recuperação cruzada entre radiografias e laudos.
5. **Lian et al. (2024), [Less Could Be Better](https://arxiv.org/abs/2401.12215):**
   - Comparou LoRA e ajuste completo em modelos visuais de radiografia, incluindo MRM, diferentes ranks e frações de dados.
   - A tarefa principal é classificação visual, não recuperação multimodal; portanto, LoRA em MRM não é uma novidade geral desta proposta.
6. **Aydın et al. (2026), [ACE-LoRA](https://arxiv.org/abs/2603.17079):**
   - Pré-publicação que adapta um VLM médico com LoRA nos encoders visual e textual, usando pares imagem-laudo e avaliando tarefas principalmente zero-shot.
   - Não responde diretamente à comparação controlada proposta sobre o ALTA original e recuperação por estudo.

---

### Grupo C — Bases de Dados Radiológicas e Protocolos Experimentais
1. **MIMIC-CXR-JPG (Johnson et al., 2019 / PhysioNet):**
   - Fornece radiografias JPG e rótulos estruturados. Os laudos originais em texto estão no projeto MIMIC-CXR separado; ambos têm acesso controlado. O pareamento pode ser organizado por paciente e estudo.
2. **CheXpert (Irvin et al., 2019 / Stanford):**
   - Conjunto com rotulagem automática via CheXbert para 14 patologias. Os subconjuntos padronizados **CheXpert 5x200** e **CheXpert 8x200** tornaram-se referências universais para testes de *Zero-Shot* e *Cross-Modal Retrieval*.
3. **RSNA Pneumonia Detection Challenge (Shih et al., 2019):**
   - Subconjunto curado de radiografias com anotações de especialistas para presença de opacidade pulmonar/pneumonia. Usado para validação zero-shot externa.

---

### Grupo D — Métricas de Alinhamento e Eficiência Computacional
A literatura médica recente enfatiza que métricas de desempenho isoladas (ex: acurácia ou recall) são insuficientes para avaliar a viabilidade de um modelo clínico:
- **Qualidade de Alinhamento Multimodal:** $Recall@K$ ($K \in \{1, 5, 10\}$) em direções $I \to T$ e $T \to I$, e $Median\ Rank$ ($MedR$). Um alinhamento robusto exige baixa dispersão de rank e simetria bidirecional.
- **Eficiência de Treinamento:**
  - Contagem exata de parâmetros treináveis ($\% \text{ trainable}$).
  - Consumo de memória de pico de GPU (VRAM em GB).
  - Custo acumulado em GPU-hours e tempo por época ($s/\text{epoch}$).
- **Eficiência de Inferência:** Latência por exame ($ms/\text{sample}$) e FLOPS teóricos.
- **Eficiência de Dados (*Data Scaling*):** Curva de degradação de desempenho conforme o volume de pares de treinamento é reduzido (ex: 10%, 25%, 50%, 100%).

---

## 2. Matriz Bibliográfica Comparativa

| Artigo / Ano | Venue | Arquitetura Visual | Arquitetura Textual | Estratégia de Treinamento / PEFT | Base de Dados | Métricas Principais | Limitações Principais |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ConVIRT** (2022) | MLHC | ResNet-50 | ClinicalBERT | Ajuste completo | MIMIC-CXR / CheXpert | Zero-shot AUC, Retrieval R@K | Arquitetura CNN rígida; alto custo de treino completo; sem alinhamento local. |
| **GLoRIA** (2021) | ICCV | ResNet-50 / ViT | BioClinicalBERT | Full Fine-Tuning | MIMIC-CXR / CheXpert 5x200 | Retrieval R@K, Zero-shot AUC | Atenção cruzada local computacionalmente cara; todos os parâmetros treinados. |
| **MedCLIP** (2022) | EMNLP | ResNet-50 / Swin-T | BioMedBERT | Treinamento Contrastivo Desacoplado | MIMIC-CXR / CheXpert | Zero-shot F1, Linear Probe | Depende de supervisão por rótulos/ontologias externas; perda da riqueza de texto livre. |
| **BioMedCLIP** (2023) | arXiv | ViT-B/16 | PubMedBERT | Pré-treino contrastivo em escala | PMC-15M (PubMed) | Zero-shot multiclasse, VQA | Escala inacessível; não adaptado para histórico multi-vista ou radiologia longitudinal. |
| **PEFT Medical** (2024) | MIDL / PMLR | Redes convolucionais e Transformers | Texto usado na geração | 17 métodos PEFT | 6 bases médicas | Métricas de classificação e geração | Não avalia recuperação cruzada radiografia-laudo. |
| **Lian et al.** (2024) | Relatório técnico | MRM / MAE | Não aplicável | LoRA vs. ajuste completo | NIH, CheXpert, RSNA | AUROC em classificação | Não avalia recuperação imagem-laudo. |
| **ACE-LoRA** (2026) | Pré-publicação | BiomedCLIP | BiomedCLIP | LoRA + grafo contextual | MIMIC-CXR e bases externas | Classificação, segmentação e detecção | Arquitetura e tarefas diferentes da comparação proposta. |
| **ALTA** (2025) | IEEE TMI | ViT-B (MRM backbone) | BiomedVLP CXR-BERT | **Adapters visuais e textuais** + congelamento parcial | MIMIC-CXR, RSNA, CheXpert | Retrieval P@K por categoria, Zero-shot | Avalia adapters específicos; não compara LoRA. Suporta vistas ausentes. |
| **Nossa Proposta** (2026) | *Proposta* | ViT-B (MRM / ALTA base) | CXR-BERT | **Ajuste visual vs. Adapters vs. LoRA (`attn` e `attn+mlp`)** | MIMIC-CXR (principal); CheXpert / RSNA (complementares) | Recall@K, MedR, VRAM, GPU-hours, ablação MLP/rank | Delimitado a radiografias de tórax e tarefa de recuperação multimodal. |

---

## 3. Síntese da Literatura e Lacuna de Pesquisa

A análise comparativa evidencia três aspectos centrais:

1. **Avaliação de PEFT em modelos multimodais de radiologia:**
   Dutt et al. (MIDL 2024), Lian et al. (2024) e Aydın et al. (2026) cobrem aspectos próximos de PEFT em visão médica, MRM e VLMs. A comparação específica entre adapters originais e LoRA visual no ALTA, com recuperação por estudo e custo medido, deve ser confrontada com uma revisão adicional antes de se afirmar ineditismo.
2. **Avaliação de variantes de adaptação sobre o ALTA:**
   O modelo ALTA validou o uso de adaptadores em conjunto com codificadores visuais pré-treinados por MRM. No entanto, não avaliou se a decomposição de baixo posto (LoRA) preserva o alinhamento com menor quantidade de parâmetros e sem introduzir blocos adicionais na inferência.
3. **Sensibilidade a volumes reduzidos de pares imagem-texto:**
   A literatura dispõe de poucas análises sobre o comportamento relativo de Adapters e LoRA quando a quantidade de pares anotados de treinamento é reduzida.

---

## 4. Conclusão

A revisão bibliográfica fundamenta a pertinência de conduzir um estudo experimental controlado. Em vez de propor novos modelos fundacionais, a pesquisa concentra-se em quantificar o compromisso entre custo de recursos (parâmetros, memória de vídeo e tempo) e a qualidade do alinhamento multimodal em radiografia torácica.

