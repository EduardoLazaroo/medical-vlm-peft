# Fichamento Técnico: ALTA (Liu et al., 2025)

**Referência:** Liu, C., et al. (2025). *Efficient Medical Vision-Language Alignment Through Adapting Masked Vision Models (ALTA)*. **IEEE Transactions on Medical Imaging (TMI)**. arXiv:2506.08990.
**Repositório Oficial:** `https://github.com/DopamineLcy/ALTA`
**Licença:** Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)

---

## 1. Problema Central Identificado pelos Autores

### 1.1 Contexto e Desafio
- Modelos de Visão e Linguagem (VLMs) médicos pré-treinados por alinhamento contrastivo estilo CLIP convencional exigem volumes massivos de dados pareados imagem-laudo (geralmente centenas de milhares a milhões de pares) e um custo computacional proibitivo de pré-treino/fine-tuning ponta a ponta.
- No domínio radiológico, relatórios clínicos contêm alta variabilidade estilística, jargão diagnóstico complexo e assimetrias anatômicas temporais (exames anteriores vs. atuais) e angulares (projeções frontal e lateral).
- O pré-treinamento puramente contrastivo tende a priorizar semântica global de alto nível e descarta detalhes visuais finos (lesões milimétricas, opacidades tênues, padrões intersticiais).
- Abordagens recentes de *Masked Image Modeling* (MIM / MAE) ou *Masked Record Modeling* (MRM) aprendem representações anatômicas ricas e de grão fino em radiografias, mas o alinhamento dessas representações visuais com texto clínico normalmente requer re-treinamento completo de codificadores densos, tornando o ciclo de adaptação computacionalmente inviável para a maioria dos centros de pesquisa.

### 1.2 A Solução Proposta pelo ALTA
O ALTA propõe uma estratégia de **adaptação eficiente de parâmetros** que reaproveita representações visuais pré-treinadas por mascaramento (MRM) e as alinha com relatórios clínicos através de:
1. **Módulos Adaptadores (Adapters):** Inseridos nos blocos do Vision Transformer (ViT), congelando a grande maioria dos pesos visuais pré-treinados do MRM.
2. **Integração Espaço-Temporal e Multi-Vista:** Incorporação explícita de radiografias frontais, laterais, atuais e anteriores (prior) por meio de embeddings posicionais temporais e de vista.
3. **Alinhamento Contrastivo Global e Local com Perda de Reconstrução:** Combina perdas de alinhamento contrastivo global (CLIP global), alinhamento contrastivo local baseado em tokens de palavras e patches (Local CLIP), e perda de reconstrução de mascaramento (MAE/MRM decoder).

---

## 2. Anatomia Detalhada da Arquitetura ALTA

### 2.1 Componentes Principais

```
[Imagens Pareadas (Frontal, Lateral, Prior Frontal, Prior Lateral)]
       │
       ▼
 [Patch Embedding (16x16)] + [Pos Embed] + [Temporal Embed] + [View Embed]
       │
       ▼
 [ViT Blocks Congelados + Adapters Treináveis (Attention Adapter + MLP Adapter)]
       │
       ├─────────────────────────────────┬─────────────────────────────────┐
       ▼                                 ▼                                 ▼
[Global Visual Embed]            [Local Visual Tokens]             [Decoder MAE]
       │                                 │                                 │
[Proj Head (1024 -> 128)]        [Local Proj (1024 -> 128)]        [Recon Loss]
       │                                 │
       ▼                                 ▼
 [Global Contrastive Loss]        [Local Contrastive Loss]
       ▲                                 ▲
       │                                 │
 [CLS Text Proj (768 -> 128)]     [Local Token Proj (768 -> 128)]
       │                                 │
 [BiomedVLP CXR-BERT (Especializado) - Congelado com Projeções Treináveis]
       ▲
       │
 [Relatório Clínico (Tokens)]
```

### 2.2 Codificador Visual (Vision Backbone)
- **Base:** Vision Transformer Large/Base pré-treinado via MRM (*Masked Record Modeling*).
- **Entrada:** Até 4 vistas por estudo radiológico:
  - Vista frontal atual ($I_{cur\_f}$)
  - Vista lateral atual ($I_{cur\_l}$)
  - Vista frontal anterior ($I_{prior\_f}$)
  - Vista lateral anterior ($I_{prior\_l}$)
- **Resolução de Entrada:** $224 \times 224$ pixels, patch size de $16 \times 16$ (total de 196 patches por imagem).
- **Embeddings Auxiliares:**
  - `pos_embed`: 2D sine-cosine embedding fixo (não treinável).
  - `temporal_embedding`: vetor treinável de dimensão $(1, 2, D)$ para diferenciar exames atuais de anteriores.
  - `view_embedding`: vetor treinável de dimensão $(1, 2, D)$ para diferenciar vistas frontal e lateral.
  - `missing_token`: token substituído quando uma vista específica (ex: lateral ou prior) não está disponível no prontuário.

### 2.3 Módulos de Adaptação (Adapter Blocks)
Inspecionando diretamente `adapter_block.py`, os blocos do ViT incorporam dois adaptadores por camada:
1. **Attention Adapter (`attn_adapter`):**
   - Configuração: *Bottleneck MLP* com skip connection direta:
     $$x_{\text{attn}} = x + \text{Linear}_{2}(\text{GELU}(\text{Linear}_{1}(\text{LayerScale}(\text{Attn}(\text{LN}(x))))))$$
   - Redução de dimensionalidade via `mlp_ratio = 0.25` (gargalo de $1024 \to 256 \to 1024$).
2. **MLP Adapter (`mlp_adapter`):**
   - Configuração em paralelo ao MLP principal do ViT, escalonado por fator fixo $\alpha = 0.5$:
     $$x_{\text{out}} = x + \text{LayerScale}(\text{MLP}(\text{LN}(x)) + 0.5 \times \text{Adapter}_{\text{mlp}}(\text{LN}(x)))$$
3. **Inicialização:**
   - A última camada linear (`D_fc2`) de cada adapter é inicializada com **zeros** exatos (`nn.init.constant_(m.weight, 0)` e `nn.init.constant_(m.bias, 0)`).
   - **Vantagem crítica:** No passo 0 do treinamento, o adaptador atua como função identidade ($f(x) = 0$), garantindo que o modelo comece exatamente com as representações pré-treinadas do MRM sem choque de representação.

### 2.4 Codificador Textual (Language Backbone)
- **Base:** `microsoft/BiomedVLP-CXR-BERT-specialized` (CXR-BERT).
- **Mapeamento de Entrada:** O token CLS da imagem (`img_feature`) passa por uma projeção linear (`bert_embed`) e é concatenado/injetado no CXR-BERT para orientar a geração de representações e alinhamento cruzado.
- **Projeções de Saída:**
  - `cls_projection_head`: Projeta embedding de sentença para dimensão 128 normalizada em $L_2$.
  - `local_projection_head`: Projeta embeddings de tokens individuais para dimensão 128 normalizada em $L_2$.

### 2.5 Função de Perda Multitarefa
A perda total de treino do ALTA combina três objetivos:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{global\_clip}} + \mathcal{L}_{\text{local\_clip}} + \lambda_{\text{recon}} \mathcal{L}_{\text{img\_recon}}$$

1. **Global Contrastive Loss ($\mathcal{L}_{\text{global\_clip}}$):**
   Perda InfoNCE simétrica entre o embedding visual global $v_g$ e o textual $t_g$:
   $$\mathcal{L}_{I \to T} = -\log \frac{\exp(\langle v_g, t_g \rangle / \tau)}{\sum_j \exp(\langle v_g, t_{g,j} \rangle / \tau)}$$
2. **Local Contrastive Loss ($\mathcal{L}_{\text{local\_clip}}$):**
   Alinhamento de grão fino entre patches visuais e palavras do relatório através de *cross-attention soft alignment* (seguindo GLoRIA).
3. **Masked Image Reconstruction Loss ($\mathcal{L}_{\text{img\_recon}}$):**
   Reconstrução MSE dos patches visuais mascarados (com taxa de mascaramento de 75%), preservando a integridade anatômica espacial.

---

## 3. Gestão de Parâmetros: O que é Congelado vs. Treinável

Conforme evidenciado em `alta_repo/util/trainable_params.py`:
- **Pesos Congelados (Frozen):**
  - Todas as matrizes de atenção ($Q, K, V, \text{Proj}$) e MLPs originais do ViT (MRM backbone).
  - Todas as camadas de Transformer do CXR-BERT.
- **Pesos Treináveis (Trainable):**
  - Módulos `Adapter` (`attn_adapter` e `mlp_adapter`).
  - Cabeças de projeção (`projection_head`, `local_projection_head`).
  - Camadas de normalização (`LayerNorm`).
  - Escalas logarítmicas de temperatura contrastiva (`logit_scale`, `logit_scale_local1/2/3`).
  - Embeddings especiais (`cls_token`, `temporal_embedding`, `view_embedding`, `mask_token`).
  - Decodificador raso do MAE (`decoder_embed`, `decoder_blocks`, `decoder_pred`).
  - Cabeça de predição textual (`bert_encoder.cls.predictions`).
- **Resultado Quantitativo:**
  - Apenas **~8%** do volume total de parâmetros do modelo é atualizado durante o treinamento.
  - Consumo computacional de treino reduzido para **menos de 20%** em comparação ao treinamento do MRM do zero.

---

## 4. Protocolo Experimental e Avaliação no Artigo

### 4.1 Datasets Utilizados
1. **Pré-treinamento:**
   - **MIMIC-CXR-JPG v2.0.0:** ~377.110 imagens correspondentes a 227.835 estudos de 65.379 pacientes.
   - Organizado em pares quádruplos (frontal atual, lateral atual, frontal anterior, lateral anterior) com o relatório em texto puro.
2. **Avaliação:**
   - **CheXpert 5x200:** 200 radiografias de tórax para 5 patologias chave (Atelectasia, Cardiomegalia, Consolidação, Edema, Derrame Pleural) usadas para *Retrieval* Imagem-Texto e classificação *Zero-Shot*.
   - **CheXpert 8x200:** 200 radiografias para 8 condições radiológicas para testes de recuperação imagem-imagem e texto-imagem.
   - **RSNA Pneumonia:** Conjunto de teste para avaliação *Zero-Shot* e detecção.

### 4.2 Métricas
- **Alinhamento e Recuperação:**
  - Recall@1 ($R@1$), Recall@5 ($R@5$), Recall@10 ($R@10$).
  - Posição Mediana (*Median Rank*).
  - Ambas as direções avaliadas: Image-to-Text ($I \to T$) e Text-to-Image ($T \to I$).
- **Classificação Zero-Shot:**
  - AUC-ROC média e F1-score balanceado sobre as patologias avaliadas.

---

## 5. Limitações Reconhecidas e Pontos Críticos do ALTA

1. **Dependência de Vistas Múltiplas e Temporais:**
   - O ALTA ganha parte substantiva de sua vantagem explorando 4 imagens por paciente (frontal, lateral, anterior frontal, anterior lateral). Na prática clínica diária da maioria dos hospitais do SUS ou centros de imagem gerais, frequentemente apenas uma única radiografia frontal (PA ou AP) está disponível. O comportamento sob vista única precisa ser investigado sistematicamente.
2. **Exploração Restrita de PEFT:**
   - O artigo implementou apenas um esquema fixo de *Bottleneck Adapters* manuais. Não explorou **LoRA** (*Low-Rank Adaptation*), **DoRA** (*Weight-Decomposed Low-Rank Adaptation*) ou *BitFit*.
3. **Ausência de Análise de Injeção no Encoder Textual:**
   - No ALTA, os adaptadores estão concentrados no Vision Transformer; o CXR-BERT permanece congelado (exceto pelas projeções e cabeça de predição). Não há investigação de se a adaptação simétrica de baixo posto no texto traria melhor alinhamento com menor degradação semântica.
4. **Dependência de Hardware para Treinamento Completo:**
   - Embora 8% dos parâmetros sejam treináveis, a presença do decodificador MAE e a perda local contrastiva exigem manipulação de tensores volumosos, o que ainda demanda GPUs de porte intermediário/alto (mínimo de 16GB a 24GB VRAM sem otimizações adicionais).

---

## 6. Contexto para a Pesquisa

O ALTA demonstrou que é viável evitar o pré-treinamento completo de codificadores densos ao manter o modelo visual pré-treinado congelado e adaptar apenas módulos específicos. Contudo, o trabalho deixa aberta a questão de avaliar se técnicas de decomposição de baixo posto (LoRA) atingem alinhamento equivalente com menor número de parâmetros e sem sobrecarga de módulos adicionais na inferência.

Essa questão delimita o escopo experimental desta pesquisa.

