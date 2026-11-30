# Fichamento Técnico: ALTA (Lian et al., 2025)

**Referência:** Lian, C., et al. (2025). *Efficient Medical Vision-Language Alignment Through Adapting Masked Vision Models (ALTA)*. **IEEE Transactions on Medical Imaging**, 44(11), 4499–4510. DOI: 10.1109/TMI.2025.3575853.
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
1. **Módulos Adaptadores (Adapters):** Inseridos nos blocos do Vision Transformer e do processador textual CXR-BERT, com a maior parte dos pesos densos pré-treinados congelada.
2. **Integração Espaço-Temporal e Multi-Vista:** Incorporação explícita de radiografias frontais, laterais, atuais e anteriores (prior) por meio de embeddings posicionais temporais e de vista.
3. **Alinhamento e Manutenção de Modelagem Mascarada:** Combina perdas contrastivas global e local com reconstrução de imagem mascarada (MIM) e de texto mascarado (MLM).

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
[Proj Head (768 -> 128)]         [Local Proj (768 -> 128)]         [Recon MIM]
       │                                 │
       ▼                                 ▼
 [Global Contrastive Loss]        [Local Contrastive Loss]
       ▲                                 ▲
       │                                 │
 [CLS Text Proj (768 -> 128)]     [Local Token Proj (768 -> 128)]
       │                                 │
 [CXR-BERT: pesos densos majoritariamente congelados + adapters textuais]
       ▲
       │
 [Relatório Clínico (Tokens)]
```

### 2.2 Codificador Visual (Vision Backbone)
- **Base:** ViT-B pré-treinado via MRM (*Masked Record Modeling*) na configuração `alta()` disponibilizada: dimensão 768, 12 blocos e 12 cabeças. O artigo também discute ViT-L como análise adicional.
- **Entrada:** Até 4 vistas por estudo radiológico:
  - Vista frontal atual ($I_{cur\_f}$)
  - Vista lateral atual ($I_{cur\_l}$)
  - Vista frontal anterior ($I_{prior\_f}$)
  - Vista lateral anterior ($I_{prior\_l}$)
- **Resolução:** O encoder recebe imagens de $224 \times 224$ com patches $16 \times 16$. No treinamento original, a frontal também é mantida em $448 \times 448$ como alvo de reconstrução em maior resolução.
- **Embeddings Auxiliares:**
  - `pos_embed`: 2D sine-cosine embedding fixo (não treinável).
  - `temporal_embedding`: vetor treinável de dimensão $(1, 2, D)$ para diferenciar exames atuais de anteriores.
  - `view_embedding`: vetor treinável de dimensão $(1, 2, D)$ para diferenciar vistas frontal e lateral.
  - `missing_token`: token substituído quando uma vista específica (ex: lateral ou prior) não está disponível no prontuário.

### 2.3 Módulos de Adaptação (Adapter Blocks)
Inspecionando diretamente `adapter_block.py`, os blocos do ViT incorporam dois adaptadores por camada:
1. **Attention Adapter (`attn_adapter`):**
   - Configuração: *Bottleneck MLP* com skip connection direta:
     Para $a=\text{LayerScale}(\text{Attn}(\text{LN}(x)))$, a atualização é
     $$x_{\text{attn}} = x + a + \text{Linear}_{2}(\text{GELU}(\text{Linear}_{1}(a))).$$
   - Redução de dimensionalidade via `mlp_ratio = 0.25` (gargalo de $768 \to 192 \to 768$ no ViT-B).
2. **MLP Adapter (`mlp_adapter`):**
   - Configuração em paralelo ao MLP principal do ViT, escalonado por fator fixo $\alpha = 0.5$:
     $$x_{\text{out}} = x + \text{LayerScale}(\text{MLP}(\text{LN}(x)) + 0.5 \times \text{Adapter}_{\text{mlp}}(\text{LN}(x)))$$
3. **Inicialização:**
   - A última camada linear (`D_fc2`) de cada adapter é inicializada com **zeros** exatos (`nn.init.constant_(m.weight, 0)` e `nn.init.constant_(m.bias, 0)`).
   - **Efeito inicial:** O ramo adicional tem saída zero. O adapter com conexão de atalho retorna sua entrada; o adapter paralelo ao MLP retorna zero. Assim, os blocos visuais começam com o mesmo fluxo da base sem adapters.

### 2.4 Codificador Textual (Language Backbone)
- **Base:** `microsoft/BiomedVLP-CXR-BERT-specialized` (CXR-BERT).
- **Mapeamento de Entrada:** Na reconstrução MLM, a representação visual projetada por `bert_embed` é somada aos embeddings dos tokens mascarados. A metade textual usada no contraste permanece sem essa adição visual.
- **Projeções de Saída:**
  - `cls_projection_head`: Projeta embedding de sentença para dimensão 128 normalizada em $L_2$.
  - `local_projection_head`: Projeta embeddings de tokens individuais para dimensão 128 normalizada em $L_2$.

### 2.5 Função de Perda Multitarefa
A perda total combina quatro objetivos. O artigo apresenta pesos $\lambda_i$:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{global}} + \lambda_1 \mathcal{L}_{\text{local}} + \lambda_2 \mathcal{L}_{\text{MLM}} + \lambda_3 \mathcal{L}_{\text{MIM}}.$$
O loop disponibilizado soma os quatro componentes com peso unitário.

1. **Global Contrastive Loss ($\mathcal{L}_{\text{global\_clip}}$):**
   Perda InfoNCE simétrica entre o embedding visual global $v_g$ e o textual $t_g$:
   $$\mathcal{L}_{I \to T} = -\log \frac{\exp(\langle v_g, t_g \rangle / \tau)}{\sum_j \exp(\langle v_g, t_{g,j} \rangle / \tau)}$$
2. **Local Contrastive Loss ($\mathcal{L}_{\text{local\_clip}}$):**
   Alinhamento de grão fino entre patches visuais e palavras do relatório através de *cross-attention soft alignment* (seguindo GLoRIA).
3. **Masked Image Reconstruction Loss ($\mathcal{L}_{\text{img\_recon}}$):**
   Reconstrução MSE dos patches visuais mascarados, com taxa de mascaramento de 75%.
4. **Masked Language Modeling ($\mathcal{L}_{\text{MLM}}$):**
   Reconstrução de tokens mascarados do laudo condicionada à representação visual.

---

## 3. Gestão de Parâmetros: O que é Congelado vs. Treinável

Conforme evidenciado em `alta_repo/util/trainable_params.py`:
- **Pesos Congelados (Frozen):**
  - Todas as matrizes de atenção ($Q, K, V, \text{Proj}$) e MLPs originais do ViT (MRM backbone).
  - A maior parte dos pesos densos do Transformer textual; normalizações e
    cabeças selecionadas pela regra de nomes permanecem treináveis.
- **Pesos Treináveis (Trainable):**
  - Módulos `Adapter` (`attn_adapter` e `mlp_adapter`).
  - Adapters correspondentes nos blocos do CXR-BERT.
  - Cabeças de projeção (`projection_head`, `local_projection_head`).
  - Camadas de normalização (`LayerNorm`).
  - Escalas logarítmicas de temperatura contrastiva (`logit_scale`, `logit_scale_local1/2/3`).
  - Embeddings especiais (`cls_token`, `temporal_embedding`, `view_embedding`, `mask_token`).
  - `decoder_embed`, `decoder_pred` e parâmetros de normalização selecionados
    no decodificador; não todos os pesos de `decoder_blocks`.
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
- **Recuperação no protocolo ALTA:**
  - No CheXpert 5x200, recuperação imagem-texto por categoria, com P@5,
    P@10 e P@100; o código oficial considera relevante um texto da mesma classe.
  - No CheXpert 8x200, recuperação imagem-imagem e texto-imagem com P@5,
    P@10 e P@50.
  - Recall@1/5/10 e *Median Rank* para pares exatos são métricas propostas
    para este projeto, não equivalentes a essas precisões por categoria.
- **Classificação Zero-Shot:**
  - AUC-ROC média e F1-score balanceado sobre as patologias avaliadas.

---

## 5. Limitações Reconhecidas e Pontos Críticos do ALTA

1. **Dependência de Vistas Múltiplas e Temporais:**
   - O ALTA ganha parte substantiva de sua vantagem explorando 4 imagens por paciente (frontal, lateral, anterior frontal, anterior lateral). Na prática clínica diária da maioria dos hospitais do SUS ou centros de imagem gerais, frequentemente apenas uma única radiografia frontal (PA ou AP) está disponível. O comportamento sob vista única precisa ser investigado sistematicamente.
2. **Exploração Restrita de PEFT:**
   - O artigo implementou apenas um esquema fixo de *Bottleneck Adapters* manuais. Não explorou **LoRA** (*Low-Rank Adaptation*), **DoRA** (*Weight-Decomposed Low-Rank Adaptation*) ou *BitFit*.
3. **Ausência de Comparação com LoRA Textual:**
   - O ALTA já utiliza adapters no CXR-BERT. A substituição desses adapters por LoRA textual é uma extensão distinta, não investigada pelo artigo nem incluída como experimento principal aqui.
4. **Dependência de Hardware para Treinamento Completo:**
   - Embora aproximadamente 8% dos parâmetros sejam treináveis, o decodificador
     e a perda local também consomem memória. O mínimo de VRAM deve ser
     determinado por um piloto com dados, modelo e configurações reais.

---

## 6. Contexto para a Pesquisa

O ALTA demonstrou que é viável evitar o pré-treinamento completo de codificadores densos ao manter o modelo visual pré-treinado congelado e adaptar apenas módulos específicos. Contudo, o trabalho deixa aberta a questão de avaliar se técnicas de decomposição de baixo posto (LoRA) atingem alinhamento equivalente com menor número de parâmetros e sem sobrecarga de módulos adicionais na inferência.

Essa questão delimita o escopo experimental desta pesquisa.

