# Definição da Pesquisa: Problema, Hipóteses e Objetivos

Documento de especificação formal do problema de pesquisa, hipóteses de trabalho, objetivos e delimitações do projeto.

---

## 1. Problema Científico

### 1.1 Contexto
A adaptação de Modelos de Visão e Linguagem (VLMs) para o domínio médico-radiológico requer tradicionalmente o ajuste de centenas de milhões de parâmetros (*Full Fine-Tuning*) sobre vastas coleções de exames de imagem e relatórios pareados. Esse processo impõe barreiras computacionais severas (infraestrutura de múltiplos nós de GPU de alta densidade) e riscos metodológicos elevados (esquecimento catastrófico e *overfitting* em conjuntos de dados clínicos especializados).

### 1.2 O Problema Específico
Embora métodos de *Parameter-Efficient Fine-Tuning* (PEFT), como módulos adaptadores (*Adapters*) e adaptação de baixo posto (*LoRA*), tenham mostrado sucesso em processamento de linguagem natural e visão unimodal, **persiste a ausência de caracterização experimental controlada sobre o compromisso (*trade-off*) entre eficiência computacional (número de parâmetros, tempo de treino, pico de VRAM) e a qualidade das representações conjuntas (alinhamento imagem-texto) no domínio radiológico multimodal**. Especificamente, não se sabe em que medida o uso de LoRA pode superar ou equivaler aos Adapters propostos em arquiteturas recentes de ponta, como o ALTA (*IEEE TMI, 2025*), tanto em qualidade de recuperação quanto em robustez sob limitação de dados pareados.

---

## 2. Pergunta Científica Central

> **"É possível reduzir o custo computacional e o volume de parâmetros ajustados na adaptação de modelos multimodais de visão e linguagem para radiografia de tórax, por meio de estratégias de parametrização eficiente de baixo posto (LoRA) e módulos adaptadores (Adapters), preservando a qualidade do alinhamento semântico entre imagens e relatórios clínicos em níveis competitivos com o ajuste convencional completo?"**

---

## 3. Delimitações e Escopo

Para garantir a viabilidade, controlabilidade e rigor científico do projeto, definem-se estritamente as fronteiras da pesquisa:

### 3.1 O que ESTÁ no escopo
1. **Domínio Radiológico Estrito:** Radiografias de tórax pareadas com relatórios clínicos textuais correspondentes.
2. **Tarefa Avaliativa Central:** Recuperação cruzada multimodal (*Cross-Modal Retrieval*): Imagem-para-Texto ($I \to T$) e Texto-para-Imagem ($T \to I$).
3. **Arquitetura Base:** Modelo de dois codificadores (*dual-encoder*) baseado no ALTA (Vision Transformer pré-treinado com MRM + CXR-BERT).
4. **Estratégias de Adaptação Comparadas:**
   - *Baseline 1:* Fine-tuning convencional completo (*Full Fine-Tuning* de todos os parâmetros ou do encoder ativo).
   - *Estratégia 2:* Módulos Adaptadores residuais (*Bottleneck Adapters* conforme ALTA original).
   - *Estratégia 3:* Adaptação de Baixo Posto (*LoRA*) aplicada sistematicamente nas projeções dos encoders.
5. **Critérios de Eficiência Mensurados:** Parâmetros treináveis (absoluto e percentual), pico de memória GPU (VRAM em GB), tempo por época de treino e GPU-hours acumuladas.

### 3.2 O que NÃO ESTÁ no escopo
1. **Desenvolvimento de novos modelos fundacionais do zero:** Os pesos de partida serão herdados de modelos pré-treinados consolidados (MRM e CXR-BERT).
2. **Sistemas autônomos de diagnóstico ou emissão de laudos:** Não haverá geração de texto livre (*report generation*) nem ferramentas de apoio à decisão clínica primária.
3. **Múltiplas modalidades heterogêneas simultâneas:** Tomografia computadorizada (TC), ressonância magnética (RM) e ultrassonografia estão explicitamente excluídas.
4. **Promessas de aceleração de inferência para todas as técnicas:** O foco primário é a **eficiência durante a adaptação (treinamento)**.

---

## 4. Hipóteses Formais de Pesquisa

- **Hipótese 1 ($H_1$ — Eficiência de Treinamento):**
  A aplicação de estratégias PEFT (Adapters e LoRA) na adaptação multimodal radiológica reduz o número de parâmetros ajustados em pelo menos 80% e o pico de consumo de memória VRAM durante o treinamento em pelo menos 30% em comparação ao ajuste convencional completo (*Full Fine-Tuning*), sob idênticas configurações de lote (*batch size*) e otimizador.

- **Hipótese 2 ($H_2$ — Preservação do Alinhamento Multimodal):**
  Estratégias de baixo posto (LoRA) e módulos adaptadores preservam métricas de alinhamento multimodal ($Recall@1$, $Recall@5$ e $Median\ Rank$) com uma degradação de desempenho estatisticamente não superior a 3% em relação ao ajuste convencional completo, demonstrando que a esparsidade paramétrica na adaptação é suficiente para capturar a semântica de alinhamento imagem-relatório.

- **Hipótese 3 ($H_3$ — Sensibilidade à Escala de Dados / Data-Efficiency):**
  Sob regimes de escassez de dados pareados de treinamento (e.g., 25% e 50% dos dados originais), técnicas baseadas em LoRA e Adapters apresentam menor degradação proporcional de alinhamento ($Recall@K$) em relação ao *Full Fine-Tuning*, devido à forte regularização implícita imposta pela restrição de posto e congelamento do *backbone*.

---

## 5. Objetivos do Projeto

### 5.1 Objetivo Geral
Investigar, comparar e caracterizar experimentalmente a eficácia e o custo computacional de técnicas de adaptação eficiente de parâmetros (Adapters e LoRA) em modelos de visão e linguagem para alinhamento multimodal entre radiografias de tórax e relatórios clínicos, estabelecendo o compromisso ótimo entre economia de recursos e qualidade das representações aprendidas.

### 5.2 Objetivos Específicos
1. **Aprofundamento Teórico e Mapeamento Arquitetural:**
   Dissecar a arquitetura ALTA, isolando seus componentes treináveis e congelados, bem como os fluxos de alinhamento contrastivo global e local.
2. **Desenho e Implementação dos Módulos PEFT:**
   Implementar módulos de adaptação de baixo posto (LoRA) compatíveis com a arquitetura do ALTA, permitindo sua injeção seletiva nas projeções de atenção e blocos lineares do encoder visual e textual.
3. **Definição de Baseline de Comparação Controlada:**
   Configurar o ambiente experimental para executar o ajuste convencional completo (*Full Fine-Tuning*) e a versão nativa baseada em *Adapters* sob idênticas divisões de dados, sementes e hiperparâmetros de otimização.
4. **Condução dos Experimentos Controlados:**
   Executar os ensaios de treinamento para as três estratégias principais (Fine-tuning, Adapters, LoRA) medindo rigorosamente parâmetros treináveis, memória de pico de GPU, tempo de convergência e GPU-hours.
5. **Avaliação da Qualidade de Alinhamento:**
   Submeter os modelos resultantes aos protocolos padronizados de *cross-modal retrieval* (CheXpert 5x200 / MIMIC test split), mensurando $Recall@1$, $Recall@5$, $Recall@10$ e *Median Rank* nas direções Imagem $\to$ Texto e Texto $\to$ Imagem.
6. **Análise de Sensibilidade a Volume de Dados:**
   Conduzir estudo de ablação avaliando a robustez de cada técnica conforme se reduz a disponibilidade de dados pareados de treino (100%, 50%, 25%).
7. **Consolidação dos Resultados e Publicação:**
   Produzir relatório científico detalhado e a proposta formal estruturada para apresentação ao orientador e submissão acadêmica.

---

## 6. Contribuições Esperadas

1. **Comparação experimental controlada:** Avaliação empírica direta entre Adapters e LoRA na arquitetura multimodal ALTA (ViT + MRM e CXR-BERT).
2. **Caracterização de eficiência computacional:** Levantamento sistemático de parâmetros atualizados, consumo real de memória de vídeo e tempo de processamento.
3. **Análise de sensibilidade a dados:** Avaliação da retenção de desempenho sob redução na quantidade de pares imagem-texto disponíveis para treinamento.

---

## 7. Critérios de Sucesso

| Critério | Indicador Objetivo | Meta Mínima de Aceitação |
| :--- | :--- | :--- |
| **Reprodutibilidade** | Código e sementes documentados | 100% dos experimentos reexecutáveis com variação $< 1\%$ |
| **Eficiência Paramétrica** | $\%$ de parâmetros ajustados | $< 10\%$ do total do modelo nos métodos PEFT |
| **Qualidade de Alinhamento** | $Recall@5$ em $I \to T$ e $T \to I$ | Desempenho dentro de $95\%$ do *Full Fine-Tuning* |
| **Consumo de Memória** | Pico de VRAM em GB | Redução de pelo menos $25\%$ no consumo de pico de ativações e gradientes |
| **Robustez** | Variação inter-execuções (3 sementes) | Desvio padrão inferior a 1.5 pontos percentuais em $R@5$ |

