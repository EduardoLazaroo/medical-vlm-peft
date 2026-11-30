# Definição da Pesquisa: Problema, Hipóteses e Objetivos

Documento de especificação formal do problema de pesquisa, hipóteses de trabalho, objetivos e delimitações do projeto.

**Estado atual:** há contagens em um encoder visual simplificado e testes
sintéticos do ALTA original e das variantes. Treinamento multimodal com dados
reais, recuperação e medições de GPU permanecem planejados.

---

## 1. Problema Científico

### 1.1 Contexto
A adaptação de Modelos de Visão e Linguagem (VLMs) para o domínio médico-radiológico requer tradicionalmente o ajuste de centenas de milhões de parâmetros (*Full Fine-Tuning*) sobre vastas coleções de exames de imagem e relatórios pareados. Esse processo impõe barreiras computacionais severas (infraestrutura de múltiplos nós de GPU de alta densidade) e riscos metodológicos elevados (esquecimento catastrófico e *overfitting* em conjuntos de dados clínicos especializados).

### 1.2 O Problema Específico
Embora métodos de *Parameter-Efficient Fine-Tuning* (PEFT), como módulos adaptadores (*Adapters*) e adaptação de baixo posto (*LoRA*), tenham mostrado sucesso em processamento de linguagem natural e visão unimodal, o compromisso (*trade-off*) entre custo de adaptação e alinhamento imagem-texto merece investigação controlada no contexto do ALTA. A delimitação da lacuna e qualquer afirmação de ineditismo dependem da revisão da literatura.

---

## 2. Pergunta Científica Central

> **"Em que medida a substituição controlada dos adaptadores visuais do ALTA por LoRA altera o custo computacional de adaptação e preserva a qualidade da recuperação cruzada imagem-laudo em radiografias de tórax, sob a mesma política textual e mesma inicialização pré-treinada?"**

---

## 3. Delimitações e Escopo

Para garantir a viabilidade, controlabilidade e rigor científico do projeto, as fronteiras da pesquisa foram estritamente delimitadas:

### 3.1 O que ESTÁ no escopo
1. **Domínio Radiológico Estrito:** Radiografias de tórax pareadas com relatórios clínicos textuais correspondentes.
2. **Tarefa Avaliativa Central:** Recuperação cruzada multimodal (*Cross-Modal Retrieval*): Imagem-para-Texto ($I \to T$) e Texto-para-Imagem ($T \to I$).
3. **Arquitetura Base:** Modelo de dois codificadores (*dual-encoder*) baseado no ALTA (Vision Transformer pré-treinado com MRM + CXR-BERT).
4. **Estratégias de Adaptação Comparadas:**
   - *E0:* Inicialização compartilhada sem atualização; as projeções visuais ainda não alinhadas podem ser aleatórias.
   - *E1:* Ajuste visual denso das matrizes do backbone visual sem adapters visuais; embeddings posicionais fixos permanecem fixos; política textual igual à de E2.
   - *E2:* ALTA original, incluindo adapters visuais (`attn` e `mlp`) e textuais e a política original de parâmetros treináveis.
   - *E3:* LoRA nas projeções QKV e de saída da atenção visual (`attn`), sem adapters visuais; adapters textuais e demais componentes compartilhados seguem a mesma política de E2.
   - *E3-MLP (ablação):* LoRA aplicado à atenção e às camadas lineares do bloco MLP visual (`attn_mlp`, $r=8$), isolando o efeito da família PEFT frente à localização.
5. **Critérios de Eficiência Planejados:** Parâmetros treináveis, pico de memória GPU, tempo por época, amostras por segundo e GPU-hours.

### 3.2 O que NÃO ESTÁ no escopo
1. **Desenvolvimento de novos modelos fundacionais do zero:** Os pesos de partida serão herdados de modelos pré-treinados consolidados (MRM e CXR-BERT).
2. **Sistemas autônomos de diagnóstico ou emissão de laudos:** Não haverá geração de texto livre (*report generation*) nem ferramentas de apoio à decisão clínica primária.
3. **Múltiplas modalidades heterogêneas simultâneas:** Tomografia computadorizada (TC), ressonância magnética (RM) e ultrassonografia estão explicitamente excluídas.
4. **Promessas de aceleração de inferência para todas as técnicas:** O foco primário é a **eficiência durante a adaptação (treinamento)**.

---

## 4. Hipóteses Formais de Pesquisa

- **Hipótese 1 ($H_1$ — Eficiência de Treinamento):**
  E3 reduz parâmetros treináveis em relação a E1. A diferença de VRAM e de
  tempo entre E1, E2 e E3 é uma questão empírica separada, sem redução
  garantida apenas pela contagem de parâmetros.

- **Hipótese 2 ($H_2$ — Preservação do Alinhamento Multimodal):**
  E3 com rank 8 não é inferior a E2 no Recall@5 imagem-para-texto por
  estudo, sob margem operacional preliminar de **3 pontos percentuais**.
  O limite inferior unilateral de 95% da diferença E3 − E2, obtido por
  bootstrap pareado por paciente, deve ser maior que −3 p.p. A margem é
  proposta para discussão com o orientador **antes de examinar o teste**;
  não representa limite clínico validado. Se não for aprovada previamente,
  a comparação será relatada como exploratória, sem alegar não inferioridade.

- **Hipótese 3 ($H_3$ — Sensibilidade à Escala de Dados / Data-Efficiency):**
  Questão exploratória complementar: como o desempenho relativo varia com
  a quantidade de pares? Será executada apenas se houver viabilidade.

---

## 5. Objetivos do Projeto

### 5.1 Objetivo Geral
Investigar, comparar e caracterizar experimentalmente a eficácia e o custo computacional de técnicas de adaptação eficiente de parâmetros (Adapters e LoRA) em modelos de visão e linguagem para alinhamento multimodal entre radiografias de tórax e relatórios clínicos, caracterizando o compromisso entre economia de recursos e qualidade das representações aprendidas.

### 5.2 Objetivos Específicos
1. **Aprofundamento Teórico e Mapeamento Arquitetural:**
   Dissecar a arquitetura ALTA, isolando seus componentes treináveis e congelados, bem como os fluxos de alinhamento contrastivo global e local.
2. **Desenho e Implementação dos Módulos PEFT:**
   Implementar LoRA seletivo no encoder visual, preservando a política textual do ALTA original nas três estratégias principais.
3. **Definição de Baseline de Comparação Controlada:**
   Comparar ajuste visual, ALTA original e LoRA visual sob as mesmas divisões, sementes, inicialização compartilhada e orçamento experimental.
4. **Condução dos Experimentos Controlados:**
   Executar os ensaios de treinamento para as três estratégias principais (Fine-tuning, Adapters, LoRA) medindo rigorosamente parâmetros treináveis, memória de pico de GPU, tempo de convergência e GPU-hours.
5. **Avaliação da Qualidade de Alinhamento:**
   Avaliar os modelos em pares validados do conjunto de teste MIMIC e,
   se viável, do CheXpert, mensurando $Recall@1$, $Recall@5$, $Recall@10$
   e *Median Rank* em ambas as direções. O protocolo por categoria do ALTA
   no CheXpert utiliza P@K e não é diretamente equivalente.
6. **Análise de Sensibilidade a Volume de Dados:**
   Se viável, avaliar o comportamento de cada técnica conforme se reduz a disponibilidade de dados pareados de treino.
7. **Consolidação dos Resultados e Publicação:**
   Produzir relatório científico detalhado e a proposta formal estruturada para apresentação ao orientador e submissão acadêmica.

---

## 6. Contribuições Esperadas

1. **Comparação experimental controlada:** Avaliação empírica direta entre Adapters e LoRA na arquitetura multimodal ALTA (ViT + MRM e CXR-BERT).
2. **Caracterização de eficiência computacional:** Levantamento sistemático de parâmetros atualizados, consumo real de memória de vídeo e tempo de processamento.
3. **Análise de sensibilidade a dados (opcional):** Avaliação da retenção de desempenho sob redução na quantidade de pares imagem-texto disponíveis para treinamento.

---

## 7. Critérios de Sucesso

| Critério | Indicador Objetivo | Meta Mínima de Aceitação |
| :--- | :--- | :--- |
| **Reprodutibilidade** | Código, dados autorizados, ambiente, configurações e sementes | Protocolo documentado e reexecutável |
| **Eficiência Paramétrica** | Quantidade e porcentagem de parâmetros ajustados | Contagem comparável em todas as estratégias |
| **Qualidade de Alinhamento** | $Recall@K$ e *Median Rank* em ambas as direções | H2: limite inferior unilateral acima de −3 p.p., se margem aprovada antes do teste |
| **Custo de Treinamento** | Pico de VRAM, tempo e GPU-hours | Medições reais nas mesmas condições de hardware |
| **Robustez** | Variação entre sementes | Repetições e incerteza relatadas, sem garantir um resultado específico |

