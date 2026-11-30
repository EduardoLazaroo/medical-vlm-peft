# Plano Experimental e Protocolo de Avaliação

Este é um protocolo de pesquisa, não um relatório de resultados clínicos.
Existem testes sintéticos do ALTA e das variantes; ainda não foram realizados
treinamentos ou avaliações com dados médicos autorizados.

## 1. Referência: manter o ALTA original

O experimento E2 preserva a arquitetura e a política original do código ALTA:
ViT-B de 12 blocos e dimensão 768, CXR-BERT com adapters na atenção e no MLP,
adapters também no encoder visual e componentes auxiliares treináveis conforme
`mark_only_ALTA_as_trainable`. A política original inclui, por exemplo,
normalizações e cabeças textuais; portanto, “CXR-BERT inteiramente congelado”
seria uma descrição incorreta.

O treinamento mantém as quatro perdas retornadas pelo modelo: contraste global,
contraste local, reconstrução de imagem mascarada e reconstrução de texto
mascarado. O artigo escreve pesos para essas perdas; o loop disponibilizado
as soma com peso unitário. A frontal é preparada em 448 × 448 para reconstrução
e reduzida a 224 × 224 para o encoder; vistas adicionais usam 224 × 224.

O código em `alta_repo/` não é alterado. O loop externo em `src/train_alta.py`
mantém modelo, perdas e política E2, mas corrige tratamento do lote,
acumulação e verificação de valores não finitos. Ele é limitado a **uma GPU
CUDA** e não constitui reprodução bit a bit do treinamento distribuído oficial.

## 2. Comparações controladas

| Código | Estratégia | Encoder visual | Encoder textual e auxiliares |
| :--- | :--- | :--- | :--- |
| E0 | Inicialização congelada | Topologia ALTA, sem atualização | Sem atualização; projeções visuais ainda podem ser aleatórias |
| E1 | Ajuste visual completo | Matrizes do backbone treináveis, sem adapters visuais; posição fixa preservada | Política original ALTA |
| E2 | **ALTA original** | Adapters visuais e componentes selecionados pelo ALTA | Adapters textuais e política original ALTA |
| E3 | LoRA visual (`attn`) | Backbone congelado, sem adapters visuais; LoRA na QKV conjunta e na saída da atenção | Política original ALTA, inclusive adapters textuais |
| E3-MLP | Ablação LoRA (`attn+mlp`) | Backbone congelado, sem adapters visuais; LoRA em `qkv`, `proj`, `fc1` e `fc2` ($r=8$) | Política original ALTA, inclusive adapters textuais |

E1 e E3 preservam os mesmos pesos compartilhados e as mesmas quatro perdas de
E2, mudando apenas a estratégia no encoder visual. E3 **não é LoRA puro nos
dois encoders**: mantém os adapters textuais para controlar essa variável.
As variantes só removem adapters visuais de saída inicialmente nula; um
checkpoint com adapters visuais já treinados é recusado para esse início.

Todos devem partir do mesmo checkpoint MRM, dos mesmos arquivos CXR-BERT, dados,
pré-processamento, seeds e orçamento. O checkpoint ALTA já treinado dos autores,
se obtido, é uma referência externa separada, não o ponto inicial de apenas E2.
E0 mede o ponto de partida, mas uma cabeça visual aleatória não equivale a um
VLM zero-shot pré-alinhado.

O rank **8** é candidato primário de E3; ranks 4 e 16 são análises secundárias.
Comparar E1, E2 e três ranks em três seeds implica 15 treinamentos, sem contar
E0, ajuste de hiperparâmetros ou estudos com menos dados. As configurações devem
ser escolhidas na validação, nunca pelo melhor resultado no teste. Como o
orçamento de parâmetros difere, interpretar uma **curva custo–desempenho**;
comparações com orçamentos semelhantes são ablações adicionais, se viáveis.

## 3. Dados e prevenção de vazamento

MIMIC-CXR-JPG fornece imagens e rótulos; os laudos são obtidos separadamente do
MIMIC-CXR. Ambos exigem credenciamento e acordo de uso. Os dados e checkpoints
devem permanecer fora do repositório, e não devem ser compartilhados.

O validador requer três CSVs (`train`, `valid`, `test`) com:

```text
subject_id,study_id,image_path,auxview_image_path,last_image_path,last_auxview_image_path,report
```

As imagens devem ter caminhos absolutos; vistas ausentes usam exatamente `-1`.
Um índice independente, derivado de metadados confiáveis, deve conter:

```text
image_path,subject_id,study_id,study_datetime
```

`study_datetime` deve estar em ISO 8601 com data e hora. O validador verifica
existência dos arquivos referenciados, separação de pacientes, correspondência
das vistas com paciente e estudo e anterioridade das imagens prévias. Ele não
prova que os metadados de origem estejam corretos nem verifica quais pacientes
entraram no pré-treinamento dos pesos MRM/CXR-BERT: essa proveniência precisa
ser investigada separadamente.

```bash
python -m src.validate_data \
  --train /dados/train.csv --valid /dados/valid.csv --test /dados/test.csv \
  --image-index /dados/image_index.csv
```

O CSV de treinamento deve se chamar `train.csv`, como esperado pelo leitor
original. Um lote físico global de tamanho 1 não fornece negativos
contrastivos; o loop externo exige pelo menos dois registros por lote. Acumular
gradientes não equivale a ampliar o conjunto de negativos do lote físico.

## 4. Treinamento e avaliação planejados

Instalar `requirements-experiment.txt` em ambiente isolado, obter os pesos e
preparar os dados autorizados. CXR-BERT deve estar em
`alta_repo/BiomedVLP-CXR-BERT-specialized`; o checkpoint MRM é informado no
comando. Por padrão, checkpoints são lidos com `weights_only=True`. A opção
`--trust-checkpoint-pickle` só deve ser usada após verificar a procedência:
pickle pode executar código ao ser carregado.

Exemplo de piloto, a adaptar aos caminhos e recursos reais:

```bash
python -m src.train_alta \
  --train /dados/train.csv --valid /dados/valid.csv --test /dados/test.csv \
  --image-index /dados/image_index.csv --mrm-checkpoint /pesos/MRM.pth \
  --output-dir /experimentos/alta-seed42 --strategy alta \
  --batch-size 2 --accumulation 1 --epochs 1 --warmup-epochs 0 --seed 42
```

Para E1 use `--strategy visual_full`; para E3, `--strategy visual_lora --rank 8`
(com `--lora-scope attn_mlp` para a ablação E3-MLP); para E0, `--strategy frozen`.
Quando `--lr` é omitido, `train_alta.py` escala `--blr` (padrão `1.5e-4`, como no
ALTA original) por `(batch_size * accumulation) / 256`; para calibrar taxa de
aprendizado específica por estratégia na validação, informe `--lr` explicitamente
e passe `--allow-strategy-lr` ao `compare_alta.py`. Cada execução requer um
diretório novo **fora do repositório**. O código registra hashes dos insumos e do
código, configuração, parâmetros treináveis, versões, GPU e métricas por época.
O checkpoint salva modelo, otimizador e escalador AMP (`GradScaler` persistente
entre épocas), com suporte a retomada (`--resume`) e salvamento periódico
(`--save-every`) para seleção da melhor época na validação.

Avaliação, primeiro na validação:

```bash
python -m src.evaluate_alta \
  --train /dados/train.csv --valid /dados/valid.csv --test /dados/test.csv \
  --image-index /dados/image_index.csv \
  --checkpoint /experimentos/alta-seed42/checkpoint-latest.pt \
  --output-dir /experimentos/alta-seed42-valid --strategy alta --split valid
```

O avaliador usa a frontal atual e o laudo, com Recall@1/5/10 e Median Rank nas
duas direções. IDs de estudo permitem múltiplos positivos; a comparação exata
por estudo ainda pode tratar laudos clinicamente equivalentes de estudos
diferentes como negativos. Com `--category-column NOME`, também calcula P@5,
P@10 e P@100 por categoria, separadamente. Isso só reproduz o benchmark do
artigo se amostras, categorias e pré-processamento também forem equivalentes.

Para análise pareada, `--save-private-ranks` grava identificadores e ranks em
arquivo privado fora do repositório. Esses arquivos continuam sujeitos às
regras dos dados e não devem ser enviados ao Git. A comparação exige três seeds
pareadas, mesmas consultas, proveniência e protocolo:

```bash
python -m src.compare_alta \
  --reference /experimentos/alta-42-test/private-ranks.json \
              /experimentos/alta-123-test/private-ranks.json \
              /experimentos/alta-456-test/private-ranks.json \
  --candidate /experimentos/lora-42-test/private-ranks.json \
              /experimentos/lora-123-test/private-ranks.json \
              /experimentos/lora-456-test/private-ranks.json \
  --margin-pp 3 --k 5 --direction i2t --output /experimentos/comparacao.json
```

Use o teste apenas após congelar protocolo, rank e margem; o avaliador exige
`--confirm-final-protocol` junto de `--split test`. As consultas e seus IDs
não são incluídos no resultado agregado.

## 5. Hipóteses, inferência e custos

- **H1:** E3 atualiza menos parâmetros que E1. Memória e tempo são medidos
  separadamente; redução de parâmetros não garante redução proporcional.
- **H2 primária:** E3 rank 8 não é inferior a E2 em Recall@5 imagem → texto,
  por estudo. A margem operacional proposta é **3 pontos percentuais** e
  precisa ser acordada com o orientador antes do teste. O limite inferior
  unilateral de 95% da diferença E3 − E2 deve ser maior que −3 p.p.
- **H3 exploratória:** comparar frações de dados apenas se houver viabilidade.

O bootstrap pareado reamostra pacientes, preservando suas consultas e as
mesmas seeds em ambos os métodos. A métrica é ponderada por consulta. O
intervalo estima incerteza de amostragem dos pacientes **condicional aos modelos
treinados**; três seeds não caracterizam plenamente a variabilidade de treino.
Relatar também os resultados individuais por seed e as duas direções de
recuperação. A margem não é um critério clínico validado.

O tempo por época inclui carregamento e processamento dos lotes, mas não
inclui preparação inicial de dados, hashes, carregamento dos pesos ou gravação
dos checkpoints. Em uma
GPU, GPU-hours = segundos de época / 3600. O pico usa memória alocada pelo
PyTorch CUDA após reiniciar a estatística; não é toda a memória reservada ou
usada por outros processos. O perfilador auxiliar mede forward/backward sem
passo de otimizador e não substitui esse ciclo de treinamento.

## 6. Limitações e decisões pendentes

- O acesso a MIMIC, pesos e GPU ainda não foi comprovado; o link dos pesos ALTA
  retornou 404 sem autenticação na verificação de 30/11/2026.
- O ambiente externo testado usa `timm==0.6.12` e `transformers==4.32.1`, pois
  as versões declaradas no repositório original são inconsistentes com seu
  código. O caminho CUDA e os checkpoints reais ainda precisam de piloto.
- Dados MIMIC são de uma instituição e laudos em inglês; não há demonstração
  de desempenho em outras populações ou de uso clínico.
- A margem de 3 p.p., as divisões, o hardware e a adequação da contribuição
  devem ser confirmados com o orientador antes de fixar o protocolo final.
