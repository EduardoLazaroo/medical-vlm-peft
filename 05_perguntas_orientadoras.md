# Perguntas Orientadoras para a Defesa da Proposta

Este guia distingue o que é conhecido, o que foi implementado e o que ainda
precisa ser demonstrado. Ele não substitui a leitura dos artigos nem a decisão
do orientador sobre o protocolo.

## 1. Qual problema estamos investigando?

Comparar o custo de adaptação e a recuperação imagem–laudo ao substituir os
adapters **visuais** do ALTA por LoRA, mantendo a política textual original.
Não estamos propondo diagnóstico, geração de laudos ou implantação clínica.

## 2. Qual é a pergunta principal?

No ALTA, LoRA visual pode reduzir parâmetros e custo de adaptação mantendo
recuperação por estudo próxima à obtida com os adapters visuais originais?
“Custo” será decomposto em parâmetros, tempo, pico de memória e GPU-hours;
nenhuma dessas dimensões deve ser inferida apenas de outra.

## 3. O que o ALTA original faz?

O [ALTA](https://arxiv.org/abs/2506.08990) parte de um encoder visual MRM e
do CXR-BERT, inclui adapters em **ambos** os encoders e usa informações
temporais e de múltiplas vistas quando disponíveis. Sua configuração padrão
no código é ViT-B, com 12 blocos e dimensão 768. Pesos densos são em grande
parte congelados, mas adapters, normalizações e componentes auxiliares
selecionados permanecem treináveis.

## 4. Quais são as quatro perdas?

Contraste global imagem–texto, contraste local entre regiões e tokens,
reconstrução da imagem mascarada (MIM) e reconstrução do texto mascarado
(MLM). O artigo apresenta pesos para os componentes; o loop fornecido soma os
quatro com peso unitário. A imagem frontal é processada em 224 × 224 pelo
encoder e usada em 448 × 448 como alvo de reconstrução.

## 5. Como o texto recebe informação visual?

Na ramificação MLM, a representação visual é projetada e somada aos embeddings
dos tokens mascarados. A metade textual usada para o contraste é processada sem
essa adição visual. Na recuperação, imagem e texto são codificados separadamente.

## 6. Qual é a hipótese principal?

Como proposta a ser acordada **antes do teste**, E3 com rank 8 será considerado
não inferior a E2 se o limite inferior unilateral de 95% da diferença de
Recall@5 imagem → texto, por estudo, for maior que **−3 pontos percentuais**.
Essa margem é operacional e provisória, não um limite clínico estabelecido.
Sem aprovação prévia da margem, relatar a comparação como exploratória.

## 7. Por que pontos percentuais e não porcentagem relativa?

Uma queda de 70% para 67% corresponde a **3 pontos percentuais**; sua queda
relativa é aproximadamente 4,3%. Confundir as duas unidades muda a hipótese.
O código de comparação recebe a margem explicitamente em pontos percentuais.

## 8. Quais métodos serão comparados?

| Código | Visual | Textual e auxiliares |
| :--- | :--- | :--- |
| E0 | Inicialização congelada | Congelados |
| E1 | Ajuste visual, sem adapters visuais | Política original ALTA |
| E2 | Adapters originais | Política original ALTA, incluindo adapters |
| E3 | LoRA visual, sem adapters visuais | Mesma política textual de E2 |

E2 mantém o ALTA original. E3 não é LoRA nos dois encoders: ele mantém adapters
textuais para controlar essa variável. E0 pode ter projeções visuais aleatórias
e, portanto, não é necessariamente um VLM pré-alinhado.

## 9. Por que não chamar E1 de ajuste completo do VLM?

E1 ajusta as matrizes do backbone **visual** e preserva embeddings posicionais
fixos. O backbone textual não recebe ajuste completo; sua política é a mesma de
E2. “Full fine-tuning de todo o VLM” descreveria outro experimento.

## 10. Onde LoRA é aplicado e o que é atualizado?

Na projeção QKV conjunta e na projeção de saída da atenção visual. A atualização
é $W=W_0+\frac{\alpha}{r}BA$; neste protocolo $\alpha=2r$. QKV conjunta inclui
consulta, chave **e** valor, não apenas Q e V. As matrizes $A$ e $B$ são
treináveis; o peso-base permanece congelado. Os adapters textuais continuam
treináveis segundo a regra original do ALTA.

## 11. Adapter e LoRA começam alterando a saída?

No início, a projeção final dos adapters visuais e a matriz $B$ do LoRA são
zero. Assim, o ramo adicional começa com saída nula. Num adapter com atalho,
a saída completa é a própria entrada: identidade é $f(x)=x$, não $f(x)=0$.
As variantes recusam remover silenciosamente adapters visuais já treinados.

## 12. O que significam temperatura e logit scale?

Se a temperatura é $\tau=0{,}07$, a similaridade é multiplicada por
$1/\tau$. O parâmetro aprendido do ALTA é $s=\log(1/\tau)$, e o código
utiliza $\exp(s)$ como multiplicador. Portanto, $s$ não é a própria
temperatura $\tau$.

## 13. O que é Recall@K neste projeto?

Para cada consulta, verifica-se se **ao menos um** item positivo do mesmo
estudo aparece entre os $K$ primeiros. Isso é calculado nas duas direções.
Median Rank é a mediana da posição do primeiro positivo. Se um estudo possui
várias imagens ou textos relevantes, todos devem ser associados ao mesmo ID.

## 14. Recall por estudo é igual ao P@K do artigo?

Não. No CheXpert 5×200, o ALTA usa precisão por categoria: a fração dos $K$
resultados que pertence à categoria da consulta. Recall por estudo verifica a
presença de um par de estudo. O projeto implementa as duas fórmulas
separadamente; números só são comparáveis ao artigo com dados e
pré-processamento equivalentes.

## 15. A recuperação por estudo mede entendimento clínico?

Ela mede correspondência definida pelos IDs, não correção clínica. Dois laudos
de estudos distintos podem ser semanticamente equivalentes e ainda assim não
serem positivos no protocolo exato. Deve-se discutir essa limitação e, quando
possível, complementar a análise com relevância por categoria e avaliação
externa apropriada.

## 16. Por que menos parâmetros não garantem menos VRAM ou tempo?

Ativações, backbone congelado, decoder, otimizador e comunicação também têm
custo. Por isso, serão medidos pico de memória CUDA, tempo por época e
GPU-hours, além da contagem. Os valores do benchmark local são apenas uma
contagem em um encoder visual simplificado e estimativas FP32.

## 17. O que o bootstrap mede?

Ele reamostra pacientes, mantendo juntas as consultas de cada paciente e os
resultados pareados das mesmas seeds. O intervalo estima incerteza de
amostragem de pacientes **para os modelos treinados disponíveis**; não
quantifica completamente a variabilidade de treinamento entre seeds. Devem
ser mostrados também os resultados de cada seed.

## 18. Três seeds são prova definitiva?

Não. São um mínimo inicial para observar variabilidade, não uma garantia de
precisão estatística ou generalização. O número de pacientes, o tamanho do
efeito e o custo determinam a precisão; a suficiência deve ser verificada
antes de conclusões fortes.

## 19. Por que controlar o orçamento de parâmetros?

Se um método tiver muito mais parâmetros treináveis, a diferença pode refletir
capacidade, não somente a família de adaptação. A comparação principal mostra
o compromisso custo–qualidade; uma ablação com orçamentos semelhantes ajuda a
separar esses fatores. O rank 8 é primário; ranks 4 e 16 são secundários.

## 20. Por que acumulação não substitui um lote contrastivo maior?

A perda contrastiva encontra negativos dentro do lote físico ou dos processos
participantes. Somar gradientes de minibatches menores não cria comparações
entre amostras de minibatches distintos. Com lote global 1, não há negativos
e o gradiente da perda contrastiva padrão é nulo.

## 21. Como prevenir vazamento de dados?

Dividir por paciente, validar IDs e imagens com índice independente e assegurar
que vistas anteriores pertençam ao mesmo paciente e sejam anteriores ao estudo
atual. Também investigar a composição do pré-treinamento MRM e CXR-BERT:
se pacientes de teste já foram usados ali, o teste não é totalmente independente.
O validador do projeto não consegue provar essa proveniência sozinho.

## 22. Qual a contribuição diante dos trabalhos anteriores?

[Lian et al. (2024)](https://arxiv.org/abs/2401.12215) já estudaram LoRA em
MRM para classificação visual; [Dutt et al. (2024)](https://proceedings.mlr.press/v250/dutt24a.html)
avaliaram PEFT em classificação e geração; [ACE-LoRA (2026)](https://arxiv.org/abs/2603.17079)
adaptou um VLM médico com LoRA. A oportunidade proposta é a comparação
controlada sobre o ALTA original para recuperação por estudo e custo medido.
Isso é uma lacuna **a confirmar**, não prova de ineditismo.

## 23. Como será garantida a comparabilidade?

Mesmos dados e divisões, checkpoint MRM, arquivos CXR-BERT, código, seeds,
hardware e configuração principal. O projeto registra hashes de insumos e
código e recusa comparação pareada com proveniência ou protocolo divergentes.
Parâmetros treináveis e camadas injetadas são registrados por execução.

## 24. O que falta para executar a pesquisa real?

Credenciamento e termos de uso para os dois projetos MIMIC; dados e índice
validados; pesos MRM e CXR-BERT; GPU CUDA; e piloto de treinamento/avaliação.
O link dos pesos ALTA informado pelos autores retornou 404 sem autenticação
na verificação de 30/11/2026. Não há resultados reais neste repositório.

## 25. O que dizer se a GPU ou os dados não estiverem disponíveis?

Não declarar viabilidade nem desempenho como fatos. Apresentar o protocolo,
testes sintéticos e plano alternativo; reduzir escopo ou investigar outra base
somente após verificar licença, pareamento, IDs de pacientes e disponibilidade
de vistas temporais. Open-i/IU X-Ray não deve ser assumido como equivalente
ao MIMIC longitudinal.

## 26. O código novo reproduz exatamente o treinamento oficial?

Não. O **modelo, a política E2 e as quatro perdas** são preservados, mas o
loop externo usa uma GPU CUDA, valida os dados e corrige acumulação e formatos.
O ambiente também usa versões de dependências compatíveis com o código
disponível. São necessárias medições e reprodução com pesos reais antes de
alegar equivalência numérica ao artigo.

## 27. Quais decisões levar ao orientador?

Confirmar a relevância da comparação visual mantendo adapters textuais,
a margem provisória de 3 p.p., a métrica primária, a infraestrutura e os
dados disponíveis, a forma de validar pré-treinamento e o que a primeira
entrega deve conter. Todas devem ser registradas antes de usar o teste final.
