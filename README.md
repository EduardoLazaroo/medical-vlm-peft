# Adaptação Eficiente de VLMs em Radiografia de Tórax

Pesquisa proposta para comparar fine-tuning visual, adapters e LoRA no alinhamento
entre radiografias de tórax e laudos, tomando o ALTA como referência.

## Estado atual

- **Implementado e verificado sinteticamente:** ALTA original e variantes
  visuais executam suas quatro perdas; há validação de dados, recuperação com
  múltiplos positivos, comparação pareada e testes de checkpoint LoRA.
- **Estimado, não medido:** memória dos estados AdamW e dos gradientes em FP32.
  Veja [benchmark_results.md](benchmark_results.md) para as hipóteses e os números.
- **Ainda não realizado:** piloto CUDA com pesos e dados reais, Recall@K real,
  tempo de treinamento, pico de VRAM e GPU-hours. O encoder do benchmark estático
  não é o ALTA completo e não usa pesos pré-treinados nem laudos.

## Estrutura

```text
medical-vlm-peft/
├── plano.txt                    # Planejamento original
├── 01_fichamento_ALTA.md        # Artigo e código de referência
├── 02_matriz_bibliografica.md    # Revisão bibliográfica
├── 03_definicao_pesquisa.md     # Problema, hipóteses e objetivos
├── 04_plano_experimental.md     # Protocolo experimental planejado
├── 05_perguntas_orientadoras.md # Guia de defesa e decisões pendentes
├── benchmark_results.md         # Contagens e estimativas do modelo simplificado
├── requirements-profile.txt     # Dependências dos testes e do perfil estático
├── requirements-experiment.txt  # Dependências da integração com o ALTA
├── proposta_overleaf/           # Fontes LaTeX da proposta
├── proposta_overleaf.zip        # Pacote para o Overleaf
├── alta_repo/                  # Código e licença CC BY-NC 4.0 do ALTA
├── src/                        # LoRA, métricas, perfilamento e testes
└── tools/package_overleaf.py   # Geração do pacote Overleaf
```

O planejamento original e seu checklist atualizado permanecem em `plano.txt`;
as decisões e o estado atual estão nos documentos de trabalho e na proposta.

## Executar testes e perfil estático

Em um ambiente virtual Python, instale as dependências reduzidas:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-experiment.txt
```

Essa configuração foi testada no macOS com Python 3.9.6 para testes sintéticos;
ela não instala dados nem pesos e não comprova o treinamento real em CUDA.
O ambiente externo usa `timm==0.6.12` e `transformers==4.32.1`, diferentes das
versões conflitantes declaradas no projeto original. A execução distribuída
oficial continua descrita em [alta_repo/README.md](alta_repo/README.md).

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 python -m unittest discover -s src -p 'test_*.py' -v
python src/test_synthetic_alignment.py
python src/run_peft_benchmark.py
python tools/package_overleaf.py
```

O benchmark recria `benchmark_results.md`. E1 e E3 usam o backbone sem adapters;
E2 adiciona adapters visuais. Ele **não** inclui os adapters textuais do ALTA
original e não substitui o experimento multimodal. O módulo LoRA exige caminhos
completos explícitos, e o relatório lista os alvos do encoder simplificado.

## Comparação com o ALTA original

O código original em `alta_repo/` permanece intacto. A camada externa oferece:

- **E0:** inicialização ALTA congelada; cabeças visuais podem ser aleatórias.
- **E1:** ajuste das matrizes visuais, sem adapters visuais.
- **E2:** ALTA original, incluindo adapters visuais e textuais.
- **E3:** LoRA visual sem adapters visuais; política textual igual à de E2.

As variantes compartilham os pesos iniciais e as quatro perdas originais. O
loop externo corrige lote e acumulação e suporta **uma GPU CUDA**; não equivale
automaticamente ao treinamento distribuído oficial. Ele exige divisão por
paciente e um índice independente de imagens para verificar paciente, estudo e
ordem temporal. Comandos, schema, métricas e análise pareada estão em
[04_plano_experimental.md](04_plano_experimental.md). A margem proposta de
3 pontos percentuais é provisória até acordo com o orientador.

## Viabilidade e próximos passos

Verificação local em 30/11/2026:

| Item | Situação |
| :--- | :--- |
| MIMIC-CXR | Acesso do pesquisador não verificado. [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) fornece imagens e rótulos; os laudos em texto estão em [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/). Ambos exigem credenciamento, treinamento e aceite dos respectivos termos no PhysioNet. |
| Dados locais | Há apenas um arquivo indicativo no diretório de treinamento; `train.csv` e os pares autorizados não estão presentes. |
| Pesos | Os diretórios locais de ALTA e MRM contêm apenas arquivos indicativos; CXR-BERT também não está presente. A página do [CXR-BERT](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized) e a página do [peso MRM](https://drive.google.com/file/d/1JwZaqvsSdk1bD3B7fsN0uOz-2Fzz1amc/view) responderam HTTP 200, sem teste de download ou carregamento. O link de pesos ALTA indicado no repositório retornou HTTP 404 sem autenticação; confirmar com os autores uma fonte acessível. |
| Hardware | No Mac de verificação há Apple M5 com 16 GB de memória unificada. PyTorch identificou MPS, mas não CUDA; o código original contém chamadas CUDA. Não foi comprovada a viabilidade de treinar o ALTA nesse hardware. |
| Dependências do ALTA | O `main_pretrain.py` exige `timm==0.6.12`, enquanto o `alta_repo/requirements.txt` declara `timm==0.4.12`. O CXR-BERT também precisa de uma versão de Transformers compatível. O ambiente externo passou em integração sintética, mas não foi validado com pesos reais. |

Para a prova de conceito, obter autorização e pesos, preparar os pares sem
compartilhar dados restritos, separar pacientes entre treino/validação/teste e
executar um pequeno piloto em GPU. Se MIMIC não estiver disponível, investigar
[Open-i/IU X-Ray](https://openi.nlm.nih.gov/) como alternativa, verificando
termos de uso, pareamentos e divisão por paciente; seus resultados não serão
diretamente equivalentes aos do MIMIC. Se a GPU for insuficiente, priorizar um
subconjunto e um lote físico menor. Em perda contrastiva, acumular gradientes
não reproduz automaticamente os negativos de um lote maior.

O script oficial do ALTA em CheXpert 5x200 usa **P@K por classe**, diferente do
Recall@K de pares exatos. As duas métricas são implementadas separadamente; IDs
de estudo permitem múltiplos positivos na recuperação. Só é possível comparar
com o artigo após verificar também dados e pré-processamento equivalentes.

## Entregas

- 07 de dezembro de 2026: proposta inicial ao orientador.
- 15 de janeiro de 2027: proposta final.
