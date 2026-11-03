# Adaptação Eficiente de Modelos de Visão e Linguagem em Radiografia de Tórax

Repositório de pesquisa experimental para avaliação comparativa de técnicas de Parameter-Efficient Fine-Tuning (PEFT) aplicadas ao alinhamento multimodal entre radiografias torácicas e laudos clínicos, com foco no modelo ALTA (IEEE TMI, 2025).

---

## Estrutura do Repositório

```
alta/
├── plano.txt                   # Planejamento metodológico original do projeto
├── README.md                   # Descrição geral do repositório
│
├── 01_fichamento_ALTA.md       # Fichamento técnico do artigo e código do ALTA
├── 02_matriz_bibliografica.md  # Revisão da literatura e tabela comparativa
├── 03_definicao_pesquisa.md    # Definição do problema, hipóteses H1-H3 e objetivos
├── 04_plano_experimental.md    # Protocolo experimental, hiperparâmetros e métricas
│
├── proposta_overleaf/          # Código-fonte LaTeX da proposta de pesquisa
│   ├── main.tex                # Documento principal
│   ├── referencias.bib         # Arquivo de referências BibTeX
│   ├── capitulos/              # Seções textuais do documento
│   │   ├── 01-introducao.tex
│   │   ├── 02-motivacao-justificativa.tex
│   │   ├── 03-objetivos.tex
│   │   ├── 04-fundamentacao-teorica.tex
│   │   ├── 05-levantamento-bibliografico.tex
│   │   ├── 06-consideracoes-bibliograficas.tex
│   │   └── 07-proposta-metodologica.tex
│   ├── tabelas/                # Tabelas formatadas
│   │   ├── comparacao-artigos.tex
│   │   ├── plano-experimentos.tex
│   │   ├── matriz-alinhamento.tex
│   │   └── cronograma.tex
│   └── figuras/                # Imagens e esquemas conceituais
│       ├── overview.jpg
│       └── README.md
│
├── proposta_overleaf.zip       # Arquivo compactado para importação direta no Overleaf
│
├── alta_repo/                  # Repositório de referência do ALTA (Liu et al., 2025)
│
├── src/                        # Implementação dos módulos e scripts de avaliação
│   ├── peft_modules.py         # Camada LoRA (LoRALinear), injeção e controle de gradientes
│   ├── profiler.py             # Perfilador de parâmetros, memória e latência
│   ├── metrics.py              # Cálculo de Recall@K (I->T e T->I) e Median Rank
│   ├── test_synthetic_alignment.py # Testes de validação para as métricas
│   └── run_peft_benchmark.py   # Script de perfilamento comparativo de PEFT
│
├── tools/
│   └── package_overleaf.py     # Script para gerar o arquivo compactado do Overleaf
│
└── benchmark_results.md        # Relatório com os dados obtidos no perfilamento
```

---

## Execução dos Scripts

### 1. Validação do cálculo de métricas de recuperação
```bash
python src/test_synthetic_alignment.py
```

### 2. Execução do perfilamento comparativo (Full FT, Adapters, LoRA)
```bash
python src/run_peft_benchmark.py
```

### 3. Atualização do arquivo compactado para o Overleaf
```bash
python tools/package_overleaf.py
```

---

## Cronograma de Entregas

- **07 de Dezembro de 2026:** Apresentação da versão inicial da proposta ao orientador.
- **15 de Janeiro de 2027:** Submissão da proposta final.
