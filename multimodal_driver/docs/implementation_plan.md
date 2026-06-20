# Plano de Implementação

**Data:** 2026-06-20  
**Versão:** 1.0  
**Status:** Aguardando aprovação

---

## Visão geral

O projeto será desenvolvido em 10 fases sequenciais. Nenhuma fase começa sem aprovação explícita da usuária ao final da fase anterior.

O ambiente de execução principal é o **Google Colab** com GPU.  
O armazenamento persistente é o **Google Drive**.  
O código-fonte vive neste repositório local e será clonado/copiado para o Colab.

---

## Dependências entre fases

```
Fase 0 (Auditoria) ← EM ANDAMENTO
    ↓
Fase 1 (Configuração e estrutura)   ← não depende dos dados
    ↓
Fase 2 (Dados e anotações)          ← REQUER dados no Google Drive
    ↓
Fase 3 (Leitura e pré-processamento)← REQUER Fase 2 concluída
    ↓
Fase 4 (Extração de características)← REQUER Fase 3 concluída + GPU
    ↓
Fase 5 (Classificadores)            ← REQUER vetores da Fase 4
    ↓
Fase 6 (Teste técnico)              ← REQUER Fases 3, 4 e 5
    ↓
Fase 7 (Treinamento completo)       ← REQUER Fase 6 aprovada
    ↓
Fase 8 (Avaliação)                  ← REQUER modelos da Fase 7
    ↓
Fase 9 (Inferência)                 ← REQUER modelos da Fase 7
    ↓
Fase 10 (Documentação acadêmica)    ← REQUER Fases 8 e 9
```

---

## Fase 0 — Auditoria (EM ANDAMENTO)

**Objetivo:** Entender o estado atual antes de criar qualquer código.

**Arquivos produzidos:**
- [x] `docs/audit_report.md`
- [x] `docs/implementation_plan.md` (este arquivo)
- [x] Estrutura de diretórios do projeto criada

**Bloqueadores identificados:**
- Dataset Drive&Act ainda não está disponível localmente nem no Google Drive
- Dependências Python não estão instaladas no ambiente local (esperado — Colab é o ambiente principal)

**Descobertas:**
- A-Column co-driver é a única câmera com RGB + NIR → câmera selecionada para o projeto
- Nível de anotação: mid-level activities (`iccv_activities_3s.zip`)
- Projeto começa do zero (sem código preexistente)

---

## Fase 1 — Configuração e preparação do Colab

**Objetivo:** Criar toda a infraestrutura de configuração, o notebook de setup do Colab e os arquivos base.

**Não requer dados.**

**Arquivos a criar:**

| Arquivo | Descrição |
|---|---|
| `configs/base.yaml` | Configuração base com hiperparâmetros iniciais |
| `configs/colab.yaml` | Configuração específica para o Google Colab |
| `configs/rgb.yaml` | Configuração do experimento RGB |
| `configs/ir.yaml` | Configuração do experimento IR |
| `configs/fusion.yaml` | Configuração do experimento de fusão |
| `notebooks/00_configuracao_colab.ipynb` | Notebook de setup: monta Drive, verifica GPU, instala deps |
| `requirements-colab.txt` | Dependências complementares para o Colab |
| `src/__init__.py` | Pacote Python |
| `src/seed.py` | Configuração de semente reprodutível |
| `src/config.py` | Carregador de configuração YAML |
| `src/utils.py` | Funções utilitárias gerais |
| `.gitignore` | Ignora dados, pesos, features, etc. |

**Critério de conclusão:**
- Notebook de configuração executa sem erro no Colab
- GPU detectada corretamente
- Google Drive montado
- Diretórios criados no Drive
- Versões das bibliotecas registradas

---

## Fase 2 — Dados, anotações, pareamento e divisão

**Objetivo:** Entender e preparar os dados reais do Drive&Act.

**Requer:** Dataset disponível no Google Drive (RGB + NIR + anotações de atividades).

**Subetapas:**

### 2a — Análise das anotações
- Ler o arquivo `iccv_activities_3s.zip` (anotações mid-level)
- Listar todos os rótulos originais
- Calcular estatísticas por rótulo (segmentos, duração, participantes)
- Verificar quais rótulos têm RGB e quais têm NIR

### 2b — Propostas de agrupamento
- Gerar 3 propostas de 6 classes finais (A: maior volume, B: maior relevância, C: melhor equilíbrio)
- Apresentar para aprovação da usuária

### 2c — Definição do CLASS_MAP (após aprovação)
- Criar `CLASS_MAP`, `ORIGINAL_TO_FINAL_CLASS` e `CLASS_GROUPS`

### 2d — Pareamento RGB-NIR
- Associar cada segmento de atividade ao arquivo RGB e ao arquivo NIR correspondentes
- Registrar `pair_status` para cada amostra

### 2e — Divisão dos dados
- Divisão por participante quando viável (evita vazamento)
- Treino 70% / Validação 15% / Teste 15%
- Validar ausência de sobreposição entre divisões

**Arquivos a criar:**

| Arquivo | Descrição |
|---|---|
| `scripts/analyze_classes.py` | Lê anotações e calcula estatísticas |
| `scripts/build_metadata.py` | Cria CSVs de metadados e divisão |
| `src/data/annotations.py` | Leitura das anotações |
| `src/data/pairing.py` | Lógica de pareamento RGB-NIR |
| `src/data/splitting.py` | Divisão estratificada/por participante |
| `notebooks/01_analise_classes.ipynb` | Notebook de análise interativa |
| `notebooks/02_preparacao_metadados.ipynb` | Notebook de criação dos metadados |
| `outputs/data_analysis/original_class_statistics.csv` | Estatísticas por rótulo original |
| `outputs/data_analysis/grouping_proposal_a.csv` | Proposta A |
| `outputs/data_analysis/grouping_proposal_b.csv` | Proposta B |
| `outputs/data_analysis/grouping_proposal_c.csv` | Proposta C |
| `outputs/data_analysis/final_class_mapping.csv` | Mapeamento final aprovado |
| `outputs/data_analysis/modality_pairing_report.csv` | Relatório de pareamento |
| `data/processed/metadata/all_samples.csv` | Todas as amostras |
| `data/processed/metadata/paired_samples.csv` | Apenas amostras pareadas |
| `data/processed/metadata/train.csv` | Divisão de treinamento |
| `data/processed/metadata/val.csv` | Divisão de validação |
| `data/processed/metadata/test.csv` | Divisão de teste |

**Critério de conclusão:**
- Exatamente 6 classes finais aprovadas
- Pareamento RGB-NIR validado
- Divisão sem sobreposição verificada
- Todas as 6 classes presentes nas três divisões

---

## Fase 3 — Leitura e pré-processamento dos vídeos

**Objetivo:** Implementar e validar o carregamento de clipes RGB e NIR.

**Subetapas:**
- Implementar `video_reader.py` para leitura de clipes com OpenCV ou decord
- Implementar `transforms.py` com transformações separadas para RGB e NIR
- Implementar `datasets.py` com Dataset PyTorch
- Testar que a saída tem formato `3 × 16 × 112 × 112` para ambas as modalidades
- Testar amostragem temporal uniforme

**Arquivos a criar:**

| Arquivo | Descrição |
|---|---|
| `src/data/video_reader.py` | Leitura de clipes de vídeo |
| `src/data/transforms.py` | Transformações RGB e NIR separadas |
| `src/data/datasets.py` | Dataset PyTorch para RGB, NIR e fusão |
| `tests/test_video_loading.py` | Testes de carregamento e forma dos tensores |

**Critério de conclusão:**
- Tensor RGB de forma `(3, 16, 112, 112)` validado
- Tensor NIR de forma `(3, 16, 112, 112)` validado (após replicação do canal)
- Nenhum NaN nem infinito nos tensores de teste
- Amostragem temporal funciona para vídeos curtos e longos

---

## Fase 4 — Extração de características

**Objetivo:** Usar a R(2+1)D-18 pré-treinada para extrair vetores de características.

**Estratégia:** Extrair RGB → salvar → liberar da memória → extrair NIR → salvar.  
Nunca manter as duas redes na GPU simultaneamente.

**Subetapas:**
1. Carregar R(2+1)D-18 com pesos Kinetics-400
2. Remover camada final (`model.fc = Identity()`)
3. Extrair vetores RGB → salvar em shards `.pt`
4. Liberar modelo da memória
5. Carregar segunda R(2+1)D-18 para NIR
6. Extrair vetores NIR → salvar em shards `.pt`
7. Liberar modelo da memória
8. Criar índice de características

**Arquivos a criar:**

| Arquivo | Descrição |
|---|---|
| `src/models/feature_extractor.py` | Classe de extração com R(2+1)D-18 |
| `src/features/feature_storage.py` | Leitura e escrita de shards |
| `src/features/extract_rgb.py` | Pipeline de extração RGB |
| `src/features/extract_ir.py` | Pipeline de extração NIR |
| `scripts/extract_features.py` | Script de linha de comando |
| `notebooks/03_extracao_rgb.ipynb` | Notebook de extração RGB no Colab |
| `notebooks/04_extracao_infravermelho.ipynb` | Notebook de extração NIR no Colab |
| `outputs/progress/rgb_extraction_manifest.csv` | Manifesto de progresso RGB |
| `outputs/progress/ir_extraction_manifest.csv` | Manifesto de progresso NIR |
| `tests/test_feature_extractor.py` | Testes do extrator |

**Critério de conclusão:**
- Vetores RGB extraídos e salvos para treino/val/teste
- Vetores NIR extraídos e salvos para treino/val/teste
- Nenhum NaN ou infinito nos vetores
- Dimensão verificada (não fixada manualmente — obtida da arquitetura)
- Manifesto registra 100% das amostras como `completed`

---

## Fase 5 — Implementação dos classificadores

**Objetivo:** Criar os três classificadores (RGB, NIR, fusão).

**Arquivos a criar:**

| Arquivo | Descrição |
|---|---|
| `src/models/classifiers.py` | MLP para RGB e NIR individualmente |
| `src/models/fusion.py` | Classificador de fusão por concatenação |
| `src/features/build_fusion_features.py` | Concatenação dos vetores RGB + NIR |
| `src/training/train_classifier.py` | Loop de treinamento com early stopping |
| `src/training/losses.py` | CrossEntropyLoss com pesos opcionais |
| `src/training/metrics.py` | Cálculo de acurácia, F1, precisão, revocação |
| `src/training/early_stopping.py` | Critério de parada antecipada |
| `tests/test_classifiers.py` | Testes dos classificadores |

**Critério de conclusão:**
- Saída dos três classificadores tem forma `(batch_size, 6)` validada
- Loss calculada corretamente
- Retropropagação funciona sem erro
- Checkpoint salva todos os campos obrigatórios

---

## Fase 6 — Teste técnico do pipeline

**Objetivo:** Executar o pipeline completo com poucas amostras antes do treinamento real.

**O que será testado:**
- 2 amostras por classe (12 amostras no total)
- 1 época de treinamento para cada experimento
- Salvamento e carregamento de checkpoint
- Geração de métricas
- Inferência nos três modos

**Critério de conclusão:**
- `pytest` passa sem erros
- Smoke test completo sem crashes
- Checkpoint salvo e carregado corretamente
- Métricas geradas (valores não importam nesta fase)

---

## Fase 7 — Treinamento completo

**Objetivo:** Treinar os três modelos com os dados completos.

**Ordem de execução:**
1. Baseline da classe majoritária (Experimento 0)
2. Classificador RGB (Experimento 1)
3. Classificador NIR (Experimento 2)
4. Classificador de fusão (Experimento 3)

**Critério de conclusão:**
- Todos os modelos treinados até early stopping ou epochs máximas
- Checkpoints salvos no Google Drive
- Logs de treinamento registrados

---

## Fase 8 — Avaliação

**Objetivo:** Gerar métricas, matrizes de confusão e comparação entre os três modelos.

**Critério de conclusão:**
- Todos os modelos avaliados no mesmo subconjunto de teste
- Matrizes de confusão geradas
- Tabela comparativa criada
- Análise de erros documentada

---

## Fase 9 — Inferência

**Objetivo:** Implementar inferência nos três modos (rgb, ir, fusion).

**Critério de conclusão:**
- `python scripts/infer.py --mode rgb` funciona
- `python scripts/infer.py --mode ir` funciona
- `python scripts/infer.py --mode fusion` funciona
- Saída JSON contém todos os campos obrigatórios

---

## Fase 10 — Documentação acadêmica

**Objetivo:** Atualizar todos os documentos para uso no artigo e apresentação.

**Arquivos a atualizar:**
- `docs/project_decisions.md`
- `docs/experiment_protocol.md`
- `docs/research_log.md`
- `docs/results_for_article.md`
- `docs/limitations.md`
- `README.md`

---

## Riscos identificados

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| Dataset muito grande para o espaço do Colab | Alta | Alto | Copiar apenas o subconjunto necessário por etapa |
| Desconexão do Colab durante extração | Alta | Médio | Manifestos de progresso + retomada automática |
| Desbalanceamento severo entre classes | Média | Médio | Pesos por classe + monitorar F1-macro |
| Sincronização temporal RGB-NIR imperfeita | Média | Alto | Validar alinhamento antes de iniciar fusão |
| NIR com resolução/FPS diferentes do RGB | Média | Médio | Documentar e normalizar durante pré-processamento |
| Memória insuficiente no Colab para dois modelos | Alta | Alto | Nunca carregar os dois extratores simultaneamente |

---

## Comandos de teste por fase

```bash
# Fase 3 — Verificação de tensores
pytest tests/test_video_loading.py -v

# Fase 4 — Verificação de características
pytest tests/test_feature_extractor.py -v

# Fase 5 — Verificação de classificadores
pytest tests/test_classifiers.py -v

# Fase 6 — Smoke test completo
pytest -v
python scripts/train.py --mode rgb --smoke-test

# Fase 7 — Treinamento completo
python scripts/train.py --mode rgb
python scripts/train.py --mode ir
python scripts/train.py --mode fusion

# Fase 9 — Inferência
python scripts/infer.py --mode rgb --rgb-video samples/rgb/exemplo.mp4
python scripts/infer.py --mode ir --ir-video samples/infrared/exemplo.mp4
python scripts/infer.py --mode fusion --rgb-video samples/rgb/exemplo.mp4 --ir-video samples/infrared/exemplo.mp4
```

---

*Plano criado em: 2026-06-20*  
*Status: Aguardando aprovação para avançar para a Fase 1*
