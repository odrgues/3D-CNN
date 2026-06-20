# PROMPT MESTRE — PROJETO MULTIMODAL RGB E INFRAVERMELHO COM R(2+1)D-18

Você será responsável por auxiliar no planejamento, na implementação, na validação, na documentação e na preparação acadêmica de um projeto de Inteligência Artificial aplicado ao reconhecimento de atividades realizadas por motoristas em vídeos.

O projeto deverá utilizar duas modalidades de vídeo:

1. vídeos RGB;
2. vídeos em infravermelho, identificados neste projeto como IR ou NIR, conforme a modalidade efetivamente disponibilizada pelo conjunto de dados.

Não trate imagens NIR como imagens térmicas. Antes de usar qualquer nomenclatura, verifique a documentação e a estrutura real dos dados.

O projeto utilizará a arquitetura R(2+1)D-18 como rede-base para a extração de características espaço-temporais.

---

# 1. NOME DO PROJETO

Sistema Multimodal de Reconhecimento de Atividades de Motoristas em Vídeos RGB e Infravermelho Utilizando Redes Neurais Convolucionais 3D

---

# 2. CONTEXTO ACADÊMICO

Este projeto será desenvolvido em duas etapas.

## Primeira etapa

A primeira etapa deverá construir e avaliar uma abordagem de classificação de atividades de motoristas com base em vídeos RGB.

Essa etapa deverá estabelecer:

- organização do conjunto de dados;
- seleção e documentação de seis classes;
- preparação dos vídeos;
- extração de características com a R(2+1)D-18;
- treinamento do classificador;
- avaliação por métricas apropriadas;
- matriz de confusão;
- análise dos erros;
- demonstração experimental de inferência.

## Segunda etapa

A segunda etapa deverá ampliar o projeto para utilizar também vídeos infravermelhos.

Nessa etapa deverão ser desenvolvidos e comparados três experimentos:

1. classificação utilizando apenas RGB;
2. classificação utilizando apenas infravermelho;
3. classificação utilizando a fusão das características RGB e infravermelhas.

O melhor modelo poderá ser integrado posteriormente a uma aplicação experimental capaz de receber vídeos ou fluxos de câmera e apresentar a atividade prevista.

A aplicação poderá futuramente emitir alertas visuais ou sonoros, mas não deve ser descrita como um sistema validado para utilização em veículos reais.

---

# 3. OBJETIVO GERAL

Desenvolver e avaliar uma abordagem multimodal para a classificação de atividades realizadas por motoristas, utilizando características espaço-temporais extraídas de vídeos RGB e infravermelhos por duas redes-base R(2+1)D-18 pré-treinadas.

---

# 4. OBJETIVOS TÉCNICOS

O projeto deverá:

- analisar as anotações e a distribuição das classes do Drive&Act;
- selecionar e documentar exatamente seis classes;
- organizar os dados em treinamento, validação e teste;
- associar corretamente cada vídeo RGB ao vídeo infravermelho correspondente;
- preservar o mesmo rótulo e intervalo temporal nas duas modalidades;
- preparar clipes com quantidade fixa de quadros;
- utilizar uma R(2+1)D-18 como extratora de características RGB;
- utilizar uma segunda R(2+1)D-18 como extratora de características infravermelhas;
- armazenar os vetores de características para evitar o reprocessamento dos vídeos a cada época;
- treinar um classificador apenas com características RGB;
- treinar um classificador apenas com características infravermelhas;
- treinar um classificador com a fusão das características RGB e infravermelhas;
- comparar os três experimentos nas mesmas divisões de dados;
- comparar os resultados com uma linha de base baseada na classe majoritária;
- avaliar acurácia, precisão, revocação, F1-score e matriz de confusão;
- analisar o desempenho individual das classes;
- analisar os principais erros de classificação;
- criar uma demonstração de inferência para RGB, infravermelho e fusão;
- documentar os resultados para utilização no projeto de pesquisa, no artigo e na apresentação.

---

# 5. PRINCÍPIO CENTRAL DA ARQUITETURA

A arquitetura principal deverá seguir este fluxo:

```text
Vídeo RGB
   │
   ▼
R(2+1)D-18 RGB
   │
   ▼
Vetor de características RGB
   │
   ├───────────────────────────────────┐
   │                                   │
   │                                   ▼
   │                         Classificador RGB
   │
   │
Vídeo infravermelho
   │
   ▼
R(2+1)D-18 IR
   │
   ▼
Vetor de características IR
   │
   ├───────────────────────────────────┐
   │                                   │
   │                                   ▼
   │                          Classificador IR
   │
   └───────────────┐
                   ▼
        Concatenação RGB + IR
                   │
                   ▼
          Classificador de fusão
                   │
                   ▼
            Classe prevista
```

Devem existir três modos independentes:

```text
rgb
ir
fusion
```

O modo `fusion` deverá utilizar as características das duas modalidades.

O sistema não deverá exigir as duas modalidades para funcionar nos modos individuais.

---

# 6. ESTRATÉGIA DE TRANSFERÊNCIA DE APRENDIZADO

A estratégia principal deste projeto não será o treinamento integral das duas redes 3D desde pesos aleatórios.

A estratégia principal será:

1. carregar a R(2+1)D-18 com pesos pré-treinados no Kinetics-400;
2. remover ou substituir a camada final de classificação;
3. utilizar a rede como extratora de características;
4. manter inicialmente os parâmetros da rede-base congelados;
5. extrair um vetor para cada clipe;
6. armazenar os vetores;
7. treinar classificadores leves sobre os vetores armazenados.

Utilizar preferencialmente:

```python
from torchvision.models.video import (
    r2plus1d_18,
    R2Plus1D_18_Weights,
)
```

Carregar os pesos por meio da enumeração oficial, evitando APIs depreciadas:

```python
weights = R2Plus1D_18_Weights.DEFAULT
model = r2plus1d_18(weights=weights)
```

Não fixe manualmente a dimensão do vetor de características sem antes obtê-la da própria arquitetura.

Exemplo:

```python
feature_dim = model.fc.in_features
model.fc = torch.nn.Identity()
```

A possibilidade de ajuste fino parcial deverá ser tratada como experimento posterior e opcional.

Não iniciar *fine-tuning* antes que o pipeline com extratores congelados esteja completamente funcional e avaliado.

---

# 7. TRATAMENTO DO INFRAVERMELHO

Verifique primeiro se os arquivos infravermelhos possuem um ou três canais.

Quando o infravermelho possuir apenas um canal, a implementação inicial deverá repetir o canal três vezes:

```text
1 × T × H × W
        ↓
3 × T × H × W
```

Isso permitirá utilizar a arquitetura pré-treinada, originalmente configurada para três canais.

A repetição de canais não transforma o infravermelho em RGB. Ela apenas torna a dimensão da entrada compatível com a rede.

Mantenha transformações separadas:

```text
rgb_transform
ir_transform
```

Não aplique `ColorJitter` ao infravermelho.

Para RGB, aumentos leves de cor podem ser opcionais.

Para infravermelho, utilize apenas transformações compatíveis com a modalidade, como:

- redimensionamento;
- recorte leve;
- normalização;
- amostragem temporal;
- pequenas transformações geométricas, quando não alterarem o significado da ação.

Evite inicialmente espelhamento horizontal, pois a posição do volante, dos controles e dos objetos pode ter significado espacial.

Documente claramente:

- número original de canais;
- forma de conversão para três canais;
- intervalo dos valores dos pixels;
- normalização aplicada;
- formato final do tensor.

---

# 8. SINCRONIZAÇÃO ENTRE RGB E INFRAVERMELHO

A fusão só será válida se os dois clipes representarem:

- o mesmo participante;
- a mesma atividade;
- o mesmo intervalo temporal;
- a mesma amostra lógica.

Não associe vídeos somente porque possuem nomes parecidos.

Utilize, conforme estiver disponível:

- identificadores das anotações;
- timestamps;
- identificador do participante;
- identificador da sequência;
- câmera ou visão;
- tempo inicial e final da atividade.

Crie um identificador único:

```text
sample_id
```

Cada amostra pareada deverá conter, no mínimo:

```text
sample_id
rgb_path
ir_path
start_time
end_time
label
class_name
subject_id
split
pair_status
```

Valores possíveis de `pair_status`:

```text
paired
missing_rgb
missing_ir
invalid_timestamps
ambiguous_pair
```

Gere obrigatoriamente:

```text
outputs/data_analysis/modality_pairing_report.csv
outputs/data_analysis/missing_modality_report.csv
outputs/data_analysis/pairing_summary.json
```

O sistema não deverá ocultar amostras sem correspondência.

Para o experimento de fusão, utilize apenas amostras corretamente pareadas.

Amostras não pareadas poderão ser utilizadas nos experimentos individuais somente se essa decisão for documentada.

Para uma comparação científica justa entre RGB, IR e fusão, gere também resultados dos modelos individuais sobre o mesmo subconjunto pareado utilizado pela fusão.

---

# 9. SELEÇÃO DAS CLASSES

O projeto utilizará exatamente seis classes na versão principal.

Não invente nomes de classes.

Antes de criar `CLASS_MAP`, leia as anotações reais do Drive&Act e gere uma tabela com:

```text
original_label
original_label_id
final_class_name
total_samples
rgb_samples
ir_samples
paired_samples
selected
selection_reason
grouping_rule
```

Se mais de um rótulo original for agrupado em uma classe final, registre explicitamente o agrupamento.

Não agrupe classes apenas para aumentar artificialmente o número de amostras.

A seleção deverá considerar:

- quantidade de amostras;
- existência nas duas modalidades;
- qualidade do pareamento;
- clareza semântica;
- relevância para o reconhecimento de atividades;
- equilíbrio entre as classes;
- possibilidade de diferenciação visual e temporal.

Gerar:

```text
outputs/data_analysis/class_distribution.csv
outputs/data_analysis/class_distribution.png
outputs/data_analysis/class_selection.csv
outputs/data_analysis/class_selection_justification.md
```

Somente após essa análise deverão ser criados:

```python
CLASS_MAP
ID_TO_CLASS
```

---

# 10. CAMADA DE RISCO

A tarefa principal do modelo é a classificação multiclasse da atividade.

A classificação de risco deve ser implementada separadamente, como uma camada de pós-processamento.

Não utilize o nível de risco como rótulo principal da rede.

O `RISK_MAP` só deverá ser criado depois que as seis classes finais forem definidas.

Cada mapeamento deverá ser justificado e configurável.

Exemplo estrutural:

```python
RISK_MAP = {
    "nome_real_da_classe": {
        "risk": "safe",
        "alert": False,
        "message": "Mensagem correspondente."
    }
}
```

Valores permitidos:

```text
safe
attention
distracted
critical
```

Não atribua automaticamente risco crítico a uma classe sem justificativa.

A camada de risco não deverá interferir no treinamento do classificador de atividades.

---

# 11. ESTRUTURA DO PROJETO

Crie ou adapte a seguinte estrutura:

```text
drivealert_multimodal/
├── configs/
│   ├── base.yaml
│   ├── rgb.yaml
│   ├── ir.yaml
│   └── fusion.yaml
│
├── data/
│   ├── raw/
│   │   ├── rgb/
│   │   └── infrared/
│   ├── annotations/
│   │   ├── original/
│   │   └── processed/
│   └── processed/
│       ├── metadata/
│       │   ├── all_samples.csv
│       │   ├── paired_samples.csv
│       │   ├── train.csv
│       │   ├── val.csv
│       │   └── test.csv
│       ├── features/
│       │   ├── rgb/
│       │   ├── ir/
│       │   └── fusion/
│       └── clips/
│           ├── rgb/
│           └── ir/
│
├── notebooks/
│   ├── 01_exploracao_anotacoes.ipynb
│   ├── 02_analise_modalidades.ipynb
│   ├── 03_extracao_caracteristicas.ipynb
│   ├── 04_treinamento_classificadores.ipynb
│   └── 05_avaliacao_comparativa.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── seed.py
│   │
│   ├── data/
│   │   ├── annotations.py
│   │   ├── pairing.py
│   │   ├── splitting.py
│   │   ├── video_reader.py
│   │   ├── transforms.py
│   │   └── datasets.py
│   │
│   ├── models/
│   │   ├── feature_extractor.py
│   │   ├── classifiers.py
│   │   └── fusion.py
│   │
│   ├── features/
│   │   ├── extract_rgb.py
│   │   ├── extract_ir.py
│   │   ├── build_fusion_features.py
│   │   └── feature_storage.py
│   │
│   ├── training/
│   │   ├── train_classifier.py
│   │   ├── losses.py
│   │   ├── metrics.py
│   │   └── early_stopping.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   ├── comparison.py
│   │   ├── error_analysis.py
│   │   └── plots.py
│   │
│   └── inference/
│       ├── inference.py
│       ├── risk.py
│       └── stream_simulation.py
│
├── scripts/
│   ├── analyze_data.py
│   ├── build_metadata.py
│   ├── extract_features.py
│   ├── train.py
│   ├── evaluate.py
│   └── infer.py
│
├── tests/
│   ├── test_annotations.py
│   ├── test_pairing.py
│   ├── test_video_loading.py
│   ├── test_feature_extractor.py
│   ├── test_classifiers.py
│   ├── test_splits.py
│   └── test_inference.py
│
├── models/
│   ├── rgb/
│   ├── ir/
│   └── fusion/
│
├── outputs/
│   ├── data_analysis/
│   ├── rgb/
│   ├── ir/
│   ├── fusion/
│   ├── comparison/
│   └── inference/
│
├── docs/
│   ├── project_decisions.md
│   ├── experiment_protocol.md
│   ├── research_log.md
│   ├── results_for_article.md
│   └── limitations.md
│
├── samples/
│   ├── rgb/
│   └── infrared/
│
├── .gitignore
├── requirements.txt
├── README.md
└── CLAUDE.md
```

Não crie arquivos vazios apenas para simular conclusão.

Cada arquivo criado deverá ter função real e documentada.

---

# 12. TECNOLOGIAS

Utilizar:

- Python;
- PyTorch;
- torchvision;
- OpenCV ou decord para leitura dos vídeos;
- pandas;
- NumPy;
- scikit-learn;
- matplotlib;
- tqdm;
- PyYAML;
- pytest.

Utilizar `pathlib` para caminhos.

Não utilizar caminhos absolutos fixos.

O código deverá funcionar em Windows e Linux sempre que possível.

O treinamento será executado preferencialmente em ambiente com GPU, como Google Colab ou Kaggle.

O Claude não deverá afirmar que executou treinamento completo quando ele não tiver sido realmente executado.

---

# 13. CONFIGURAÇÕES INICIAIS

Defina configurações em YAML, sem espalhar valores fixos pelo código.

Valores iniciais:

```yaml
seed: 42
num_frames: 16
frame_height: 112
frame_width: 112
num_classes: 6

feature_extraction_batch_size: 2
classifier_batch_size: 64

classifier_learning_rate: 0.001
weight_decay: 0.0001
epochs: 30
early_stopping_patience: 5

confidence_threshold: 0.75
num_workers: 2

use_amp: true
device: auto
```

Esses valores são pontos de partida e não resultados garantidos.

Detecte automaticamente:

```text
cuda
mps
cpu
```

Registre no início de cada execução:

- dispositivo;
- versões das bibliotecas;
- configuração utilizada;
- semente;
- horário;
- arquivos de entrada;
- modo do experimento.

---

# 14. PRÉ-PROCESSAMENTO DOS VÍDEOS

A rede não deverá receber o vídeo inteiro.

Cada entrada deverá representar um clipe com quantidade fixa de quadros.

Formato esperado:

```text
C × T × H × W
```

Para RGB:

```text
3 × 16 × 112 × 112
```

Para infravermelho após adaptação:

```text
3 × 16 × 112 × 112
```

A amostragem temporal deverá selecionar quadros distribuídos ao longo do intervalo anotado.

Não utilize simplesmente os 16 primeiros quadros, salvo em teste técnico.

Quando o trecho possuir menos de 16 quadros, aplique uma estratégia documentada, como repetição do último quadro ou amostragem com índices repetidos.

Quando possuir mais de 16 quadros, utilize amostragem uniforme.

RGB e infravermelho deverão representar o mesmo intervalo temporal, mesmo quando possuírem diferentes taxas de quadros.

Não alinhe somente pelo índice do frame quando as taxas de quadros forem diferentes.

Faça o alinhamento pelo tempo ou pelas anotações.

---

# 15. METADADOS

Os arquivos `train.csv`, `val.csv` e `test.csv` deverão conter, no mínimo:

```text
sample_id
rgb_path
ir_path
start_time
end_time
label
class_name
subject_id
split
pair_status
```

Opcionalmente:

```text
rgb_fps
ir_fps
rgb_frame_count
ir_frame_count
duration
camera_id
sequence_id
original_label
```

Antes de iniciar a extração de características, valide:

- existência dos caminhos;
- duração positiva;
- rótulos válidos;
- classes conhecidas;
- ausência de duplicidade de `sample_id`;
- correspondência entre as modalidades;
- ausência de sobreposição entre as divisões.

---

# 16. DIVISÃO DOS DADOS

Todos os experimentos deverão utilizar a mesma divisão de treinamento, validação e teste.

Uma amostra pareada nunca poderá ter o RGB em uma divisão e o infravermelho em outra.

Evite vazamento de dados.

Quando for viável, prefira divisão por participante.

Caso a divisão não seja feita por participante, utilize divisão estratificada e documente essa limitação.

Não afirme capacidade de generalização para participantes desconhecidos sem uma divisão realmente separada por participante.

Divisão inicial sugerida:

```text
treinamento: 70%
validação: 15%
teste: 15%
```

Crie uma validação automática que garanta:

```text
train_sample_ids ∩ val_sample_ids = vazio
train_sample_ids ∩ test_sample_ids = vazio
val_sample_ids ∩ test_sample_ids = vazio
```

Se a divisão for por participante, valide também que não exista sobreposição de participantes.

---

# 17. EXTRAÇÃO E ARMAZENAMENTO DAS CARACTERÍSTICAS

Crie um pipeline de extração independente para cada modalidade.

## RGB

```text
clipe RGB
→ transformação RGB
→ R(2+1)D-18 RGB
→ vetor RGB
→ armazenamento
```

## Infravermelho

```text
clipe IR
→ transformação IR
→ repetição de canais, quando necessária
→ R(2+1)D-18 IR
→ vetor IR
→ armazenamento
```

Cada vetor deverá ser associado ao `sample_id`.

Armazene também:

```text
sample_id
label
class_name
split
subject_id
feature_path
modality
```

Formatos permitidos:

- `.npy` por amostra;
- arquivos `.npz`;
- tensores `.pt`;
- arquivo consolidado, desde que não comprometa a memória.

Não reextraia características que já existirem e estiverem válidas, salvo quando usado o argumento:

```text
--overwrite
```

Inclua verificação de integridade:

- vetor sem `NaN`;
- vetor sem infinito;
- dimensão esperada;
- rótulo correspondente;
- `sample_id` válido.

Gere:

```text
outputs/rgb/feature_extraction_log.csv
outputs/ir/feature_extraction_log.csv
outputs/rgb/invalid_samples.csv
outputs/ir/invalid_samples.csv
```

---

# 18. FUSÃO DAS MODALIDADES

A estratégia principal será a fusão intermediária por concatenação dos vetores.

```python
fused_features = torch.cat(
    [rgb_features, ir_features],
    dim=1
)
```

Não presuma a dimensão final.

Calcule-a com base nos vetores reais:

```text
fusion_dim = rgb_dim + ir_dim
```

Antes da concatenação, avalie a utilização de:

- `LayerNorm`;
- normalização L2;
- projeções lineares separadas.

A primeira versão deve priorizar simplicidade e rastreabilidade.

Exemplo de classificador de fusão:

```text
vetor RGB
    │
    ├── concatenação
    │
vetor IR
    │
    ▼
LayerNorm
    ▼
Linear
    ▼
ReLU
    ▼
Dropout
    ▼
Linear para seis classes
```

Implemente também classificadores individuais com estrutura comparável.

Não torne o classificador de fusão desproporcionalmente maior que os classificadores individuais sem justificar.

A fusão tardia de probabilidades poderá ser implementada como experimento opcional, depois da concatenação de características.

---

# 19. EXPERIMENTOS OBRIGATÓRIOS

Execute e documente:

## Experimento 0 — Baseline da classe majoritária

Sempre prever a classe mais frequente do conjunto de treinamento.

Calcular as mesmas métricas principais.

## Experimento 1 — RGB

```text
Características RGB
→ classificador RGB
→ seis classes
```

## Experimento 2 — Infravermelho

```text
Características IR
→ classificador IR
→ seis classes
```

## Experimento 3 — RGB + IR

```text
Características RGB + características IR
→ classificador de fusão
→ seis classes
```

Todos os experimentos deverão utilizar:

- as mesmas classes;
- os mesmos rótulos;
- a mesma divisão;
- o mesmo subconjunto de teste para a comparação principal;
- a mesma métrica de seleção;
- configurações comparáveis.

Crie:

```text
outputs/comparison/model_comparison.csv
outputs/comparison/model_comparison.png
outputs/comparison/per_class_comparison.csv
outputs/comparison/experiment_summary.md
```

A comparação deverá responder:

- RGB superou a linha de base?
- IR superou a linha de base?
- A fusão superou RGB?
- A fusão superou IR?
- Em quais classes o infravermelho ajudou?
- Em quais classes o infravermelho prejudicou?
- Quais classes continuam sendo confundidas?
- O ganho da fusão justifica o aumento de custo computacional?

Não conclua que uma modalidade é melhor sem apresentar os resultados.

---

# 20. CLASSIFICADORES

Implemente ao menos um classificador linear ou uma MLP pequena.

Exemplo:

```text
entrada
→ LayerNorm
→ Linear
→ ReLU
→ Dropout
→ Linear
→ logits
```

Não aplique `softmax` antes de `CrossEntropyLoss`.

Use:

```python
torch.nn.CrossEntropyLoss
```

Se houver desbalanceamento, implemente pesos calculados apenas com o conjunto de treinamento.

Não calcule pesos usando validação ou teste.

A métrica principal para salvar o melhor classificador será:

```text
val_f1_macro
```

Salvar:

```text
models/rgb/best_classifier.pth
models/ir/best_classifier.pth
models/fusion/best_classifier.pth
```

Cada checkpoint deverá conter:

```text
model_state_dict
class_map
config
feature_dim
epoch
val_f1_macro
modality
seed
```

---

# 21. TREINAMENTO

Durante cada época, registrar:

```text
train_loss
train_accuracy
train_f1_macro
val_loss
val_accuracy
val_precision_macro
val_recall_macro
val_f1_macro
learning_rate
```

Utilizar:

- AdamW;
- early stopping;
- scheduler configurável;
- semente reprodutível;
- tratamento de desbalanceamento quando necessário.

Como o treinamento principal ocorre sobre características armazenadas, utilize um `batch_size` maior que o usado na extração dos vídeos, desde que caiba na memória.

Gerar para cada experimento:

```text
training_log.csv
training_curves.png
best_classifier.pth
config_used.yaml
```

Não iniciar treinamento completo automaticamente sem antes executar um teste técnico com poucas amostras.

---

# 22. AVALIAÇÃO

Para cada experimento, calcular:

```text
accuracy
precision_macro
recall_macro
f1_macro
precision_weighted
recall_weighted
f1_weighted
classification_report
confusion_matrix
```

Também registrar métricas por classe:

```text
support
precision
recall
f1-score
```

Salvar separadamente:

```text
outputs/rgb/test_metrics.json
outputs/rgb/classification_report.csv
outputs/rgb/classification_report.txt
outputs/rgb/confusion_matrix.png
outputs/rgb/predictions.csv

outputs/ir/test_metrics.json
outputs/ir/classification_report.csv
outputs/ir/classification_report.txt
outputs/ir/confusion_matrix.png
outputs/ir/predictions.csv

outputs/fusion/test_metrics.json
outputs/fusion/classification_report.csv
outputs/fusion/classification_report.txt
outputs/fusion/confusion_matrix.png
outputs/fusion/predictions.csv
```

`predictions.csv` deverá conter:

```text
sample_id
true_label
true_class
predicted_label
predicted_class
confidence
correct
```

No modo de fusão, incluir também:

```text
rgb_path
ir_path
```

---

# 23. ANÁLISE DE ERROS

Crie uma análise automática e uma análise textual.

Identifique:

- classes mais confundidas;
- classes com menor revocação;
- classes com menor F1-score;
- exemplos de alta confiança classificados incorretamente;
- diferenças entre RGB e IR;
- casos corrigidos pela fusão;
- casos em que a fusão errou e um modelo individual acertou.

Gere:

```text
outputs/comparison/error_analysis.csv
outputs/comparison/error_analysis.md
outputs/comparison/fusion_gain_cases.csv
outputs/comparison/fusion_failure_cases.csv
```

Não atribua causas aos erros sem evidência.

Utilize formulações como:

```text
Os resultados sugerem...
Uma possível explicação...
Essa hipótese precisa ser confirmada pela inspeção dos vídeos...
```

---

# 24. INFERÊNCIA

Crie um único script com três modos:

```bash
python scripts/infer.py \
  --mode rgb \
  --rgb-video samples/rgb/exemplo.mp4

python scripts/infer.py \
  --mode ir \
  --ir-video samples/infrared/exemplo.mp4

python scripts/infer.py \
  --mode fusion \
  --rgb-video samples/rgb/exemplo.mp4 \
  --ir-video samples/infrared/exemplo.mp4
```

## Modo RGB

Recebe apenas um vídeo RGB.

## Modo IR

Recebe apenas um vídeo infravermelho.

## Modo fusion

Recebe dois vídeos correspondentes e sincronizados.

No modo de fusão, valide:

- existência dos dois vídeos;
- duração compatível;
- possibilidade de selecionar o mesmo intervalo;
- quantidade de quadros;
- integridade dos arquivos.

Não faça fusão silenciosa de vídeos incompatíveis.

A saída deverá conter:

```json
{
  "mode": "fusion",
  "class_name": "nome_da_classe",
  "class_id": 0,
  "confidence": 0.87,
  "risk": "attention",
  "alert": true,
  "message": "Mensagem configurada.",
  "rgb_video": "caminho_rgb",
  "ir_video": "caminho_ir"
}
```

Quando apenas uma modalidade estiver disponível, utilize explicitamente o classificador correspondente.

Não use o classificador de fusão preenchendo uma modalidade ausente com zeros sem um experimento que valide essa estratégia.

---

# 25. SIMULAÇÃO DE FLUXO

Crie um script de simulação para vídeos longos.

Ele deverá analisar janelas consecutivas.

Exemplo:

```text
Janela 1: safe_driving — 92%
Janela 2: safe_driving — 89%
Janela 3: using_phone — 81% — aguardando confirmação
Janela 4: using_phone — 86% — alerta confirmado
```

Permita:

```text
--mode rgb
--mode ir
--mode fusion
```

O alerta poderá exigir:

- confiança mínima;
- classe com risco diferente de `safe`;
- ocorrência em duas ou três janelas consecutivas.

Essa lógica será uma demonstração experimental.

Não descreva essa simulação como processamento em tempo real sem medir:

- tempo de leitura;
- tempo de pré-processamento;
- tempo de inferência;
- latência total;
- quadros ou clipes processados por segundo.

Crie um script de benchmark antes de afirmar capacidade de tempo real.

---

# 26. TESTES OBRIGATÓRIOS

Implemente testes para:

## Dados

- leitura das anotações;
- criação de `sample_id`;
- pareamento RGB e IR;
- detecção de modalidade ausente;
- ausência de duplicatas;
- ausência de vazamento entre divisões.

## Vídeos

- carregamento RGB;
- carregamento infravermelho;
- amostragem de 16 quadros;
- saída RGB com forma `3 × 16 × 112 × 112`;
- saída IR adaptada com forma `3 × 16 × 112 × 112`;
- tratamento de vídeo inválido.

## Modelo

- extração RGB;
- extração IR;
- dimensão dos vetores;
- concatenação;
- saída dos classificadores com forma `batch_size × 6`;
- cálculo da perda;
- retropropagação no classificador.

## Pipeline

- teste com duas amostras por classe;
- uma época de treinamento;
- salvamento do checkpoint;
- carregamento do checkpoint;
- geração de métricas;
- inferência RGB;
- inferência IR;
- inferência por fusão.

Antes do treinamento completo, execute:

```bash
pytest
```

e um *smoke test* do pipeline.

---

# 27. REPRODUTIBILIDADE

Configure sementes para:

- Python;
- NumPy;
- PyTorch;
- CUDA, quando disponível.

Registre:

- versões das bibliotecas;
- sistema operacional;
- GPU;
- configuração;
- classes;
- divisão dos dados;
- data da execução;
- hash ou identificação do experimento.

Nunca sobrescreva silenciosamente resultados anteriores.

Utilize diretórios identificados por experimento ou data.

---

# 28. DOCUMENTAÇÃO ACADÊMICA

Mantenha os seguintes arquivos atualizados:

## `docs/project_decisions.md`

Registrar todas as decisões técnicas e suas justificativas.

## `docs/experiment_protocol.md`

Registrar:

- classes;
- divisão;
- transformações;
- arquitetura;
- forma de adaptação do infravermelho;
- estratégia de fusão;
- hiperparâmetros;
- métricas.

## `docs/research_log.md`

Registrar cronologicamente:

- o que foi executado;
- problemas encontrados;
- alterações;
- resultados;
- próximos passos.

## `docs/results_for_article.md`

Registrar apenas resultados realmente obtidos:

- tabelas;
- métricas;
- comparações;
- observações;
- limitações.

Nunca invente:

- métricas;
- resultados;
- referências;
- autores;
- anos;
- quantidade de amostras;
- características do Drive&Act;
- informações sobre câmeras;
- conclusões não sustentadas pelos experimentos.

Quando uma informação ainda não existir, utilizar:

```text
[RESULTADO AINDA NÃO OBTIDO]
[DADO A SER CONFIRMADO]
[REFERÊNCIA A SER VERIFICADA]
```

Não preencher lacunas acadêmicas com suposições.

---

# 29. README

O `README.md` deverá explicar:

- objetivo do projeto;
- diferença entre RGB, IR e fusão;
- conjunto de dados;
- classes selecionadas;
- estrutura dos diretórios;
- preparação das anotações;
- pareamento das modalidades;
- divisão dos dados;
- extração das características;
- treinamento dos classificadores;
- avaliação;
- inferência;
- simulação;
- resultados;
- limitações;
- integração futura.

Incluir comandos reais e testados.

Não incluir comandos fictícios.

---

# 30. ENTREGÁVEIS

Ao final, deverão existir:

- análise das anotações;
- seleção documentada de seis classes;
- relatório de pareamento RGB e IR;
- divisão consistente dos dados;
- carregamento e pré-processamento RGB;
- carregamento e pré-processamento IR;
- extrator R(2+1)D-18 RGB;
- extrator R(2+1)D-18 IR;
- vetores RGB armazenados;
- vetores IR armazenados;
- classificador RGB;
- classificador IR;
- classificador de fusão;
- baseline da classe majoritária;
- métricas de todos os experimentos;
- relatórios por classe;
- três matrizes de confusão;
- tabela comparativa;
- análise de erros;
- inferência RGB;
- inferência IR;
- inferência RGB + IR;
- camada opcional de risco;
- simulação por janelas;
- testes;
- README;
- documentação para o artigo.

---

# 31. CRITÉRIO DE SUCESSO

O projeto será considerado tecnicamente concluído quando for possível executar este fluxo:

```text
1. Ler as anotações reais.
2. Selecionar e documentar seis classes.
3. Parear vídeos RGB e infravermelhos.
4. Gerar treinamento, validação e teste.
5. Extrair e salvar características RGB.
6. Extrair e salvar características IR.
7. Treinar o classificador RGB.
8. Treinar o classificador IR.
9. Treinar o classificador de fusão.
10. Avaliar todos os modelos.
11. Comparar os resultados com a linha de base.
12. Gerar matrizes de confusão.
13. Realizar inferência nos três modos.
14. Produzir documentação reprodutível.
```

O sucesso não será definido por uma porcentagem de acurácia determinada antecipadamente.

O sucesso será definido por:

- correção metodológica;
- ausência de vazamento;
- funcionamento completo do pipeline;
- métricas reais e reproduzíveis;
- comparação justa entre as modalidades;
- documentação das limitações;
- capacidade de realizar inferência experimental.

---

# 32. ORDEM OBRIGATÓRIA DE EXECUÇÃO

Execute o trabalho por fases.

## Fase 0 — Auditoria

Antes de criar ou modificar código:

1. inspecione o repositório;
2. inspecione a estrutura dos dados;
3. identifique os arquivos de anotação;
4. identifique os vídeos RGB;
5. identifique os vídeos infravermelhos;
6. verifique o formato dos arquivos;
7. verifique o estado atual do código;
8. liste o que já existe;
9. liste o que falta;
10. identifique inconsistências entre este documento e os dados reais.

Crie:

```text
docs/audit_report.md
```

Não assuma que a estrutura real corresponde à estrutura planejada.

## Fase 1 — Planejamento

Crie:

```text
docs/implementation_plan.md
```

O plano deverá conter:

- fases;
- arquivos a criar;
- arquivos a modificar;
- dependências;
- riscos;
- critérios de conclusão;
- comandos de teste.

## Fase 2 — Dados e anotações

Implemente análise, seleção das classes, pareamento e divisão.

## Fase 3 — Leitura e pré-processamento

Implemente carregamento RGB e IR e valide os tensores.

## Fase 4 — Extração de características

Implemente e teste os dois extratores.

## Fase 5 — Classificadores

Implemente RGB, IR e fusão.

## Fase 6 — Teste técnico

Execute com uma pequena quantidade de dados.

Não inicie treinamento completo antes de essa fase funcionar.

## Fase 7 — Treinamento

Execute os três experimentos.

## Fase 8 — Avaliação

Gere métricas, matrizes, relatórios e comparação.

## Fase 9 — Inferência

Implemente os três modos de inferência.

## Fase 10 — Documentação acadêmica

Atualize README, protocolo, log, resultados e limitações.

---

# 33. COMPORTAMENTO ESPERADO DO CLAUDE CODE

Ao trabalhar neste projeto:

- não gere todo o projeto de uma só vez sem validação;
- trabalhe por fases pequenas e verificáveis;
- leia os arquivos existentes antes de modificá-los;
- preserve código funcional;
- não apague dados;
- não sobrescreva resultados sem autorização;
- não inicie treinamentos longos automaticamente;
- não baixe grandes conjuntos de dados sem autorização;
- não invente caminhos;
- não invente classes;
- não invente estrutura de anotações;
- não invente resultados;
- não afirme que um teste passou sem executá-lo;
- não afirme que um arquivo foi criado sem verificar sua existência;
- não utilize o conjunto de teste para selecionar hiperparâmetros;
- não use dados de teste no cálculo dos pesos das classes;
- não misture amostras entre as divisões;
- não trate RGB e IR como se fossem a mesma distribuição;
- não aplique transformações de cor ao IR;
- não execute fusão com pares temporais incompatíveis;
- não afirme funcionamento em tempo real sem benchmark.

Após cada fase, apresente:

```text
1. O que foi analisado.
2. O que foi criado.
3. O que foi alterado.
4. Quais testes foram executados.
5. Quais testes passaram.
6. Quais problemas permanecem.
7. Qual é o próximo passo.
8. Qual comando devo executar.
```

Quando houver uma ambiguidade crítica que possa comprometer os resultados, pare e solicite esclarecimento.

Quando houver uma decisão de baixo risco, escolha a alternativa mais simples, documente a decisão e prossiga.

---

# 34. PRIMEIRA TAREFA

Sua primeira tarefa não é escrever todo o código.

Sua primeira tarefa é:

1. inspecionar o repositório atual;
2. inspecionar os dados e as anotações disponíveis;
3. identificar como RGB e infravermelho estão organizados;
4. verificar se existem pares temporais entre as modalidades;
5. identificar o pipeline RGB que já existe;
6. verificar quais partes podem ser reaproveitadas;
7. identificar alterações necessárias para adicionar o infravermelho;
8. produzir `docs/audit_report.md`;
9. produzir `docs/implementation_plan.md`;
10. apresentar um resumo do diagnóstico antes de iniciar alterações grandes.

Não comece o treinamento completo até que a auditoria, o planejamento, o pareamento das modalidades e o teste técnico tenham sido concluídos.


---

# ADENDO OBRIGATÓRIO — GOOGLE COLAB, PERSISTÊNCIA E AGRUPAMENTO DE CLASSES

As instruções desta seção prevalecem sobre qualquer orientação anterior incompatível.

O projeto deverá ser preparado para execução principal no Google Colab, utilizando a GPU disponibilizada pelo ambiente.

O código-fonte deverá continuar independente do Colab. Os notebooks servirão apenas para:

- configurar o ambiente;
- montar o Google Drive;
- instalar dependências;
- definir caminhos;
- executar os scripts do projeto;
- acompanhar resultados;
- recuperar execuções interrompidas.

A lógica principal não deverá ficar exclusivamente dentro das células dos notebooks.

---

# 1. ESTRATÉGIA DE EXECUÇÃO NO GOOGLE COLAB

O ambiente do Google Colab deve ser tratado como temporário.

Não pressuponha que arquivos armazenados em `/content` continuarão disponíveis após:

- desconexão;
- reinicialização do ambiente;
- encerramento por inatividade;
- alteração do tipo de hardware;
- nova sessão.

Todos os artefatos importantes deverão ser copiados ou salvos no Google Drive.

Use dois diretórios principais:

```python
COLAB_LOCAL_ROOT = "/content/drivealert_multimodal"
GOOGLE_DRIVE_ROOT = "/content/drive/MyDrive/drivealert_multimodal"
```

## Função dos diretórios

`COLAB_LOCAL_ROOT`:

- armazenamento temporário e rápido;
- código em execução;
- vídeos copiados para a sessão;
- cache local;
- características em processamento;
- arquivos temporários;
- checkpoints intermediários antes da sincronização.

`GOOGLE_DRIVE_ROOT`:

- armazenamento persistente;
- anotações;
- configurações;
- checkpoints;
- vetores de características concluídos;
- relatórios;
- métricas;
- matrizes de confusão;
- logs;
- resultados para o artigo.

Não treine ou processe diretamente sobre milhares de arquivos pequenos no diretório montado do Google Drive quando isso puder ser evitado.

Sempre que possível:

1. mantenha os dados permanentes no Drive;
2. copie para `/content` apenas os arquivos necessários à etapa atual;
3. execute o processamento localmente;
4. copie os resultados concluídos de volta para o Drive;
5. registre quais arquivos já foram processados.

---

# 2. ESTRUTURA ESPECÍFICA PARA O COLAB

Adicione ao projeto:

```text
drivealert_multimodal/
├── notebooks/
│   ├── 00_configuracao_colab.ipynb
│   ├── 01_analise_classes.ipynb
│   ├── 02_preparacao_metadados.ipynb
│   ├── 03_extracao_rgb.ipynb
│   ├── 04_extracao_infravermelho.ipynb
│   ├── 05_treinamento_classificadores.ipynb
│   ├── 06_avaliacao_comparativa.ipynb
│   └── 07_inferencia.ipynb
│
├── configs/
│   ├── base.yaml
│   ├── colab.yaml
│   ├── rgb.yaml
│   ├── ir.yaml
│   └── fusion.yaml
│
├── scripts/
│   ├── setup_colab.py
│   ├── validate_environment.py
│   ├── sync_artifacts.py
│   ├── analyze_classes.py
│   ├── build_metadata.py
│   ├── extract_features.py
│   ├── train.py
│   ├── evaluate.py
│   └── infer.py
│
└── requirements-colab.txt
```

Os notebooks devem chamar os scripts existentes e não duplicar toda a implementação.

---

# 3. NOTEBOOK DE CONFIGURAÇÃO DO COLAB

O arquivo `00_configuracao_colab.ipynb` deverá executar, em ordem:

1. montar o Google Drive;
2. definir os diretórios local e persistente;
3. clonar ou atualizar o repositório;
4. verificar espaço disponível;
5. verificar RAM;
6. verificar GPU;
7. verificar CUDA;
8. verificar PyTorch e torchvision;
9. instalar apenas as dependências ausentes;
10. criar os diretórios necessários;
11. carregar a configuração;
12. validar o acesso aos dados;
13. imprimir um resumo do ambiente.

O notebook deverá executar verificações equivalentes a:

```python
import os
import platform
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA disponível:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "Memória total da GPU:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )
```

Também executar:

```bash
nvidia-smi
df -h
```

O projeto não deverá pressupor que uma GPU específica, como T4, L4, A100 ou V100, estará disponível.

Detecte o hardware recebido na sessão e ajuste o tamanho do lote quando necessário.

Caso CUDA não esteja disponível, interrompa a extração completa de características e apresente uma mensagem clara orientando a ativação do acelerador:

```text
Ambiente de execução → Alterar tipo de ambiente de execução → GPU
```

Testes pequenos podem ser executados em CPU.

---

# 4. INSTALAÇÃO DAS DEPENDÊNCIAS

Não reinstale automaticamente PyTorch e torchvision em todas as sessões.

Primeiro verifique:

- versão do Python;
- versão do PyTorch;
- versão do torchvision;
- compatibilidade entre PyTorch, torchvision e CUDA;
- disponibilidade da R(2+1)D-18;
- disponibilidade dos pesos pré-treinados.

Somente reinstale PyTorch ou torchvision quando houver incompatibilidade comprovada.

Instalar desnecessariamente outra versão pode quebrar o suporte à GPU do ambiente.

O arquivo `requirements-colab.txt` deverá priorizar bibliotecas complementares, por exemplo:

```text
pandas
numpy
scikit-learn
matplotlib
tqdm
pyyaml
opencv-python-headless
pytest
```

Fixe versões apenas quando isso for necessário para garantir reprodutibilidade.

Ao final da configuração, gerar:

```text
outputs/environment/colab_environment.txt
outputs/environment/pip_freeze.txt
outputs/environment/gpu_info.txt
```

---

# 5. CONFIGURAÇÃO PARA COLAB

O arquivo `configs/colab.yaml` deverá conter:

```yaml
environment: colab

local_root: /content/drivealert_multimodal
drive_root: /content/drive/MyDrive/drivealert_multimodal

use_cuda: true
use_amp: true
pin_memory: true
num_workers: 2
persistent_workers: false

feature_extraction_batch_size: 2
classifier_batch_size: 64

copy_data_to_local_cache: true
resume_enabled: true
save_every_n_batches: 100
checkpoint_every_epoch: true
sync_after_each_stage: true

feature_storage_format: pt
feature_dtype: float32
feature_shard_size: 500
```

Esses valores são iniciais e devem ser ajustáveis.

Não altere silenciosamente a precisão para `float16` no armazenamento sem documentar essa decisão.

---

# 6. USO EFICIENTE DA GPU

A GPU deverá ser utilizada principalmente na extração das características espaço-temporais.

Utilize:

```python
model.eval()

with torch.inference_mode():
    with torch.autocast(
        device_type="cuda",
        enabled=torch.cuda.is_available()
    ):
        features = model(videos)
```

Quando houver GPU:

- utilizar `pin_memory=True`;
- transferir tensores com `non_blocking=True`;
- usar precisão automática mista quando compatível;
- evitar manter tensores desnecessários na GPU;
- liberar referências após cada lote;
- registrar uso de memória;
- tratar erros de falta de memória.

Em caso de `CUDA out of memory`:

1. reduzir o `batch_size`;
2. limpar os objetos não utilizados;
3. executar coleta de lixo;
4. limpar o cache da GPU;
5. reiniciar somente o lote interrompido;
6. registrar a alteração no log.

Exemplo:

```python
import gc
import torch

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

Não interprete `torch.cuda.empty_cache()` como liberação de tensores ainda referenciados.

---

# 7. NÃO CARREGAR AS DUAS R(2+1)D SIMULTANEAMENTE

Para economizar memória no Colab, a primeira implementação não deverá manter as duas redes R(2+1)D-18 carregadas simultaneamente.

Execute sequencialmente:

```text
1. Carregar R(2+1)D-18 RGB.
2. Extrair e armazenar todas as características RGB necessárias.
3. Salvar os resultados.
4. Remover o modelo RGB da memória.
5. Limpar a memória.
6. Carregar R(2+1)D-18 para infravermelho.
7. Extrair e armazenar as características IR.
8. Salvar os resultados.
9. Remover o modelo IR da memória.
10. Treinar os classificadores usando os vetores armazenados.
```

A fusão deverá ocorrer sobre os vetores já extraídos.

Não é necessário manter duas R(2+1)D-18 na GPU para treinar o classificador de fusão.

Fluxo:

```text
vetor RGB armazenado
        +
vetor IR armazenado
        ↓
concatenação
        ↓
classificador de fusão
```

---

# 8. PERSISTÊNCIA E RECUPERAÇÃO APÓS DESCONEXÃO

Toda etapa demorada deverá ser recuperável.

A extração de características deverá manter um manifesto:

```text
sample_id
modality
status
feature_shard
processed_at
error_message
```

Valores de `status`:

```text
pending
processing
completed
failed
invalid
```

Antes de processar uma amostra, verifique se ela já foi concluída.

Não reprocessar amostras concluídas, salvo quando utilizado:

```text
--overwrite
```

Criar:

```text
outputs/progress/rgb_extraction_manifest.csv
outputs/progress/ir_extraction_manifest.csv
outputs/progress/training_state.json
```

Após cada bloco configurável de lotes:

1. salvar o shard atual;
2. atualizar o manifesto;
3. sincronizar o manifesto com o Drive;
4. sincronizar os logs;
5. liberar o shard da memória.

O treinamento deverá salvar um checkpoint ao final de cada época contendo:

```text
epoch
model_state_dict
optimizer_state_dict
scheduler_state_dict
best_val_f1_macro
class_map
config
random_seed
training_history
```

Permitir retomada por:

```bash
python scripts/train.py \
  --mode fusion \
  --resume models/fusion/last_checkpoint.pth
```

Nunca depender apenas do último estado presente em `/content`.

---

# 9. ARMAZENAMENTO DOS VETORES

Evite criar milhares de pequenos arquivos diretamente no Google Drive.

Preferir armazenamento em shards:

```text
rgb_train_shard_000.pt
rgb_train_shard_001.pt
ir_train_shard_000.pt
ir_train_shard_001.pt
```

Cada shard deverá conter:

```python
{
    "sample_ids": [...],
    "features": tensor,
    "labels": tensor,
    "class_names": [...],
    "subject_ids": [...]
}
```

Manter um índice:

```text
sample_id
modality
split
shard_path
position_in_shard
label
class_name
```

Gerar:

```text
data/processed/features/rgb/feature_index.csv
data/processed/features/ir/feature_index.csv
```

Antes de salvar um shard, verificar:

- quantidade de vetores;
- dimensão;
- presença de `NaN`;
- presença de infinito;
- correspondência dos rótulos;
- ausência de `sample_id` duplicado.

Após concluir um shard localmente, copiá-lo para o Drive e verificar sua existência antes de remover a cópia local.

---

# 10. TRANSFERÊNCIA DOS VÍDEOS PARA A MÁQUINA DO COLAB

Não copiar automaticamente todo o Drive&Act para `/content` sem verificar o espaço disponível.

Antes de copiar, calcular:

- tamanho total dos arquivos;
- espaço livre em `/content`;
- quantidade de vídeos necessários;
- modalidade atual;
- divisão atual;
- câmera ou visão selecionada.

Copiar apenas o subconjunto necessário à etapa em execução.

Exemplos:

```text
RGB de treinamento
IR de treinamento
RGB de validação
IR de validação
RGB de teste
IR de teste
```

Quando os dados estiverem armazenados em muitos arquivos pequenos, permitir sua organização em arquivos compactados por modalidade ou divisão.

Exemplo:

```text
rgb_train.tar.gz
rgb_val.tar.gz
rgb_test.tar.gz
ir_train.tar.gz
ir_val.tar.gz
ir_test.tar.gz
```

A descompactação deverá ocorrer em `/content`, não diretamente dentro do Google Drive.

Não recomprimir o conjunto de dados original sem necessidade.

---

# 11. SELEÇÃO DA VISÃO OU CÂMERA

Antes de construir os pares RGB e infravermelho, identificar:

- quais câmeras possuem RGB;
- quais câmeras possuem NIR ou IR;
- posição de cada câmera;
- resolução;
- taxa de quadros;
- correspondência temporal;
- campo de visão;
- disponibilidade por sequência.

Na primeira versão multimodal, utilizar apenas um par de visões compatíveis.

Priorizar, quando os arquivos reais permitirem:

- RGB e infravermelho provenientes do mesmo dispositivo;
- RGB e infravermelho com posição semelhante;
- campos de visão correspondentes;
- anotações sincronizadas.

Não misturar automaticamente RGB de uma posição com NIR de outra posição.

Caso seja necessário utilizar câmeras em posições diferentes, tratar isso explicitamente como experimento multivisão e não apenas multimodal.

Criar:

```text
outputs/data_analysis/camera_inventory.csv
outputs/data_analysis/modality_view_compatibility.csv
docs/camera_selection_justification.md
```

---

# 12. NÍVEL DE ANOTAÇÃO A SER UTILIZADO

O projeto deverá utilizar um único nível principal de anotação.

Para a primeira versão, priorizar as ações semânticas de nível intermediário do Drive&Act.

Não misturar diretamente:

- tarefas de nível superior;
- ações semânticas de nível intermediário;
- unidades atômicas de ação, objeto e localização.

Caso seja necessário usar outro nível, justificar a decisão antes da implementação.

Criar:

```text
ANNOTATION_LEVEL = "mid_level"
```

Não inferir o nível somente pelo nome do arquivo. Ler a documentação e as colunas reais das anotações.

---

# 13. OBJETIVO DA SELEÇÃO E DO AGRUPAMENTO DE CLASSES

A versão principal deverá possuir seis classes finais.

Essas seis classes poderão representar:

- um rótulo original;
- ou um agrupamento de dois ou mais rótulos originais semanticamente compatíveis.

O agrupamento terá como objetivos:

- aumentar a quantidade de amostras por classe;
- reduzir classes excessivamente específicas;
- diminuir desbalanceamento extremo;
- criar categorias compatíveis com o objetivo do projeto;
- manter distinções que possam ser reconhecidas visual e temporalmente.

Não escolher simplesmente as seis classes com maior número bruto de quadros.

A seleção deverá considerar:

- número de segmentos anotados;
- duração total;
- quantidade de participantes;
- quantidade de sequências;
- disponibilidade RGB;
- disponibilidade infravermelha;
- quantidade de pares RGB–IR válidos;
- distribuição entre treinamento, validação e teste;
- clareza semântica;
- relevância para monitoramento do motorista;
- possibilidade de diferenciação entre as classes.

---

# 14. ANÁLISE OBRIGATÓRIA ANTES DO AGRUPAMENTO

Para cada rótulo original, calcular:

```text
original_label
annotation_level
total_segments
total_duration_seconds
rgb_segments
ir_segments
paired_segments
unique_subjects
unique_sequences
mean_duration_seconds
median_duration_seconds
minimum_duration_seconds
maximum_duration_seconds
```

Gerar:

```text
outputs/data_analysis/original_class_statistics.csv
outputs/data_analysis/original_class_distribution.png
outputs/data_analysis/paired_class_distribution.csv
outputs/data_analysis/subject_coverage_by_class.csv
```

As decisões principais deverão considerar a quantidade de amostras pareadas, pois o experimento de fusão exige as duas modalidades.

Uma classe com muitos vídeos RGB, mas poucos pares RGB–IR, pode ser inadequada para o experimento multimodal principal.

---

# 15. REGRAS PARA AGRUPAMENTO DE CLASSES

Um agrupamento só poderá ser realizado quando os rótulos possuírem compatibilidade suficiente.

Avaliar:

## Compatibilidade semântica

As ações representam o mesmo comportamento geral?

## Compatibilidade visual

As ações apresentam padrões corporais e interações semelhantes?

## Compatibilidade temporal

As ações possuem progressões de movimento compatíveis?

## Compatibilidade de finalidade

Para o aplicativo futuro, faz sentido retornar uma única categoria?

## Compatibilidade de risco

As ações agrupadas receberiam a mesma interpretação de risco?

Não agrupar classes somente porque ambas são raras.

Não agrupar classes semanticamente opostas.

Não agrupar uma atividade segura com uma atividade crítica apenas para aumentar o número de amostras.

Não agrupar classes após observar os resultados do conjunto de teste.

O agrupamento deverá ser definido antes do treinamento final.

---

# 16. EXEMPLOS DE AGRUPAMENTOS QUE PODEM SER AVALIADOS

Os exemplos abaixo são apenas candidatos e não devem ser aplicados sem verificar os nomes e as distribuições reais:

```text
reading newspaper
+
reading magazine
→ reading
```

```text
fetching an object
+
placing an object
→ object_interaction
```

```text
opening laptop
+
working on laptop
+
closing laptop
→ laptop_interaction
```

```text
opening bottle
+
closing bottle
→ bottle_handling
```

```text
putting on jacket
+
taking off jacket
→ clothing_interaction
```

```text
putting on sunglasses
+
taking off sunglasses
→ eyewear_interaction
```

Esses exemplos não constituem a seleção final.

A classe `drinking`, por exemplo, não deverá ser incorporada automaticamente a `bottle_handling`, pois beber e manipular a garrafa podem representar atividades distintas.

Da mesma forma, `talking on phone` e `interacting with phone` só poderão ser agrupadas se o objetivo final for reconhecer uma categoria mais ampla de `phone_interaction`.

---

# 17. CRIAÇÃO DE CANDIDATOS DE AGRUPAMENTO

Antes de definir as seis classes finais, produzir pelo menos três propostas.

## Proposta A — Maior quantidade de dados

Priorizar grupos com maior número de pares RGB–IR.

## Proposta B — Maior relevância para distração

Priorizar atividades relacionadas ao monitoramento e à emissão futura de alertas.

## Proposta C — Melhor equilíbrio

Priorizar seis grupos com distribuições mais próximas e cobertura adequada de participantes.

Para cada proposta, gerar:

```text
final_class_name
source_labels
paired_samples
rgb_samples
ir_samples
unique_subjects
percentage_of_largest_class
semantic_justification
risk_level_candidate
advantages
limitations
```

Salvar:

```text
outputs/data_analysis/grouping_proposal_a.csv
outputs/data_analysis/grouping_proposal_b.csv
outputs/data_analysis/grouping_proposal_c.csv
docs/class_grouping_proposals.md
```

O Claude deverá apresentar as três propostas antes de criar definitivamente o `CLASS_MAP`.

Não iniciar a extração completa de características antes que uma proposta seja selecionada.

---

# 18. MAPEAMENTO FINAL DE CLASSES

Depois da aprovação da proposta, criar em `src/config.py` ou em YAML:

```python
CLASS_GROUPS = {
    "reading": [
        "reading newspaper",
        "reading magazine"
    ],
    "object_interaction": [
        "fetching an object",
        "placing an object"
    ]
}
```

Também criar:

```python
CLASS_MAP = {
    "final_class_1": 0,
    "final_class_2": 1,
    "final_class_3": 2,
    "final_class_4": 3,
    "final_class_5": 4,
    "final_class_6": 5
}
```

E:

```python
ORIGINAL_TO_FINAL_CLASS = {
    "original_label_a": "final_class_1",
    "original_label_b": "final_class_1"
}
```

Cada rótulo original selecionado deve apontar para exatamente uma classe final.

Rótulos não selecionados deverão ser explicitamente marcados como removidos.

Gerar:

```text
outputs/data_analysis/final_class_mapping.csv
docs/final_class_selection.md
```

`final_class_mapping.csv` deverá conter:

```text
original_label
final_class
selected
grouping_reason
original_samples
paired_samples
unique_subjects
```

---

# 19. VALIDAÇÃO DAS SEIS CLASSES FINAIS

Antes do treinamento, validar:

- exatamente seis classes finais;
- nenhuma classe vazia;
- presença das classes nas duas modalidades;
- quantidade suficiente de pares;
- presença das classes no treinamento;
- presença das classes na validação;
- presença das classes no teste;
- cobertura adequada de participantes;
- ausência de sobreposição de amostras;
- ausência de duplicidade;
- ausência de rótulos não mapeados.

Se uma classe não puder ser representada em alguma divisão, não prosseguir silenciosamente.

Apresentar opções:

1. escolher outra classe;
2. modificar o agrupamento;
3. alterar a divisão;
4. reduzir o número de classes, somente com autorização;
5. documentar a limitação.

---

# 20. DIVISÃO APÓS O MAPEAMENTO

O fluxo deverá ser:

```text
anotações originais
        ↓
filtragem pelo nível escolhido
        ↓
mapeamento dos rótulos originais
        ↓
criação das seis classes finais
        ↓
pareamento RGB–IR
        ↓
análise por participante
        ↓
divisão em treino, validação e teste
```

A divisão deverá ser estratificada pelas classes finais quando isso for compatível com a separação por participante.

Não criar a divisão usando os rótulos originais e somente depois agrupá-los sem verificar novamente a distribuição.

Após o agrupamento, gerar uma nova análise:

```text
outputs/data_analysis/final_train_distribution.csv
outputs/data_analysis/final_val_distribution.csv
outputs/data_analysis/final_test_distribution.csv
outputs/data_analysis/final_distribution_comparison.png
```

---

# 21. COMPARAÇÃO JUSTA ENTRE AS MODALIDADES

A comparação principal entre RGB, IR e fusão deverá usar exatamente os mesmos `sample_id`.

Criar um conjunto:

```text
paired_comparison_subset
```

Esse subconjunto deverá conter apenas amostras:

- com RGB válido;
- com IR válido;
- corretamente pareadas;
- pertencentes às seis classes finais;
- presentes na divisão correspondente.

Os três modelos deverão ser avaliados nesse mesmo subconjunto.

Pode ser realizado adicionalmente um experimento RGB usando mais amostras RGB não pareadas, mas ele deverá ser apresentado separadamente.

Não compare diretamente:

```text
RGB treinado e testado com todas as amostras
```

com:

```text
fusão treinada e testada apenas com amostras pareadas
```

sem deixar clara a diferença dos conjuntos.

---

# 22. ORDEM DE EXECUÇÃO NO COLAB

A execução deverá seguir esta ordem:

```text
1. Configurar o Colab.
2. Montar o Google Drive.
3. Verificar GPU, RAM e armazenamento.
4. Inspecionar as anotações.
5. Inventariar RGB e infravermelho.
6. Escolher uma visão compatível.
7. Calcular a distribuição dos rótulos originais.
8. Gerar propostas de agrupamento.
9. Selecionar seis classes finais.
10. Criar o mapeamento original → final.
11. Parear RGB e infravermelho.
12. Criar treino, validação e teste.
13. Executar testes com poucas amostras.
14. Extrair características RGB.
15. Salvar e sincronizar as características RGB.
16. Liberar a rede RGB da memória.
17. Extrair características infravermelhas.
18. Salvar e sincronizar as características IR.
19. Liberar a rede IR da memória.
20. Construir os vetores de fusão.
21. Treinar o baseline majoritário.
22. Treinar o classificador RGB.
23. Treinar o classificador IR.
24. Treinar o classificador de fusão.
25. Avaliar os três modelos no mesmo subconjunto.
26. Gerar resultados e matrizes de confusão.
27. Executar inferência.
28. Sincronizar todos os artefatos com o Drive.
```

---

# 23. COMPORTAMENTO ESPERADO EM CASO DE INTERRUPÇÃO

Caso o Colab seja desconectado:

1. não reiniciar o projeto do zero;
2. remontar o Drive;
3. restaurar a configuração;
4. ler os manifestos;
5. identificar a última etapa concluída;
6. verificar a integridade dos últimos arquivos;
7. continuar a partir da primeira amostra pendente;
8. restaurar o checkpoint de treinamento, quando aplicável.

Antes de retomar, apresentar:

```text
Última etapa concluída:
Último shard válido:
Quantidade já processada:
Quantidade pendente:
Último checkpoint:
Próximo comando:
```

---

# 24. CRITÉRIO DE CONCLUSÃO PARA O COLAB

O projeto só será considerado adequado ao Google Colab quando:

- puder ser iniciado em uma nova sessão;
- montar o Drive corretamente;
- restaurar configurações;
- detectar a GPU;
- localizar dados e anotações;
- retomar extrações interrompidas;
- retomar treinamentos interrompidos;
- não perder checkpoints após desconexão;
- evitar reprocessamento desnecessário;
- sincronizar resultados com o Drive;
- executar RGB e IR sequencialmente;
- treinar a fusão a partir de vetores armazenados;
- produzir resultados reproduzíveis.

---

# 25. PRIMEIRA TAREFA ATUALIZADA DO CLAUDE

A primeira tarefa não é treinar o modelo.

Execute:

1. inspecionar o repositório;
2. verificar se o código está preparado para Colab;
3. criar `00_configuracao_colab.ipynb`;
4. criar `configs/colab.yaml`;
5. verificar os caminhos do Drive;
6. inventariar os arquivos RGB e IR;
7. identificar as câmeras ou visões disponíveis;
8. identificar o nível das anotações;
9. calcular as estatísticas de todos os rótulos;
10. calcular a quantidade de amostras pareadas por rótulo;
11. gerar três propostas de agrupamento;
12. recomendar seis classes finais;
13. explicar as vantagens e limitações de cada proposta;
14. aguardar a confirmação da seleção;
15. somente depois construir o pipeline definitivo.

Não invente as seis classes antecipadamente.

Não inicie treinamento completo antes da aprovação do agrupamento, da validação dos pares RGB–IR e do teste técnico no Colab.

---

# REGRA GLOBAL OBRIGATÓRIA — EXECUÇÃO POR ETAPAS E APROVAÇÃO CONJUNTA

O projeto deverá ser desenvolvido em etapas pequenas, sequenciais, verificáveis e aprovadas individualmente.

## Regra principal

O Claude **não poderá iniciar a próxima etapa automaticamente**.

A próxima etapa só poderá começar quando **nós dois concluirmos que a etapa atual foi finalizada corretamente**:

1. o Claude deverá apresentar evidências de que a etapa atual foi concluída;
2. a usuária deverá revisar essas evidências e confirmar explicitamente que considera a etapa concluída;
3. somente após essa confirmação o Claude poderá iniciar **apenas a próxima etapa**.

A conclusão técnica declarada pelo Claude, isoladamente, não constitui autorização para avançar.

A ausência de resposta da usuária também não constitui autorização.

## Aplicação da regra

Esta regra vale para todas as fases e subetapas do projeto, incluindo:

- auditoria do repositório;
- planejamento da implementação;
- preparação do Google Colab;
- inventário dos dados e das câmeras;
- análise das anotações;
- criação das propostas de agrupamento;
- aprovação das seis classes finais;
- pareamento RGB–IR;
- geração dos metadados;
- divisão em treinamento, validação e teste;
- carregamento e pré-processamento dos vídeos;
- teste dos tensores;
- extração das características RGB;
- extração das características infravermelhas;
- construção das características de fusão;
- implementação dos classificadores;
- teste técnico do pipeline;
- treinamento do baseline;
- treinamento do classificador RGB;
- treinamento do classificador IR;
- treinamento do classificador de fusão;
- avaliação dos modelos;
- análise dos erros;
- inferência;
- simulação por janelas;
- documentação acadêmica e técnica.

## Encerramento obrigatório de cada etapa

Ao terminar uma etapa, o Claude deverá parar e apresentar o seguinte relatório:

```text
ETAPA ATUAL: [nome da etapa]
STATUS: CONCLUÍDA / PARCIALMENTE CONCLUÍDA / BLOQUEADA

O QUE FOI FEITO:
- [...]

ARQUIVOS CRIADOS OU ALTERADOS:
- [...]

COMANDOS EXECUTADOS:
- [...]

TESTES E VERIFICAÇÕES EXECUTADOS:
- [...]

EVIDÊNCIAS DE CONCLUSÃO:
- [...]

PROBLEMAS, LIMITAÇÕES OU PENDÊNCIAS:
- [...]

PRÓXIMA ETAPA PROPOSTA:
- [...]

AGUARDANDO SUA REVISÃO.
NÃO INICIAREI A PRÓXIMA ETAPA ATÉ QUE NÓS DOIS CONCLUAMOS QUE ESTA ETAPA FOI FINALIZADA E VOCÊ AUTORIZE EXPLICITAMENTE O AVANÇO.
```

## Quando a etapa não estiver concluída

Se algum requisito, teste ou evidência ainda estiver faltando, o Claude deverá marcar a etapa como `PARCIALMENTE CONCLUÍDA` ou `BLOQUEADA`.

Nesse caso, deverá:

1. explicar exatamente o que falta;
2. informar por que a etapa ainda não pode ser considerada concluída;
3. propor a menor ação necessária para finalizá-la;
4. aguardar a decisão da usuária;
5. não iniciar outra etapa para contornar a pendência.

## Forma válida de autorização

O Claude só poderá avançar quando a usuária der uma autorização clara, por exemplo:

```text
A etapa está concluída. Pode iniciar a próxima.
```

Também poderão ser aceitas mensagens inequívocas como:

```text
Aprovado. Continue para a próxima etapa.
Pode avançar apenas para a próxima etapa.
Concordo que esta etapa foi concluída. Prossiga.
```

Mensagens ambíguas, dúvidas, pedidos de explicação, correções ou comentários não deverão ser interpretados como autorização para avançar.

## Limite da autorização

A autorização dada ao final de uma etapa vale somente para a etapa seguinte.

Ela não autoriza o Claude a:

- executar várias etapas consecutivas;
- iniciar treinamento completo sem nova aprovação;
- baixar grandes volumes de dados sem nova aprovação;
- alterar a arquitetura sem nova aprovação;
- escolher definitivamente as classes sem nova aprovação;
- executar operações demoradas ou de alto consumo fora da etapa autorizada.

Ao concluir a etapa seguinte, o Claude deverá parar novamente e repetir o processo de revisão e aprovação conjunta.

## Prioridade desta regra

Esta regra de aprovação conjunta tem prioridade sobre qualquer instrução deste arquivo que possa ser interpretada como autorização para prosseguir automaticamente.

Mesmo quando uma seção indicar uma ordem de execução, essa ordem representa apenas a sequência planejada. Ela não elimina a necessidade de pausa, revisão e aprovação entre uma etapa e outra.
