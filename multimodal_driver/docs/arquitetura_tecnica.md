# Documentação Técnica do Projeto

**Projeto:** Sistema Multimodal de Reconhecimento de Atividades de Motoristas  
**Arquitetura principal:** R(2+1)D-18 + MLP  
**Modalidades:** RGB + NIR (Near-Infrared)

---

## 1. Stack Tecnológico

| Biblioteca | Versão mínima | Finalidade |
|------------|--------------|------------|
| Python | 3.10 | Linguagem principal |
| PyTorch | 2.0 | Framework de deep learning |
| torchvision | 0.15 | Modelos pré-treinados (R(2+1)D-18) |
| OpenCV (cv2) | 4.8 | Leitura e decodificação de vídeos |
| NumPy | 1.24 | Operações numéricas |
| pandas | 2.0 | Manipulação de metadados e CSVs |
| scikit-learn | 1.3 | Métricas de avaliação |
| matplotlib | 3.7 | Curvas de treinamento e matrizes de confusão |
| tqdm | 4.65 | Barras de progresso |
| PyYAML | 6.0 | Carregamento de configurações |
| pytest | 7.4 | Testes automatizados |

**Ambiente de execução:** Google Colab (GPU T4/L4/A100)  
**Armazenamento:** Google Drive (persistência) + `/content` (temporário/rápido)

---

## 2. Estrutura de Módulos

```
multimodal_driver/
│
├── configs/              # Configurações YAML
│   ├── base.yaml         # Valores padrão de todos os experimentos
│   └── colab.yaml        # Sobrescreve base.yaml para o Colab
│
├── src/
│   ├── config.py         # Carrega e mescla configs; detecta dispositivo
│   ├── seed.py           # Garante reprodutibilidade
│   ├── utils.py          # Logger, JSON, remap_video_path, etc.
│   │
│   ├── data/
│   │   ├── video_reader.py   # Leitura de frames com OpenCV
│   │   ├── transforms.py     # Pré-processamento RGB e NIR
│   │   └── datasets.py       # Dataset PyTorch para vídeos
│   │
│   ├── models/
│   │   ├── feature_extractor.py  # R(2+1)D-18 como extratora
│   │   ├── classifiers.py        # MLP com L2 norm
│   │   └── fusion.py             # Construção de features de fusão
│   │
│   ├── features/
│   │   ├── extract_rgb.py            # Pipeline de extração RGB
│   │   ├── extract_ir.py             # Pipeline de extração NIR
│   │   ├── build_fusion_features.py  # Concatenação RGB + NIR
│   │   └── feature_storage.py        # ShardWriter + ManifestTracker
│   │
│   └── training/
│       ├── train_classifier.py  # Loop de treinamento completo
│       ├── early_stopping.py    # Critério de parada antecipada
│       ├── metrics.py           # Acurácia, F1, relatórios
│       └── losses.py            # Pesos de classe + CrossEntropyLoss
│
├── scripts/
│   ├── extract_features.py  # CLI para extração
│   └── train.py             # CLI para treinamento
│
└── notebooks/
    ├── 00_configuracao_colab.ipynb
    ├── 03_extracao_rgb.ipynb
    ├── 04_extracao_infravermelho.ipynb
    └── 05_treinamento_classificadores.ipynb
```

---

## 3. Backbone: R(2+1)D-18

### Arquitetura

A R(2+1)D-18 é uma rede residual que decompõe convoluções 3D em dois
passos sequenciais:

```
Convolução 3D tradicional (K×K×T):
    espaço e tempo são processados juntos
    parâmetros: K × K × T × Cin × Cout

R(2+1)D — decomposição:
    1. Convolução 2D espacial (K×K):  K × K × 1 × Cin × M
    2. Convolução 1D temporal (T):    1 × 1 × T × M  × Cout
    onde M é uma dimensão intermediária
```

**Vantagens:**
- Menos parâmetros que a 3D completa (mais eficiente)
- Não-linearidade extra (ReLU) entre as duas convoluções
- Gradientes mais fáceis de propagar (treinamento mais estável)

### Especificações

| Parâmetro | Valor |
|-----------|-------|
| Profundidade | 18 camadas (residual) |
| Entrada esperada | (B, 3, 16, 112, 112) |
| Saída (antes do fc) | (B, 512) |
| Pesos pré-treinados | Kinetics-400 |
| Parâmetros totais | ~31 milhões |
| Tamanho em memória | ~120 MB |

### Carregamento no projeto

```python
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

weights = R2Plus1D_18_Weights.DEFAULT      # Kinetics-400
model = r2plus1d_18(weights=weights)

feature_dim = model.fc.in_features         # 512 — obtido da arquitetura
model.fc = torch.nn.Identity()             # remove classificador original

for param in model.parameters():
    param.requires_grad = False            # congela todos os pesos
```

---

## 4. Pipeline de Dados

### 4.1 Leitura de Vídeo (`src/data/video_reader.py`)

```
Arquivo .mp4
    │
    ▼
cv2.VideoCapture(path)
    │
    ▼
sample_frame_indices(start, end, num_frames=16)
    │  Seleciona 16 índices uniformemente distribuídos
    │  entre frame_start e frame_end
    │  Se duração < 16 frames: repete o último frame
    │
    ▼
Leitura dos frames selecionados
    │  cv2.VideoCapture.read() com seek para cada índice
    │
    ▼
Array NumPy: (T=16, H, W, C=3)  dtype=uint8  valores 0-255
```

**Amostragem temporal:**
```python
indices = np.linspace(start, end - 1, num_frames, dtype=int)
# Exemplo: start=0, end=90, num_frames=16
# → [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 89]
```

### 4.2 Pré-processamento (`src/data/transforms.py`)

**Normalização usada (Kinetics-400):**
```python
KINETICS_MEAN = [0.43216, 0.394666, 0.37645]
KINETICS_STD  = [0.22803, 0.22145,  0.216989]
```

**Pipeline RGB:**
```
NumPy (T, H, W, 3) uint8 [0-255]
    │
    ▼
float32 / 255.0  →  [0.0, 1.0]
    │
    ▼
Redimensionamento: (H, W) → (112, 112)  via cv2.resize
    │
    ▼
Normalização: (pixel - mean) / std
    │
    ▼
Permutação de eixos: (T, H, W, C) → (C, T, H, W)
    │
    ▼
torch.Tensor: (3, 16, 112, 112) float32
```

**Pipeline NIR:** idêntico ao RGB.
- NIR da câmera `a_column_co_driver` já vem com 3 canais (não precisa replicação)
- Mesmas stats de normalização do Kinetics-400 (decisão de v1; stats NIR reais = trabalho futuro)
- Sem ColorJitter (transformação de cor não faz sentido para NIR)

---

## 5. Armazenamento de Features (`src/features/feature_storage.py`)

### Formato dos Shards

Cada shard é um arquivo `.pt` (formato nativo do PyTorch):

```python
{
    "sample_ids":  ["vp01_run1b_..._ch00", ...],   # lista de strings
    "features":    torch.Tensor(N, 512),            # float32
    "labels":      torch.Tensor(N,),                # int64
    "class_names": ["sitting_still", ...],          # lista de strings
    "subject_ids": ["vp01", ...],                   # lista de strings
}
```

**Tamanho por shard (padrão 500 amostras):**
```
500 × 512 × 4 bytes = ~1 MB por shard
```

**Nomenclatura:**
```
rgb_train_shard_000.pt
rgb_train_shard_001.pt
...
ir_train_shard_000.pt
fusion_train_shard_000.pt
```

### Índice CSV

Para cada split e modalidade, um índice registra onde cada amostra está:

```
feature_index_rgb_train.csv
feature_index_ir_train.csv
feature_index_fusion_train.csv
```

Colunas:
```
sample_id | modality | split | shard_path | position_in_shard | label | class_name
```

### Manifesto de Progresso

Permite retomar extrações interrompidas:

```
rgb_train_manifest.csv
ir_train_manifest.csv
```

Colunas:
```
sample_id | status | processed_at | error_message
```

Status possíveis: `completed` | `failed`

---

## 6. Extração de Características

### Fluxo completo

```
CSV de metadados (train.csv / val.csv / test.csv)
    │
    ▼
Para cada linha:
    ├── Verifica manifesto → já processado? pula
    ├── remap_video_path() → converte caminho Windows para Colab
    ├── load_clip() → lê 16 frames do vídeo
    ├── transform() → tensor (3, 16, 112, 112)
    └── Acumula no batch
    │
    ▼
Batch completo (batch_size=2):
    ├── torch.stack() → (2, 3, 16, 112, 112)
    ├── .to(device='cuda')
    ├── model(clips) com torch.inference_mode()
    └── features.cpu() → (2, 512)
    │
    ▼
Para cada feature:
    ├── ShardWriter.add() → buffer interno
    ├── ManifestTracker.mark_completed()
    └── A cada 500 amostras → salva shard em disco
    │
    ▼
Ao final do split:
    ├── ShardWriter.finalize() → salva último shard + gera índice CSV
    └── ManifestTracker.save() → salva manifesto
```

### Remapeamento de caminhos (`src/utils.py`)

O CSV foi gerado no Windows com caminhos absolutos como:
```
c:\Users\odrgu\Desktop\3D CNN\kinect_color\vp1\arquivo.mp4
```

No Colab, o caminho correto é:
```
/content/drive/Computadores/Meu laptop/3D CNN/kinect_color/vp1/arquivo.mp4
```

A função `remap_video_path()` detecta a pasta de dados conhecida no caminho
armazenado (`kinect_color/`, `a_column_co_driver/`) e reconstrói o caminho
usando o `data_root` atual:

```python
def remap_video_path(stored_path, data_root):
    normalized = stored_path.replace("\\", "/")
    for marker in ("kinect_color/", "a_column_co_driver/"):
        idx = normalized.find(marker)
        if idx != -1:
            relative = normalized[idx:]          # ex: "kinect_color/vp1/..."
            return str(Path(data_root) / relative)
    return stored_path
```

---

## 7. Identificador de Amostras (`sample_id`)

Cada amostra tem um identificador único construído como:

```
{subject_id}_{run}_{timestamp}_{ann_id}_{chunk_id}

Exemplo:
vp01_run1b_20180529140247_ann00007_ch00
│     │     │              │        │
│     │     │              │        └─ chunk (segmento de 90 frames)
│     │     │              └─────────── id da anotação
│     │     └────────────────────────── timestamp da sessão
│     └──────────────────────────────── identificador da corrida
└────────────────────────────────────── participante
```

O `chunk_id` é necessário porque atividades longas são divididas em
segmentos de 90 frames (`chunks_90`). Sem ele, múltiplos chunks do mesmo
vídeo teriam o mesmo id.

---

## 8. Arquitetura dos Classificadores (`src/models/classifiers.py`)

### ModalityClassifier (RGB e NIR)

```
Entrada: (batch_size, 512)
    │
    ▼
F.normalize(x, p=2, dim=1)        # L2 norm → vetor de norma unitária
    │
    ▼
nn.LayerNorm(512)                  # normaliza escala dos valores
    │
    ▼
nn.Linear(512 → 256)               # projeção linear
    │
    ▼
nn.ReLU()                          # não-linearidade
    │
    ▼
nn.Dropout(p=0.3)                  # regularização
    │
    ▼
nn.Linear(256 → 6)                 # logits por classe
    │
    ▼
Saída: (batch_size, 6)  — sem softmax (CrossEntropyLoss aplica internamente)
```

### FusionClassifier

Idêntico ao acima, mas com `input_dim = 1024` (512 RGB + 512 NIR):

```
Entrada: (batch_size, 1024)  ← vetor RGB e NIR já concatenados
    │
    ▼
F.normalize(x, p=2, dim=1)
    │
    ▼
nn.LayerNorm(1024)
    │
    ▼
nn.Linear(1024 → 256)
    │
    ▼
nn.ReLU() → Dropout(0.3) → nn.Linear(256 → 6)
    │
    ▼
Saída: (batch_size, 6)
```

**Por que hidden_dim=256 para ambos?**
A decisão mantém o classificador de fusão proporcionalmente equivalente
aos individuais. Aumentar demasiadamente o classificador de fusão
criaria uma comparação injusta.

---

## 9. Construção das Features de Fusão (`src/models/fusion.py`)

```
Índice RGB (feature_index_rgb_train.csv)
    │
    ├── Carrega todos os shards → dict {sample_id: tensor(512)}
    │
Índice NIR (feature_index_ir_train.csv)
    │
    ├── Carrega todos os shards → dict {sample_id: tensor(512)}
    │
    ▼
Interseção dos sample_ids
    │  Apenas amostras presentes nas DUAS modalidades
    │  Amostras sem par são descartadas e registradas no log
    │
    ▼
Para cada sample_id comum:
    fused = torch.cat([rgb_vec(512), ir_vec(512)], dim=0)  → (1024,)
    │
    ▼
ShardWriter → fusion_train_shard_000.pt, 001.pt, ...
    │
    ▼
feature_index_fusion_train.csv
```

---

## 10. Loop de Treinamento (`src/training/train_classifier.py`)

### Configuração

| Parâmetro | Valor padrão | Arquivo |
|-----------|-------------|---------|
| Learning rate | 0.001 | base.yaml |
| Weight decay | 0.0001 | base.yaml |
| Épocas máximas | 30 | base.yaml |
| Batch size | 64 | base.yaml |
| Early stopping patience | 5 | base.yaml |
| Scheduler | CosineAnnealingLR | base.yaml |
| Métrica de seleção | val_f1_macro | fixo no código |

### Fluxo por época

```
Época N:
    │
    ├── TREINO (model.train())
    │   ├── Itera sobre batches de 64 amostras
    │   ├── forward() → logits
    │   ├── CrossEntropyLoss(logits, labels, weight=class_weights)
    │   ├── loss.backward() → calcula gradientes
    │   └── optimizer.step() → atualiza pesos do MLP
    │
    ├── VALIDAÇÃO (model.eval(), torch.no_grad())
    │   ├── Itera sobre batches de validação
    │   ├── forward() → logits
    │   └── Coleta predições e rótulos reais
    │
    ├── scheduler.step() → reduz lr seguindo curva cosseno
    │
    ├── Calcula métricas: loss, accuracy, f1_macro
    │
    ├── Se val_f1_macro > melhor até agora:
    │   └── Salva best_classifier.pth
    │
    ├── Salva last_checkpoint.pth (para retomada)
    │
    └── EarlyStopping: 5 épocas sem melhora → para
```

### Pesos de Classe

Para lidar com desbalanceamento entre classes:

```python
weight[c] = 1 / frequência[c]   # inversamente proporcional à frequência
```

Calculados **somente** com os dados de treino. Nunca com validação ou teste.

### Checkpoints Salvos

```
models/rgb/best_classifier.pth    ← melhor val_f1_macro
models/rgb/last_checkpoint.pth    ← última época (para retomada)
models/rgb/training_log.csv       ← métricas por época
models/rgb/training_curves.png    ← curvas de loss e F1
```

Conteúdo do checkpoint:
```python
{
    "model_state_dict":   ...,      # pesos do MLP
    "optimizer_state_dict": ...,    # estado do AdamW
    "scheduler_state_dict": ...,    # estado do scheduler
    "epoch":              N,
    "val_f1_macro":       0.XX,
    "modality":           "rgb",
    "feature_dim":        512,
    "input_dim":          512,
    "num_classes":        6,
    "class_names":        [...],
    "class_map":          {...},
    "seed":               42,
    "config":             {...},
}
```

---

## 11. Três Experimentos Obrigatórios

| Experimento | Entrada do classificador | Input dim |
|-------------|--------------------------|-----------|
| RGB | vetor RGB (512) | 512 |
| NIR | vetor NIR (512) | 512 |
| Fusão | cat(RGB, NIR) (1024) | 1024 |

**Comparação justa:** todos avaliados no mesmo subconjunto de teste
com amostras corretamente pareadas RGB+NIR.

**Baseline:** sempre prever a classe majoritária do treino.
Todos os modelos devem superar o baseline para ser considerados úteis.

---

## 12. Configuração YAML (`configs/`)

### `configs/base.yaml` (valores que valem para todos os ambientes)

```yaml
seed: 42
num_frames: 16
frame_height: 112
frame_width: 112
num_classes: 6
annotation_level: mid_level
annotation_split: split_0
camera_rgb: kinect_color
camera_ir: a_column_co_driver

class_map:
  sitting_still: 0
  manual_reach: 1
  reading: 2
  eating_drinking: 3
  screen_interaction: 4
  phone_use: 5

feature_extraction_batch_size: 2
feature_shard_size: 500
classifier_batch_size: 64
classifier_learning_rate: 0.001
weight_decay: 0.0001
epochs: 30
early_stopping_patience: 5
scheduler: cosine
```

### `configs/colab.yaml` (sobrescreve base.yaml no Colab)

```yaml
environment: colab
local_root: /content/multimodal_driver
drive_root: /content/drive/MyDrive/multimodal_driver
use_cuda: true
use_amp: true
resume_enabled: true
```

---

## 13. Infraestrutura no Google Colab

### Separação de responsabilidades

| Diretório | Finalidade | Acesso |
|-----------|-----------|--------|
| `/content/multimodal_driver` | Código em execução, features temporárias | Leitura/Escrita rápida |
| `Drive/Computadores/Meu laptop/3D CNN` | Dados originais (vídeos, anotações, código-fonte) | Somente leitura |
| `Drive/MyDrive/multimodal_driver` | Outputs persistentes (modelos, features, logs) | Leitura/Escrita |

### Por que duas pastas no Drive?

A seção `Computadores` do Google Drive (sincronizada pelo Google Drive for
Desktop) é **somente leitura** quando acessada pelo Colab. Não é possível
criar arquivos lá.

Por isso, todos os outputs (shards de features, checkpoints, logs) são
salvos no `MyDrive`, que é gravável.

### Tratamento de desconexão

O Colab pode desconectar a qualquer momento. A arquitetura foi projetada
para tolerância a falhas:

1. **Features:** o manifesto CSV registra cada amostra processada.
   Ao reconectar, o script verifica o manifesto e pula o que já foi feito.

2. **Treinamento:** `last_checkpoint.pth` é salvo ao final de cada época.
   Ao reconectar, o script carrega o checkpoint e continua da época seguinte.

3. **Shards:** cada shard é salvo e sincronizado com o Drive antes de
   avançar para o próximo grupo de amostras.

---

## 14. Reprodutibilidade

Semente definida para todos os geradores aleatórios no início de cada execução:

```python
import random, numpy as np, torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
```

Cada checkpoint armazena a semente usada, permitindo reproduzir exatamente
os mesmos resultados dado o mesmo hardware e dados.

---

## 15. Fluxo Completo do Sistema

```
DADOS BRUTOS (Drive)
kinect_color/ + a_column_co_driver/ + activities_3s/
    │
    ▼
METADADOS PROCESSADOS
train.csv / val.csv / test.csv
(5.402 / ~1.080 / ~1.620 amostras)
    │
    ├──────────────────────────────────────┐
    ▼                                      ▼
EXTRAÇÃO RGB                          EXTRAÇÃO NIR
R(2+1)D-18 (Kinetics-400)            R(2+1)D-18 (Kinetics-400)
→ vetores 512-dim                     → vetores 512-dim
→ shards rgb_*_shard_*.pt             → shards ir_*_shard_*.pt
    │                                      │
    └──────────────┬───────────────────────┘
                   ▼
           FUSÃO (opcional)
    cat(rgb_vec, ir_vec) → vetor 1024-dim
    → shards fusion_*_shard_*.pt
                   │
    ┌──────────────┼──────────────┐
    ▼              ▼              ▼
CLASSIF. RGB  CLASSIF. NIR  CLASSIF. FUSÃO
MLP (512→6)   MLP (512→6)   MLP (1024→6)
    │              │              │
    ▼              ▼              ▼
AVALIAÇÃO NO CONJUNTO DE TESTE
accuracy / precision / recall / F1 / confusion matrix
    │
    ▼
COMPARAÇÃO: RGB vs NIR vs Fusão vs Baseline
```
