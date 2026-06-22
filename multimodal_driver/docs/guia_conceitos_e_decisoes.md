# Guia de Conceitos e Decisões do Projeto

**Para quem é este documento:** para quem está começando em IA e quer entender
não só o *que* o projeto faz, mas o *porquê* de cada escolha técnica.

---

## 1. O Problema que Estamos Resolvendo

Um motorista realiza diversas atividades enquanto dirige: olha para o celular,
come, lê, digita no computador. Muitas dessas atividades distraem e oferecem risco.

O objetivo do projeto é ensinar um computador a **assistir a um vídeo de câmera
interna do carro e identificar automaticamente o que o motorista está fazendo**.

Isso é chamado de **reconhecimento de atividades** (*activity recognition*).

---

## 2. Por que Usar Vídeo e Não Só Imagem?

Uma foto captura um instante. Mas "pegar o celular" é um movimento que acontece
ao longo do tempo — a mão se move, o braço levanta, os dedos tocam a tela.

**Vídeo = sequência de imagens ao longo do tempo.**

Um modelo que analisa vídeo consegue detectar esses padrões de movimento,
não apenas posições estáticas. Por isso, usamos vídeos e não fotos isoladas.

---

## 3. O Que são RGB e NIR?

### RGB
É o tipo de câmera comum, igual à do celular. Captura imagens coloridas com
três canais: **R**ed (vermelho), **G**reen (verde) e **B**lue (azul).

Funciona bem com luz. À noite ou em ambientes escuros, a imagem degrada.

### NIR (Near-Infrared — Infravermelho Próximo)
Câmera que enxerga luz infravermelha, invisível aos olhos humanos.
Funciona bem em condições de pouca luz, porque usa iluminadores infravermelhos.

**No Drive&Act**, a câmera NIR usada é a `a_column_co_driver`, posicionada
na coluna A do carro (entre parabrisa e porta do motorista).

> **Importante:** NIR não é câmera térmica. Câmera térmica detecta calor.
> NIR detecta luz infravermelha refletida — é como uma câmera normal, mas
> sensível a comprimentos de onda que o olho humano não vê.

### Por que usar as duas?
Cada modalidade tem pontos fortes diferentes:
- **RGB** tem cor e textura ricas — ótima para distinguir objetos
- **NIR** funciona em condições de pouca luz e não é afetada por reflexos do sol

Combinando as duas, o modelo pode ser mais robusto do que usando só uma.

---

## 4. O Que é o Dataset Drive&Act?

**Drive&Act** é um conjunto de dados acadêmico criado especificamente para
reconhecimento de atividades de motoristas. Contém:

- Vídeos de 15 participantes diferentes em um carro instrumentado
- Múltiplas câmeras (RGB, NIR, profundidade)
- Anotações de atividades com timestamps precisos

Cada atividade foi gravada e anotada manualmente: sabe-se exatamente em que
segundo começa e termina cada ação.

**Nível de anotação utilizado:** `mid_level` — ações semânticas como
"usando celular", "comendo", "lendo".

---

## 5. O Que é uma CNN?

**CNN** = *Convolutional Neural Network* (Rede Neural Convolucional).

É um tipo de rede neural especialmente boa para analisar imagens. Ela aprende
a detectar padrões visuais automaticamente — bordas, formas, texturas, objetos —
sem que o programador precise dizer explicitamente o que procurar.

### Como funciona?
Imagine uma série de filtros aplicados à imagem. Cada filtro detecta um padrão
diferente. As primeiras camadas detectam bordas simples. Camadas mais profundas
detectam formas complexas. As últimas camadas detectam objetos completos.

### Por que "Convolucional"?
A operação matemática central é a **convolução** — um filtro desliza sobre a
imagem e calcula o quanto cada região se parece com o padrão do filtro.

---

## 6. Por que 3D CNN?

Uma CNN comum (2D) analisa uma imagem: altura × largura.

Uma **3D CNN** analisa uma sequência de imagens: altura × largura × **tempo**.

A dimensão extra é o tempo — a rede consegue aprender padrões que se desenvolvem
ao longo de múltiplos quadros. Isso é essencial para reconhecer movimentos.

**Formato do dado de entrada:**
```
C × T × H × W
canais × quadros × altura × largura
  3   ×   16   ×  112   ×  112
```

- **C = 3:** três canais (RGB) ou NIR adaptado para 3 canais
- **T = 16:** 16 quadros selecionados do vídeo
- **H × W = 112 × 112:** tamanho padrão de cada quadro

---

## 7. O Que é a R(2+1)D-18?

É a arquitetura específica de 3D CNN que usamos. O nome significa:

- **R:** Residual (usa conexões residuais — técnica que ajuda a treinar redes profundas)
- **(2+1)D:** A convolução 3D é decomposta em duas etapas:
  - **2D:** primeiro analisa cada quadro separadamente (espaço)
  - **1D:** depois analisa como os quadros mudam ao longo do tempo
- **18:** tem 18 camadas de profundidade

### Por que decompor 3D em (2+1)D?

Uma convolução 3D completa (espaço + tempo ao mesmo tempo) é muito cara
computacionalmente. Separar em 2D + 1D dá resultados similares com muito
menos custo, e adiciona uma não-linearidade extra entre as duas etapas
que melhora o aprendizado.

---

## 8. O Que é Transfer Learning (Transferência de Aprendizado)?

Treinar uma rede neural do zero exige:
- Milhões de exemplos
- Semanas de processamento em GPUs potentes
- Muito dinheiro

**Transfer learning** é uma alternativa: em vez de começar do zero, usamos
uma rede que **já foi treinada** em outro conjunto de dados grande.

### Kinetics-400
O Kinetics-400 é um dataset com 400 classes de atividades humanas em vídeo
(dançar, nadar, cozinhar, etc.) e centenas de milhares de vídeos.

A R(2+1)D-18 que usamos foi **pré-treinada no Kinetics-400**. Isso significa
que ela já aprendeu a reconhecer padrões de movimento humano em geral.

Mesmo que "dirigindo com celular na mão" não esteja no Kinetics-400, os
padrões que a rede aprendeu — movimentos de mãos, postura corporal, interação
com objetos — são úteis para o nosso problema.

### Como funciona no nosso projeto?
1. Carregamos a R(2+1)D-18 com os pesos do Kinetics-400
2. Removemos a última camada (que classificava 400 categorias do Kinetics)
3. Usamos o restante da rede como **extrator de características**
4. Mantemos todos os pesos **congelados** (não alteramos durante o treino)

---

## 9. O Que é um Vetor de Características?

Quando um vídeo passa pela R(2+1)D-18 (sem a última camada), a rede
produz um **vetor de 512 números**.

Esse vetor é uma **representação compacta** do conteúdo do vídeo — uma
descrição numérica que captura os padrões espaço-temporais mais relevantes.

**Analogia:** imagine que você resume um livro em 512 palavras-chave.
Não é o livro inteiro, mas captura o essencial. O vetor de características
faz isso com o vídeo.

### Por que armazenar os vetores em vez de processar os vídeos a cada treino?

Sem armazenamento:
```
Época 1: vídeo → R(2+1)D-18 → vetor → classificador
Época 2: vídeo → R(2+1)D-18 → vetor → classificador  ← processa tudo de novo
...
Época 30: vídeo → R(2+1)D-18 → vetor → classificador ← e de novo
```

Com armazenamento:
```
Uma vez: vídeo → R(2+1)D-18 → vetor → salvo em disco

Época 1: vetor (do disco) → classificador
Época 2: vetor (do disco) → classificador  ← muito mais rápido
...
Época 30: vetor (do disco) → classificador
```

Como o backbone está congelado (não muda), o vetor que ele produz para
um vídeo é sempre o mesmo. Processamos os vídeos uma única vez e
reutilizamos os vetores em todas as épocas de treinamento.

**Resultado:** a extração leva ~15 horas. O treinamento do classificador
com os vetores salvos leva menos de 30 minutos.

---

## 10. O Que é o Classificador?

O classificador é uma rede pequena que recebe o vetor de 512 números e
decide qual das 6 classes corresponde àquele vídeo.

### Arquitetura usada (MLP — Multilayer Perceptron):

```
Entrada: vetor de 512 números
    ↓
Normalização L2 (divide pelo comprimento do vetor)
    ↓
LayerNorm (normaliza a escala dos valores)
    ↓
Camada Linear (512 → 256)
    ↓
ReLU (ativa apenas valores positivos — adiciona não-linearidade)
    ↓
Dropout 30% (desliga neurônios aleatoriamente durante treino — evita decorar)
    ↓
Camada Linear (256 → 6)
    ↓
Saída: 6 números (um por classe)
```

O número maior entre os 6 indica a classe prevista.

### Por que Normalização L2?

Vetores com magnitudes muito diferentes dificultam o aprendizado do
classificador. A L2 norm coloca todos no mesmo comprimento unitário,
tornando a comparação mais justa.

### Por que Dropout?

Durante o treino, o dropout desliga 30% dos neurônios aleatoriamente a
cada passo. Isso força a rede a aprender representações redundantes —
ela não pode depender de nenhum neurônio específico. Resultado: generaliza
melhor para dados novos.

### Por que não usar Softmax antes da loss?

O `CrossEntropyLoss` do PyTorch já aplica softmax internamente.
Aplicar antes resultaria em softmax duplo e valores incorretos da loss.

---

## 11. O Que é a Fusão Multimodal?

Temos dois vetores de características para cada amostra:
- **Vetor RGB:** 512 números do vídeo colorido
- **Vetor NIR:** 512 números do vídeo infravermelho

A **fusão por concatenação** simplesmente junta os dois:
```
[vetor RGB de 512 números] + [vetor NIR de 512 números]
= vetor de fusão com 1024 números
```

Esse vetor de 1024 números vai para o classificador de fusão.

### Por que concatenação e não soma ou média?

A concatenação preserva toda a informação de cada modalidade
separadamente. O classificador aprende a usar cada parte de forma
independente — pode dar mais peso ao RGB em certas situações e
mais ao NIR em outras.

### Os três experimentos:
1. **RGB apenas** → vetor 512 → classificador RGB
2. **NIR apenas** → vetor 512 → classificador NIR
3. **Fusão** → vetor 1024 → classificador de fusão

---

## 12. As Seis Classes do Projeto

| Classe | Rótulos originais agrupados |
|--------|---------------------------|
| `sitting_still` | sitting_still |
| `manual_reach` | fetching_an_object, placing_an_object |
| `reading` | reading_magazine, reading_newspaper |
| `eating_drinking` | eating, drinking, opening_bottle, closing_bottle |
| `screen_interaction` | using_multimedia_display, working_on_laptop |
| `phone_use` | interacting_with_phone, talking_on_phone |

### Por que exatamente 6 classes?

É um equilíbrio entre:
- **Diversidade:** classes semanticamente distintas e visualmente diferenciáveis
- **Dados suficientes:** cada classe precisa de amostras nas duas modalidades
- **Relevância:** foco em atividades relevantes para monitoramento de motoristas

### Por que agrupar rótulos originais?

O Drive&Act tem dezenas de rótulos muito específicos (`opening_bottle`,
`closing_bottle`). Muitos têm poucas amostras. Agrupar ações semelhantes
cria classes com mais dados e sentido semântico para o objetivo do projeto.

**Regra seguida:** só foram agrupados rótulos com compatibilidade semântica,
visual, temporal e de risco equivalente.

---

## 13. Como os Dados foram Divididos?

**Divisão por participante (split_0 oficial do Drive&Act):**

| Split | Participantes | Proporção |
|-------|--------------|-----------|
| Treino | vp1,2,3,4,6,7,8,9,10,12 | ~64% |
| Validação | vp14, vp15 | ~14% |
| Teste | vp5, vp11, vp13 | ~22% |

### Por que dividir por participante?

Se dividíssemos aleatoriamente, um vídeo do vp1 poderia estar no treino
e outro vídeo do vp1 no teste. O modelo poderia aprender a reconhecer
as *peculiaridades* daquele participante (jeito de sentar, roupa, etc.)
em vez de aprender as atividades em geral.

Dividir por participante garante que o modelo nunca viu nenhum vídeo
da pessoa testada. Isso avalia a capacidade de generalização real.

---

## 14. O Que é uma Época de Treinamento?

O treino acontece em **épocas**. Em cada época:

1. O modelo processa todos os exemplos de treino em lotes (batches)
2. Para cada lote, calcula o erro (loss)
3. Ajusta os pesos do classificador para diminuir o erro
4. No final da época, avalia no conjunto de validação

O processo se repete por até 30 épocas (ou para antes com early stopping).

### O que é Early Stopping?

Se a métrica de validação não melhora por 5 épocas consecutivas,
o treino para. Isso evita que o modelo continue treinando sem ganho
real e previne overfitting.

---

## 15. O Que são as Métricas de Avaliação?

### Acurácia
Porcentagem de previsões corretas.
```
Acurácia = acertos / total
```
Problema: se 90% dos dados são de uma classe, o modelo pode prever
sempre aquela classe e ter 90% de acurácia sem aprender nada.

### Precisão (Precision)
Das vezes que o modelo disse "é classe X", quantas vezes estava certo?

### Revocação (Recall)
Das amostras que realmente são classe X, quantas o modelo encontrou?

### F1-Score
Média harmônica entre precisão e revocação. É a métrica principal
do projeto porque equilibra os dois aspectos e lida melhor com
classes desbalanceadas.

```
F1 = 2 × (Precisão × Revocação) / (Precisão + Revocação)
```

### F1 Macro
Média do F1 de cada classe, tratando todas igualmente.
Usamos F1 macro para não favorecer classes com mais amostras.

### Matriz de Confusão
Tabela que mostra, para cada classe real, o que o modelo previu.
Revela quais classes estão sendo confundidas entre si.

---

## 16. O Que é AdamW?

É o algoritmo de otimização que ajusta os pesos do classificador
durante o treino. AdamW é uma variante do Adam (muito popular em
deep learning) com uma correção para regularização de pesos que
melhora a generalização.

**Alternativa que não usamos:** SGD. O AdamW converge mais rapidamente
e exige menos ajuste fino do learning rate.

---

## 17. O Que é o Scheduler Cosseno?

O learning rate (taxa de aprendizado) controla o tamanho dos ajustes
em cada passo. Um lr muito alto causa instabilidade; muito baixo é lento.

O **scheduler cosseno** reduz o lr seguindo uma curva de cosseno:
começa alto, diminui suavemente até quase zero no final do treino.

Isso permite aprender rápido no início e fazer ajustes finos no final.

---

## 18. Resumo Visual do Pipeline Completo

```
VÍDEO RGB                              VÍDEO NIR
    │                                      │
    ▼                                      ▼
Selecionar 16 quadros              Selecionar 16 quadros
(uniformemente distribuídos)       (mesmo intervalo temporal)
    │                                      │
    ▼                                      ▼
Redimensionar para 112×112         Redimensionar para 112×112
Normalizar pixels                  Normalizar pixels
    │                                      │
    ▼                                      ▼
Tensor: (3, 16, 112, 112)          Tensor: (3, 16, 112, 112)
    │                                      │
    ▼                                      ▼
R(2+1)D-18 (congelada)            R(2+1)D-18 (congelada)
Pesos: Kinetics-400                Pesos: Kinetics-400
    │                                      │
    ▼                                      ▼
Vetor RGB: 512 números             Vetor NIR: 512 números
    │          │                            │          │
    │          ▼                            │          ▼
    │    Classificador RGB            Classificador NIR
    │          │                            │
    │          ▼                            ▼
    │     6 classes                    6 classes
    │
    └──────────┬────────────────────────────┘
               ▼
    Concatenação: 1024 números
               │
               ▼
       Classificador Fusão
               │
               ▼
           6 classes
```

---

## 19. Decisões Técnicas e Justificativas

| Decisão | Alternativa descartada | Motivo da escolha |
|---------|----------------------|-------------------|
| Backbone congelado | Fine-tuning completo | Menos dados disponíveis; risco de overfitting; muito mais rápido |
| 16 quadros por clipe | Clipe completo | Memória da GPU; R(2+1)D-18 foi treinada com 16 quadros |
| Amostragem uniforme | Primeiros 16 frames | Captura toda a duração da ação |
| Concatenação para fusão | Soma, média | Preserva toda a informação de cada modalidade |
| Divisão por participante | Divisão aleatória | Avalia generalização real para pessoas desconhecidas |
| F1 macro como métrica principal | Acurácia | Robusto ao desbalanceamento entre classes |
| AdamW | SGD | Convergência mais rápida e estável |
| Scheduler cosseno | Taxa fixa | Aprendizado estável e ajuste fino no final |
| Pesos de classe no treino | Sem pesos | Compensa classes com menos amostras |
| L2 norm antes do classificador | Sem normalização | Vetores na mesma escala facilitam o aprendizado |

---

## 20. Limitações Conhecidas do Projeto

- **Backbone pré-treinado em Kinetics-400:** as atividades do Kinetics são filmadas
  de terceira pessoa, em ambientes variados. As atividades de motoristas são filmadas
  de dentro do carro, ângulo diferente. Pode haver gap de domínio.

- **Apenas 2 participantes na validação:** a estimativa de desempenho tem alta
  variância — 2 pessoas podem não representar bem a diversidade real.

- **Backbone congelado:** o fine-tuning poderia adaptar as features ao domínio
  do carro e provavelmente melhoraria os resultados. Está previsto como experimento futuro.

- **Stats de normalização do Kinetics-400 aplicadas ao NIR:** o NIR tem distribuição
  de pixels diferente do RGB. Usar as mesmas stats é uma aproximação. Correto seria
  calcular as stats reais do NIR.

- **Câmeras em posições diferentes:** RGB (`kinect_color`) e NIR (`a_column_co_driver`)
  não estão no mesmo lugar. A fusão combina perspectivas diferentes, não a mesma cena
  capturada por duas câmeras idênticas.
