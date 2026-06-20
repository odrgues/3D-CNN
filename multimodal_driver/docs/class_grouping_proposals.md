# Propostas de Agrupamento de Classes

**Data:** 2026-06-20  
**Status:** Aguardando aprovação da usuária

---

## Contexto

O dataset Drive&Act possui **39 classes** de atividades no nível mid-level, com **10.333 segmentos** em cada modalidade (RGB e NIR).

O projeto utilizará exatamente **6 classes finais**.

A divisão oficial usada (split_0) é feita **por participante**:
- Treino: participantes 1, 2, 3, 4, 6, 7, 8, 9, 10, 12 → **6.642 segmentos**
- Validação: participantes 14, 15 → **1.430 segmentos**
- Teste: participantes 5, 11, 13 → **2.222 segmentos**

---

## Distribuição completa das 39 classes originais

| Classe original | Total | Train | Val | Test |
|---|---|---|---|---|
| sitting_still | 2797 | 1810 | 280 | 707 |
| eating | 877 | 493 | 149 | 235 |
| fetching_an_object | 756 | 497 | 111 | 148 |
| placing_an_object | 688 | 463 | 103 | 122 |
| reading_magazine | 661 | 424 | 122 | 115 |
| reading_newspaper | 580 | 314 | 114 | 152 |
| using_multimedia_display | 474 | 318 | 56 | 100 |
| interacting_with_phone | 471 | 323 | 65 | 83 |
| working_on_laptop | 392 | 303 | 37 | 52 |
| talking_on_phone | 359 | 212 | 62 | 85 |
| writing | 295 | 196 | 46 | 53 |
| pressing_automation_button | 272 | 177 | 35 | 60 |
| putting_on_jacket | 234 | 139 | 42 | 53 |
| fastening_seat_belt | 159 | 124 | 15 | 20 |
| drinking | 159 | 113 | 22 | 24 |
| taking_off_jacket | 138 | 82 | 27 | 29 |
| opening_bottle | 119 | 88 | 15 | 16 |
| looking_or_moving_around | 102 | 64 | 21 | 17 |
| closing_bottle | 98 | 76 | 10 | 12 |
| unfastening_seat_belt | 89 | 65 | 9 | 15 |
| putting_on_sunglasses | 74 | 52 | 11 | 11 |
| taking_off_sunglasses | 66 | 41 | 10 | 15 |
| preparing_food | 61 | 45 | 7 | 9 |
| opening_laptop | 56 | 41 | 5 | 10 |
| exiting_car | 43 | — | — | — |
| entering_car | 41 | — | — | — |
| closing_laptop | 40 | 29 | 5 | 6 |
| (demais classes raras) | <40 cada | — | — | — |

---

## Observações importantes antes das propostas

1. **sitting_still domina o dataset:** 27,1% de todos os segmentos. Qualquer proposta que inclua essa classe precisa usar pesos de classe durante o treinamento.

2. **Pareamento RGB-NIR é perfeito:** todos os 29 vídeos têm correspondência exata entre as duas modalidades.

3. **A divisão por participante já existe:** o Drive&Act fornece splits oficiais por participante (split_0, split_1, split_2). Isso garante que o modelo não veja os mesmos participantes no treino e no teste — exatamente o que queremos para uma avaliação justa.

4. **Recomendamos usar o split_0 oficial** em vez de criar uma nova divisão, pois é a divisão usada em outros trabalhos com esse dataset, facilitando comparações na literatura.

---

## Proposta A — Maior quantidade de dados

**Objetivo:** maximizar o número total de segmentos nas 6 classes.

| Classe final | Rótulos originais agrupados | Total | Train | Val | Test | Risco candidato |
|---|---|---|---|---|---|---|
| sitting_still | sitting_still | 2.797 | 1.810 | 280 | 707 | safe |
| object_interaction | fetching_an_object + placing_an_object | 1.444 | 960 | 214 | 270 | attention |
| reading | reading_magazine + reading_newspaper | 1.241 | 738 | 236 | 267 | distracted |
| eating_drinking | eating + drinking | 1.036 | 606 | 171 | 259 | attention |
| laptop_multimedia | working_on_laptop + using_multimedia_display + opening_laptop + closing_laptop | 962 | 676 | 111 | 175 | distracted |
| phone_interaction | interacting_with_phone + talking_on_phone | 830 | 535 | 127 | 168 | critical |
| **TOTAL** | | **8.310** | **5.325** | **1.139** | **1.846** | |

**Razão maior/menor classe:** 2.797 / 830 = **3,4×**

**Vantagens:**
- Maior volume total de dados
- Todos os grupos são semanticamente coerentes
- Cobre bem as atividades mais comuns no dataset

**Limitações:**
- `laptop_multimedia` mistura ações de transição (abrir/fechar laptop) com uso efetivo
- `sitting_still` é muito dominante (33,7% do total)
- `phone_interaction` é a menor classe (10,0%)

---

## Proposta B — Maior relevância para monitoramento de distração ⭐ RECOMENDADA

**Objetivo:** priorizar classes semanticamente relevantes para a segurança do motorista, agrupando por nível de risco.

| Classe final | Rótulos originais agrupados | Total | Train | Val | Test | Risco candidato |
|---|---|---|---|---|---|---|
| sitting_still | sitting_still | 2.797 | 1.810 | 280 | 707 | safe |
| manual_reach | fetching_an_object + placing_an_object | 1.444 | 960 | 214 | 270 | attention |
| reading | reading_magazine + reading_newspaper | 1.241 | 738 | 236 | 267 | distracted |
| eating_drinking | eating + drinking + opening_bottle + closing_bottle | 1.253 | 738 | 204 | 311 | attention |
| screen_interaction | using_multimedia_display + working_on_laptop | 866 | 621 | 93 | 152 | distracted |
| phone_use | interacting_with_phone + talking_on_phone | 830 | 535 | 127 | 168 | critical |
| **TOTAL** | | **8.431** | **5.402** | **1.154** | **1.875** | |

**Razão maior/menor classe:** 2.797 / 830 = **3,4×**

**Vantagens:**
- Maior total de segmentos entre as três propostas (8.431)
- Cada classe corresponde a um nível de risco claro → facilita análise no artigo
- `eating_drinking` inclui toda a sequência de uso da garrafa (abrir → beber → fechar) → mais coerente
- `screen_interaction` é semanticamente pura (só uso ativo de tela, sem transições)
- Alinhamento natural com análise de distraçao do motorista

**Limitações:**
- `screen_interaction` tem apenas 93 segmentos na validação — menor cobertura
- `phone_use` continua sendo a menor classe
- `sitting_still` continua dominando

---

## Proposta C — Melhor equilíbrio entre classes (sem sitting_still)

**Objetivo:** construir 6 classes com distribuição mais equilibrada, excluindo `sitting_still` para reduzir o desequilíbrio extremo.

| Classe final | Rótulos originais agrupados | Total | Train | Val | Test | Risco candidato |
|---|---|---|---|---|---|---|
| object_interaction | fetching_an_object + placing_an_object | 1.444 | 960 | 214 | 270 | attention |
| reading | reading_magazine + reading_newspaper | 1.241 | 738 | 236 | 267 | distracted |
| eating_drinking | eating + drinking | 1.036 | 606 | 171 | 259 | attention |
| misc_task | writing + pressing_automation_button + putting_on_jacket + taking_off_jacket | 939 | 596 | 154 | 189 | attention |
| screen_work | using_multimedia_display + working_on_laptop | 866 | 621 | 93 | 152 | distracted |
| phone_interaction | interacting_with_phone + talking_on_phone | 830 | 535 | 127 | 168 | critical |
| **TOTAL** | | **6.356** | **4.056** | **995** | **1.305** | |

**Razão maior/menor classe:** 1.444 / 830 = **1,7×** (muito mais equilibrado!)

**Vantagens:**
- Distribuição muito mais balanceada entre as classes
- Sem uma classe dominante — o modelo tem oportunidade igual de aprender todas as classes
- `screen_work` e `misc_task` são semanticamente coerentes dentro de cada grupo

**Limitações:**
- Total de segmentos menor (6.356 vs 8.310 e 8.431)
- Exclui `sitting_still` — o classificador não aprende a distinguir "motorista em repouso" das demais atividades
- `misc_task` agrupa atividades heterogêneas (escrever, pressionar botão, colocar/tirar jaqueta) — pode confundir o modelo visualmente
- Academicamente mais difícil de justificar a exclusão da classe mais comum

---

## Comparação entre as propostas

| Critério | Proposta A | Proposta B (⭐) | Proposta C |
|---|---|---|---|
| Total de segmentos | 8.310 | **8.431** | 6.356 |
| Inclui sitting_still | Sim | Sim | Não |
| Razão max/min | 3,4× | 3,4× | **1,7×** |
| Coerência semântica | Alta | **Muito alta** | Média |
| Relevância para segurança | Alta | **Muito alta** | Alta |
| Facilidade de publicação | Boa | **Ótima** | Boa |
| Clareza das classes | Alta | **Muito alta** | Média |

---

## Recomendação

**Proposta B** é a mais indicada porque:

1. Tem o maior número total de segmentos (8.431)
2. Cada classe tem uma interpretação clara de risco para o artigo
3. `eating_drinking` inclui toda a sequência completa (abrir garrafa → beber → fechar)
4. `screen_interaction` é semanticamente pura (somente uso ativo de tela)
5. Facilita a seção de análise de erros no artigo ("o modelo confundiu phone_use com screen_interaction?")

O desbalanceamento de `sitting_still` será tratado com **pesos de classe** durante o treinamento, calculados apenas no conjunto de treino.

---

## Aguardando decisão

Por favor, escolha uma das propostas (A, B ou C) ou proponha modificações antes de continuarmos.

Após a seleção, serão criados:
- `CLASS_MAP`
- `ORIGINAL_TO_FINAL_CLASS`
- `CLASS_GROUPS`
- `data/processed/metadata/all_samples.csv`
- Divisão treino/validação/teste

**NÃO iniciaremos a extração de características antes da aprovação da proposta de classes.**
