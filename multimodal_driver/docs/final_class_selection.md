# Seleção Final de Classes — Aprovada

**Data de aprovação:** 2026-06-20  
**Proposta selecionada:** B — Maior relevância para monitoramento de distração  

---

## As 6 classes finais

| ID | Nome final | Rótulos originais agrupados | Segmentos totais | Risco |
|---|---|---|---|---|
| 0 | `sitting_still` | sitting_still | 2.797 | safe |
| 1 | `manual_reach` | fetching_an_object + placing_an_object | 1.444 | attention |
| 2 | `reading` | reading_magazine + reading_newspaper | 1.241 | distracted |
| 3 | `eating_drinking` | eating + drinking + opening_bottle + closing_bottle | 1.253 | attention |
| 4 | `screen_interaction` | using_multimedia_display + working_on_laptop | 866 | distracted |
| 5 | `phone_use` | interacting_with_phone + talking_on_phone | 830 | critical |
| **Total** | | | **8.431** | |

---

## Distribuição por divisão (split_0 oficial)

| Classe | Treino | Validação | Teste | Total |
|---|---|---|---|---|
| sitting_still | 1.810 | 280 | 707 | 2.797 |
| manual_reach | 960 | 214 | 270 | 1.444 |
| reading | 738 | 236 | 267 | 1.241 |
| eating_drinking | 738 | 204 | 311 | 1.253 |
| screen_interaction | 621 | 93 | 152 | 866 |
| phone_use | 535 | 127 | 168 | 830 |
| **Total** | **5.402** | **1.154** | **1.875** | **8.431** |

---

## Estrutura de código (a ser criada na Fase 2)

```python
CLASS_GROUPS = {
    "sitting_still":    ["sitting_still"],
    "manual_reach":     ["fetching_an_object", "placing_an_object"],
    "reading":          ["reading_magazine", "reading_newspaper"],
    "eating_drinking":  ["eating", "drinking", "opening_bottle", "closing_bottle"],
    "screen_interaction": ["using_multimedia_display", "working_on_laptop"],
    "phone_use":        ["interacting_with_phone", "talking_on_phone"],
}

CLASS_MAP = {
    "sitting_still":      0,
    "manual_reach":       1,
    "reading":            2,
    "eating_drinking":    3,
    "screen_interaction": 4,
    "phone_use":          5,
}

ORIGINAL_TO_FINAL_CLASS = {
    "sitting_still":            "sitting_still",
    "fetching_an_object":       "manual_reach",
    "placing_an_object":        "manual_reach",
    "reading_magazine":         "reading",
    "reading_newspaper":        "reading",
    "eating":                   "eating_drinking",
    "drinking":                 "eating_drinking",
    "opening_bottle":           "eating_drinking",
    "closing_bottle":           "eating_drinking",
    "using_multimedia_display": "screen_interaction",
    "working_on_laptop":        "screen_interaction",
    "interacting_with_phone":   "phone_use",
    "talking_on_phone":         "phone_use",
}
```

---

## Decisões documentadas

**Por que usar o split_0 oficial em vez de criar nova divisão:**  
O Drive&Act fornece divisões por participante prontas. Usar split_0 garante reprodutibilidade e facilita comparação com outros trabalhos na literatura que usam o mesmo dataset.

**Por que incluir opening_bottle e closing_bottle em eating_drinking:**  
Abrir e fechar a garrafa são ações que precedem e sucedem o ato de beber — fazem parte da mesma sequência comportamental. Separá-las criaria classes muito pequenas (119 e 98 segmentos) inviáveis para treinamento.

**Por que excluir opening_laptop e closing_laptop de screen_interaction:**  
Abrir e fechar o laptop são ações transitórias breves. Incluí-las em `screen_interaction` prejudicaria a pureza semântica da classe, que deve representar o uso ativo de uma tela.

**Por que 27 classes originais foram excluídas:**  
Volume insuficiente de segmentos (maioria com menos de 100 amostras), incompatibilidade semântica com as 6 classes selecionadas, ou contexto fora do monitoramento de atividades do motorista sentado.

**Desbalanceamento e mitigação:**  
`sitting_still` domina com 2.797 segmentos (33,2% do total). Será tratado com pesos de classe calculados exclusivamente no conjunto de treino durante o treinamento dos classificadores.
