# Reconhecimento de atividades de motoristas com redes 3D

Projeto de pesquisa que compara três formas de reconhecer o que um motorista está fazendo a partir de vídeos da cabine: só com a câmera comum (RGB), só com a câmera de infravermelho próximo (NIR) e com as duas juntas.

A pergunta é se juntar as duas câmeras melhora o reconhecimento, já que o infravermelho continua enxergando quando falta luz.

**Resposta curta:** a hipótese não se confirmou. A fusão acertou um pouco mais no total (80,3% contra 79,5%), mas ficou abaixo do RGB no F1 macro (0,736 contra 0,751), a métrica principal do projeto, porque piorou no uso do celular.

## Situação do projeto

| Parte | Situação |
|---|---|
| Seleção das classes e pareamento dos vídeos RGB e NIR | Feita |
| Código de extração, treino, avaliação e comparação | Feito |
| Treino e avaliação dos três experimentos | Feitos, com resultados abaixo |
| Aplicação experimental com o melhor modelo | Próxima etapa |

## Como funciona

```mermaid
flowchart LR
    A[Vídeo RGB] --> B["R(2+1)D-18 congelada"] --> C[512 valores]
    D[Vídeo NIR] --> E["R(2+1)D-18 congelada"] --> F[512 valores]
    C --> G[Classificador RGB]
    F --> H[Classificador NIR]
    C --> I[Junção: 1.024 valores]
    F --> I
    I --> J[Classificador de fusão]
```

1. De cada trecho de vídeo saem 16 quadros de 112 × 112 pixels.
2. A rede R(2+1)D-18, já treinada no Kinetics-400, resume o trecho em 512 valores. Os pesos dela não mudam.
3. Um classificador pequeno (MLP) aprende a atividade a partir desses valores. O mesmo desenho serve aos três experimentos, para a comparação ser justa.
4. A avaliação calcula acurácia, precisão, revocação e F1 por classe, com matriz de confusão. O modelo é escolhido pelo F1 macro na validação, que dá o mesmo peso a todas as classes.

## Resultados

Avaliação em 1.875 trechos de três participantes que não aparecem no treino:

| Experimento | Acurácia | F1 macro | F1 ponderado |
|---|---:|---:|---:|
| Referência: responder sempre a classe mais comum | 37,7% | 0,091 | 0,206 |
| NIR | 67,5% | 0,607 | 0,669 |
| RGB | 79,5% | **0,751** | **0,795** |
| Fusão RGB + NIR | **80,3%** | 0,736 | 0,792 |

![Gráfico de F1 por classe para RGB, NIR e fusão](resultados/f1_por_classe.png)

- **Onde a fusão ajudou:** leitura (0,87 para 0,90), pegar objetos (0,81 para 0,85) e, por pouco, ficar sentado (0,87 para 0,88).
- **Onde ela atrapalhou:** no uso do celular, o F1 caiu de 0,49 para 0,34. A fusão reconheceu só 24% desses trechos, contra 50% do RGB.
- **O celular é o ponto fraco dos três modelos.** É a classe mais crítica para a segurança e a que tem menos exemplos no treino. O erro mais comum é confundi-la com "sentado, sem outra atividade".

![Matrizes de confusão dos três modelos](resultados/matrizes_confusao.png)

### Limites desta avaliação

- A diferença de F1 entre fusão e RGB é pequena (0,015) e vem de um único treino por modelo, com três pessoas no teste. Não dá para afirmar que um é melhor que o outro em geral.
- O projeto não testou separadamente vídeos com pouca luz, justamente a condição em que o infravermelho deveria ajudar mais.
- A rede que extrai as características foi treinada com vídeos coloridos e não foi ajustada para o infravermelho, o que pode ter prejudicado o NIR.

Os números completos estão em [métricas globais](resultados/metricas_globais.csv) e [métricas por classe](resultados/metricas_por_classe.csv), e o andamento do treino, nas [curvas de treinamento](resultados/curvas_treinamento.png).

## Dados

O projeto usa o [Drive&Act](https://driveandact.com/), com a câmera `kinect_color` para RGB e a `a_column_co_driver` para NIR. Foram selecionados 8.431 trechos, todos com par nas duas câmeras, de 15 participantes.

| Classe | O que reúne | Treino | Validação | Teste | Total |
|---|---|---:|---:|---:|---:|
| `sitting_still` | Sentado, sem outra atividade | 1.810 | 280 | 707 | 2.797 |
| `manual_reach` | Pegar ou guardar um objeto | 960 | 214 | 270 | 1.444 |
| `eating_drinking` | Comer, beber, abrir ou fechar garrafa | 738 | 204 | 311 | 1.253 |
| `reading` | Ler revista ou jornal | 738 | 236 | 267 | 1.241 |
| `screen_interaction` | Usar a tela do carro ou um laptop | 621 | 93 | 152 | 866 |
| `phone_use` | Mexer no celular ou falar ao telefone | 535 | 127 | 168 | 830 |
| **Total** | | **5.402** | **1.154** | **1.875** | **8.431** |

- **Nenhum participante se repete** entre treino, validação e teste (10, 2 e 3 pessoas). Assim, o modelo é avaliado com gente que nunca viu. É a divisão oficial `split_0` do dataset.
- **As classes são desiguais**, então o treino usa pesos calculados só com os dados de treino.

O dataset pertence ao Fraunhofer IOSB e é liberado **somente para pesquisa**, por isso os vídeos e as anotações originais não estão neste repositório. Baixe no [site do Drive&Act](https://driveandact.com/), na seção de downloads:

- os vídeos das câmeras `kinect_color` e `a_column_co_driver`;
- as anotações de atividades (*Activities*), que devem ficar numa pasta chamada `activities_3s`.

## Estrutura

```txt
├─ resultados/             métricas e gráficos dos experimentos
└─ multimodal_driver/
   ├─ configs/             parâmetros de cada experimento
   ├─ data/processed/      lista de trechos de treino, validação e teste
   ├─ docs/                projeto de pesquisa, arquitetura e decisões
   ├─ notebooks/           passo a passo no Google Colab
   ├─ scripts/             as mesmas etapas pela linha de comando
   ├─ src/                 dados, modelos, extração, treino e avaliação
   └─ tests/               testes da leitura de vídeo e da extração
```

## Como rodar

O caminho principal é o Google Colab com GPU. Coloque no Google Drive as pastas `multimodal_driver`, `activities_3s`, `kinect_color` e `a_column_co_driver` e execute os notebooks em ordem:

| Notebook | O que faz |
|---|---|
| `00_configuracao_colab` | Prepara o ambiente e os caminhos |
| `02_preparacao_metadados` | Lê as anotações e forma os pares RGB e NIR |
| `03_extracao_rgb` | Extrai as características dos vídeos RGB |
| `04_extracao_infravermelho` | Extrai as características dos vídeos NIR |
| `05_treinamento_classificadores` | Treina os três classificadores |
| `06_avaliacao_comparativa` | Avalia e compara os três |

A extração é a parte demorada e pode ser retomada de onde parou.

Com o ambiente preparado, treino e avaliação também rodam por comando, dentro de `multimodal_driver`:

```bash
python scripts/train.py --mode fusion    # ou rgb, ou ir
python scripts/evaluate.py --mode all
```

## Documentação

- [Projeto de pesquisa](multimodal_driver/docs/projeto_pesquisa.md)
- [Arquitetura técnica](multimodal_driver/docs/arquitetura_tecnica.md)
- [Guia de conceitos e decisões](multimodal_driver/docs/guia_conceitos_e_decisoes.md)
- [Escolha das seis classes](multimodal_driver/docs/final_class_selection.md)

## Tecnologias

Python, PyTorch, torchvision, OpenCV, pandas, scikit-learn, Matplotlib e pytest.

## Referências

- MARTIN, M. et al. [Drive&Act: A Multi-Modal Dataset for Fine-Grained Driver Behavior Recognition in Autonomous Vehicles](https://openaccess.thecvf.com/content_ICCV_2019/papers/Martin_DriveAct_A_Multi-Modal_Dataset_for_Fine-Grained_Driver_Behavior_Recognition_in_ICCV_2019_paper.pdf). ICCV, 2019.
- TRAN, D. et al. A Closer Look at Spatiotemporal Convolutions for Action Recognition. CVPR, 2018.
