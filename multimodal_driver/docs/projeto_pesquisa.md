# PROJETO DE PESQUISA
## Sistema Multimodal de Reconhecimento de Atividades de Motoristas em Vídeos RGB e Infravermelho Utilizando Redes Neurais Convolucionais 3D

---

## 1. INTRODUÇÃO

Acidentes de trânsito constituem um grave problema de saúde pública mundial. De acordo com a Organização Mundial da Saúde (OMS), aproximadamente 1,19 milhão de pessoas morrem anualmente em decorrência de colisões viárias, o que os torna a principal causa de morte entre jovens de 5 a 29 anos em nível global (OMS, 2023). No Brasil, a dimensão do problema é igualmente preocupante: o país figura entre os países das Américas com maior mortalidade viária per capita, com o comportamento humano do condutor identificado como fator primário ou contributivo na esmagadora maioria dos sinistros registrados (ONSV, 2025).

Entre os comportamentos de risco, destacam-se a distração visual e cognitiva ao volante — incluindo o uso de dispositivos móveis, a leitura, o consumo de alimentos e a manipulação de objetos —, bem como a fadiga, os micro-sonos e a sonolência, especialmente críticos em motoristas profissionais de longa distância. Esses fatores, individualmente ou combinados, comprometem o tempo de reação, a percepção do ambiente e a capacidade decisória do condutor, aumentando substancialmente o risco de colisão.

Nesse contexto, sistemas inteligentes de monitoramento do motorista (Driver Monitoring Systems, DMS) surgem como estratégia tecnológica promissora para a prevenção de acidentes. Ao identificar automaticamente as atividades realizadas pelo condutor em tempo real, esses sistemas podem emitir alertas preventivos antes que um comportamento de risco resulte em colisão. Com o avanço do aprendizado profundo e a disponibilização de datasets específicos para essa aplicação, tornou-se possível construir modelos com alto grau de acurácia a partir de câmeras instaladas no interior da cabine.

O presente projeto propõe o desenvolvimento e a avaliação de um sistema multimodal de reconhecimento de atividades de motoristas utilizando vídeos capturados em duas modalidades complementares: RGB (espectro visível) e infravermelho próximo (NIR — Near-InfraRed). A solução baseia-se na arquitetura R(2+1)D-18 (TRAN et al., 2018), uma rede neural convolucional tridimensional especializada na extração de características espaço-temporais de sequências de vídeo, pré-treinada no dataset Kinetics-400. A combinação das duas modalidades visa superar as limitações individuais de cada câmera — o RGB perde qualidade em condições de baixa luminosidade, ao passo que o infravermelho próximo mantém a captura nítida do ambiente, independentemente das condições de iluminação (MARTIN et al., 2019).

As contribuições científicas deste trabalho são: (i) uma avaliação controlada e equitativa da fusão intermediária de características RGB e NIR usando backbone R(2+1)D-18 congelado no Drive&Act, com todos os experimentos conduzidos sobre o mesmo subconjunto de teste pareado; (ii) a análise por classe da contribuição específica de cada modalidade, identificando quais atividades se beneficiam predominantemente do RGB, do NIR ou da combinação; e (iii) um pipeline reproduzível, documentado e executável em ambiente de computação acessível (Google Colab), com metodologia detalhada que possibilita comparação direta com trabalhos futuros.

O estudo utiliza como base de dados o Drive&Act (MARTIN et al., 2019), referência internacional para pesquisa de reconhecimento de atividades de motoristas, contendo mais de doze horas de vídeo multimodal com 83 categorias de atividades anotadas em três níveis hierárquicos de granularidade. O projeto é estruturado em duas etapas. Na primeira, concentrada no primeiro semestre de 2026, são desenvolvidos, treinados e avaliados os modelos individuais (RGB e NIR) e o modelo de fusão, com análise comparativa rigorosa entre as três abordagens. Na segunda etapa, prevista para o segundo semestre de 2026, o modelo de melhor desempenho será integrado a uma aplicação experimental, aproximando a solução do uso prático em monitoramento de frotas veiculares.

---

## 2. PROBLEMA DE PESQUISA

Como a fusão intermediária de características espaço-temporais extraídas de vídeos RGB e infravermelhos próximos, por meio de redes neurais convolucionais 3D R(2+1)D-18 pré-treinadas no Kinetics-400, contribui para a classificação de atividades de motoristas em comparação com a utilização de cada modalidade de forma isolada?

---

## 3. HIPÓTESE

A combinação das modalidades RGB e infravermelho próximo (NIR), por meio da fusão intermediária de vetores de características espaço-temporais extraídos por redes R(2+1)D-18 pré-treinadas, apresenta desempenho superior — medido pelo F1-score macro sobre o conjunto de teste — ao das abordagens unimodais (apenas RGB e apenas NIR) na classificação de seis classes de atividades de motoristas selecionadas do dataset Drive&Act, especialmente em condições de variação de iluminação na cabine veicular, nas quais o espectro visível apresenta degradação.

---

## 4. OBJETIVOS

### 4.1 Objetivo Geral

Desenvolver e avaliar um sistema multimodal de reconhecimento de atividades de motoristas baseado na extração de características espaço-temporais de vídeos RGB e infravermelhos próximos por redes neurais convolucionais 3D R(2+1)D-18 pré-treinadas, comparando o desempenho da fusão multimodal ao das abordagens unimodais em um protocolo experimental controlado e reproduzível.

### 4.2 Objetivos Específicos

a) Analisar a estrutura de anotações, a distribuição de classes e a disponibilidade de pares RGB–NIR no dataset Drive&Act, selecionando exatamente seis classes de atividades com representação adequada nas duas modalidades;

b) Implementar um pipeline de pareamento temporal entre os vídeos RGB e NIR, garantindo a correspondência por participante, sequência e intervalo anotado, com rastreabilidade de amostras inválidas;

c) Construir pipelines independentes de pré-processamento e extração de características para as modalidades RGB e NIR, utilizando duas instâncias independentes da arquitetura R(2+1)D-18 com pesos pré-treinados no Kinetics-400, uma para cada modalidade, mantidas com backbone congelado;

d) Treinar e avaliar quatro experimentos comparáveis: baseline da classe majoritária, classificador RGB, classificador NIR e classificador de fusão RGB + NIR, todos sobre a mesma divisão de dados e o mesmo subconjunto de teste pareado;

e) Calcular e analisar métricas padronizadas de avaliação — acurácia, precisão, revocação e F1-score (macro e ponderado), por classe, e matrizes de confusão — para cada experimento;

f) Identificar quais classes se beneficiam predominantemente do vídeo RGB, do vídeo NIR ou da combinação das modalidades, por meio de análise de erros e comparação de predições entre experimentos;

g) Implementar um módulo de inferência com três modos operacionais (RGB, NIR e fusão) e uma simulação de análise por janelas consecutivas sobre vídeos contínuos;

h) Como trabalho subsequente, integrar o modelo treinado a uma aplicação experimental no segundo semestre de 2026, com capacidade de processar fluxos de vídeo e exibir a atividade prevista com indicador de risco.

---

## 5. JUSTIFICATIVA

### 5.1 Relevância para a Segurança Viária

Os acidentes de trânsito impõem custos imensuráveis em vidas humanas, incapacidades permanentes e perdas econômicas. A OMS estima que, sem intervenções eficazes, a mortalidade no trânsito pode crescer nos próximos anos em países de renda média e baixa, onde a motorização avança mais rapidamente do que a infraestrutura e os marcos regulatórios de segurança (OMS, 2023). O Plano Global para a Década de Ação pela Segurança no Trânsito (2021–2030), adotado pela ONU, estabelece a meta de redução de 50% no número de mortes e lesões graves até 2030.

No Brasil, o contexto é agravado pelo volume expressivo de frotas comerciais de transporte de passageiros e cargas, pela extensão da malha rodoviária e pelas jornadas prolongadas de motoristas profissionais. O Observatório Nacional de Segurança Viária registra que a fadiga e a distração ao volante são fatores recorrentes em sinistros graves envolvendo transportes de cargas e passageiros, categorias nas quais a adoção de câmeras embarcadas com DMS tem avançado no mercado nacional (ONSV, 2025). Dados de operadoras que implementaram câmeras inteligentes com inteligência artificial em suas frotas relatam reduções verificadas de até 15% no número de sinistros após a adoção da tecnologia.¹

### 5.2 Relevância Científica

Do ponto de vista da pesquisa, o reconhecimento de atividades em vídeos (Human Activity Recognition, HAR) é uma área em rápida evolução, com publicações crescentes aplicadas ao monitoramento do motorista. Revisões sistemáticas recentes mapeiam o domínio das redes convolucionais profundas (CNN, 3D-CNN), recorrentes (RNN/LSTM) e de atenção (Transformer) nessa área, evidenciando a tendência de combinar modalidades complementares para ganhar robustez (HE et al., 2026). Contudo, permanecem lacunas na literatura quanto ao impacto quantitativo da fusão intermediária de características RGB e NIR em abordagens baseadas em redes 3D pré-treinadas, especialmente quando o backbone é utilizado como extrator congelado — uma estratégia computacionalmente mais acessível que o fine-tuning completo.

O presente projeto contribui para preencher essa lacuna ao comparar sistematicamente três experimentos (RGB, NIR e fusão) sobre o mesmo subconjunto de dados, com o mesmo protocolo experimental, possibilitando uma análise direta da contribuição de cada modalidade.

### 5.3 Relevância Tecnológica e Aplicada

A estratégia de transferência de aprendizado adotada — usar a R(2+1)D-18 pré-treinada como extratora de características congeladas e treinar apenas classificadores leves sobre os vetores resultantes — reduz substancialmente o custo computacional e de tempo de treinamento. Essa escolha torna o projeto viável em ambientes de computação na nuvem de custo acessível (Google Colab), sem comprometer a qualidade das representações espaço-temporais aprendidas.

A integração futura do modelo a uma aplicação experimental representa um passo concreto em direção ao desenvolvimento de soluções de DMS com tecnologia nacional, abertas, documentadas e com potencial de adaptação para diferentes tipos de frotas e câmeras embarcadas disponíveis no mercado brasileiro.

---

## 6. REFERENCIAL TEÓRICO

### 6.1 Segurança Viária e o Fator Humano

A segurança no trânsito é reconhecida como uma das maiores prioridades globais de saúde pública. A OMS estima que cerca de 1,19 milhão de pessoas morram anualmente por acidentes de trânsito, com a maioria das vítimas fatais concentrada em países de renda baixa e média (OMS, 2023). Estudos epidemiológicos indicam que entre 90% e 94% dos acidentes graves têm o erro humano como causa primária ou fator contributivo, o que coloca o comportamento do motorista no centro das estratégias de prevenção.

Entre os comportamentos de risco mais documentados, a distração ao volante ocupa lugar de destaque. A distração pode ser classificada em três categorias principais: (a) distração visual — o olhar do motorista desvia-se da via; (b) distração manual — as mãos deixam o volante para interagir com objetos; e (c) distração cognitiva — a atenção mental é redirecionada para tarefas mentais alheias à condução. Muitas atividades secundárias, como o uso de smartphones, combinam os três tipos de distração simultaneamente, o que as torna especialmente perigosas (HE et al., 2026).

A fadiga ao volante é outro fator crítico, especialmente em motoristas profissionais de transporte de longa distância. A sonolência reduz o tempo de reação, compromete a percepção de perigos e pode resultar em micro-sonos de duração superior à janela de segurança em velocidades de rodovias. A detecção precoce de sinais comportamentais de fadiga — como fechamento de pálpebras (índice PERCLOS), bocejos e desvios de cabeça — por sistemas automatizados pode fornecer alertas com tempo suficiente para a adoção de medidas preventivas.

No Brasil, o contexto regulatório evolui gradualmente: resoluções do CONTRAN estabelecem exigências de tacógrafos e rastreadores para transportes de cargas e passageiros, e o mercado de câmeras embarcadas com DMS cresce de forma contínua, impulsionado pelos ganhos verificados em segurança e pelos incentivos de seguradoras (ONSV, 2025).

### 6.2 Sistemas de Monitoramento do Motorista (DMS)

Os Driver Monitoring Systems (DMS) são sistemas eletrônicos embarcados cuja função é monitorar o estado comportamental e atencional do condutor de forma contínua e não intrusiva, detectando condições de risco e emitindo alertas em tempo real. As primeiras gerações de DMS baseavam-se em sensores de pressão, acelerômetros e câmeras infravermelhas dedicadas ao rastreamento ocular e da posição da cabeça. A evolução do aprendizado profundo ampliou substancialmente as capacidades desses sistemas, que passaram a reconhecer atividades secundárias completas, não apenas estados faciais isolados (MARTIN et al., 2019).

Os DMS modernos combinam câmeras RGB e infravermelhas com redes neurais convolucionais para a detecção de distração, fadiga, uso de celular, consumo de alimentos, leitura e interação com dispositivos eletrônicos. No contexto de veículos autônomos, os DMS ganham importância adicional: durante a condução automatizada, o motorista pode realizar outras tarefas com permissão do sistema, mas deve estar pronto para retomar o controle quando necessário — o que exige o monitoramento contínuo do nível de engajamento do condutor com a tarefa de direção (MARTIN et al., 2019; PENG et al., 2022).

Regulamentações recentes da União Europeia, como a Regulamentação UN 167 e os protocolos NCAP 2026, tornaram obrigatória a presença de DMS em novos veículos, consolidando essas tecnologias como componentes essenciais de segurança veicular. No contexto de transporte de frota no Brasil, câmeras embarcadas com DMS comerciais já reportam resultados concretos em redução de sinistros após implementação em veículos comerciais.¹

### 6.3 Reconhecimento de Atividades em Vídeos com Redes Neurais Convolucionais

O reconhecimento de atividades humanas em vídeos (HAR) é um problema central em visão computacional, com aplicações em vigilância, saúde, esportes, robótica e automação veicular. O avanço das redes neurais convolucionais profundas (CNN) transformou o estado da arte, especialmente após a disponibilização de grandes datasets de vídeo como o Kinetics (DeepMind), o Sports-1M e o UCF-101.

As redes 2D-CNN clássicas, quando aplicadas a frames individuais, ignoram as relações temporais entre quadros consecutivos — dimensão essencial para distinguir atividades com aparência similar em um único instante. Abordagens two-stream, que combinam um fluxo de aparência (frames RGB) e um fluxo de movimento (fluxo óptico), mitigam parcialmente essa limitação, mas exigem custo computacional adicional para o cálculo do fluxo. As redes 3D-CNN tratam o vídeo como um volume tridimensional (altura × largura × tempo) e aplicam filtros convolucionais que capturam simultaneamente padrões espaciais e temporais, integrando a dimensão do movimento à arquitetura sem etapa computacional separada (TRAN et al., 2015). A superioridade das redes 3D sobre abordagens frame-a-frame em tarefas com forte componente temporal foi documentada empiricamente em benchmarks de domínio cruzado como UCF-101 e HMDB51 (TRAN et al., 2018).

No contexto específico de reconhecimento de distração ao volante, He et al. (2026) consolidam as redes CNN, RNN/LSTM, Transformer e GNN como arquiteturas dominantes na área, com as abordagens multimodais apresentando vantagens consistentes sobre as unimodais em diferentes configurações experimentais (HE et al., 2026).

Jegham et al. (2021) propuseram um modelo baseado em atenção espacial suave que combina vídeos RGB e de profundidade para reconhecimento de ações do motorista, demonstrando que a modalidade de profundidade pode orientar a atenção sobre os quadros RGB e reduzir interferências do ambiente — evidência da complementaridade entre modalidades visuais capturadas no interior de veículos (JEGHAM et al., 2021). Peng et al. (2022) introduziram o TransDARC, baseado em Video Swin Transformer com calibração de espaço latente, avaliado no Drive&Act para reconhecimento de atividades e também investigando generalização entre diferentes sensores e modalidades (PENG et al., 2022). Em 2024, Lin et al. propuseram uma abordagem de Dual Feature Shift para reconhecimento multimodal no interior da cabine do veículo, avaliada no Drive&Act com combinações de RGB, infravermelho e profundidade. Os autores observaram que as entradas multimodais, em geral, superaram as unimodais; contudo, o ganho específico da combinação RGB e infravermelho mostrou-se limitado, possivelmente em razão da semelhança entre as representações visuais das duas modalidades em condições de laboratório — observação que reforça a importância de quantificar experimentalmente essa contribuição em vez de pressupô-la (LIN et al., 2024). Wang et al. (2024b) propuseram o MultiFuser, um Transformer de fusão que integra relações entre modalidades para o Drive&Act e compara diretamente a fusão antecipada, intermediária e tardia. Wang et al. (2024a) introduziram o CM2-Net, que investiga aprendizado contínuo entre modalidades — incluindo infravermelho e profundidade — por mapeamento entre espaços de características no Drive&Act, com objetivo principal de adaptar progressivamente o modelo a novas modalidades.

**Posicionamento deste trabalho em relação à literatura.** Os trabalhos citados demonstram os benefícios das abordagens multimodais, mas a maioria emprega fine-tuning completo do backbone (PENG et al., 2022; WANG et al., 2024a), o que exige recursos computacionais consideráveis e limita a reprodutibilidade independente. Adicionalmente, comparações entre modalidades são frequentemente realizadas com divisões de dados ou subconjuntos distintos para cada experimento, dificultando a atribuição isolada da contribuição de cada modalidade. O presente projeto preenche esta lacuna ao conduzir os quatro experimentos (baseline, RGB, NIR e fusão) sobre exatamente o mesmo subconjunto de teste pareado, com backbone congelado, tornando os ganhos atribuíveis exclusivamente à modalidade e não a diferenças de configuração experimental.

**Tabela 1 — Comparação com trabalhos relacionados no dataset Drive&Act.**

| Trabalho | Ano | Modalidades | Estratégia de backbone | Fusão | Divisão unificada por experimento |
|---|---|---|---|---|---|
| Martin et al. | 2019 | RGB, NIR, Depth, Skeleton | CNN baseline, sem pré-treinamento | Sem fusão profunda | — |
| Jegham et al. | 2021 | RGB + Depth | CNN com atenção espacial, fine-tuning | Intermediária (atenção) | Não se aplica |
| TransDARC | 2022 | RGB | Video Swin Transformer, fine-tuning | Unimodal | Não se aplica |
| Wang et al. | 2023 | RGB | CNN multi-escala, fine-tuning | Unimodal | Não se aplica |
| Lin et al. | 2024 | RGB + NIR + Depth | CNN com Dual Feature Shift, fine-tuning | Intermediária | Não especificado |
| CM2-Net | 2024 | RGB + NIR | CNN contínuo, fine-tuning | Mapeamento entre modalidades | Não especificado |
| MultiFuser | 2024 | Múltiplas | Transformer de fusão, fine-tuning | Intermediária | Não especificado |
| **Este trabalho** | **2026** | **RGB + NIR** | **R(2+1)D-18 congelado** | **Intermediária por concatenação** | **Sim — mesmo subconjunto pareado** |

### 6.4 A Arquitetura R(2+1)D e o Aprendizado por Transferência

A arquitetura R(2+1)D foi proposta por Tran et al. (2018) como uma decomposição fatorada das convoluções 3D completas. Em vez de aplicar um filtro tridimensional único d × t × h × w, o R(2+1)D aplica primeiro uma convolução espacial 2D (h × w) e, em seguida, uma convolução temporal 1D (t), com uma camada de ativação adicional entre as duas etapas. Essa fatoração introduz uma não-linearidade extra, facilita a otimização por gradiente descendente e reduz o número de parâmetros em relação às redes C3D completas com desempenho comparável ou superior.

O R(2+1)D-18 é a variante baseada na arquitetura residual do ResNet-18, com 18 camadas, pré-treinado no Kinetics-400 — dataset com 400 classes de ações humanas extraídas de vídeos do YouTube. Essa pré-treinagem no Kinetics-400 expõe a rede a uma enorme variedade de padrões espaço-temporais, tornando os vetores de características extraídos ricamente informativos mesmo para domínios diferentes do de treinamento original. Experimentos de transferência de aprendizado relatados por Tran et al. (2018) confirmam que o R(2+1)D supera outros modelos 3D em benchmarks de domínio cruzado como UCF-101 e HMDB51.

O aprendizado por transferência (transfer learning) é a estratégia de reutilizar pesos aprendidos em um dataset de origem para inicializar ou fixar um modelo aplicado a um dataset de destino ([ACTION RECOGNITION TRANSFER*, 2024]). No presente projeto, a estratégia adotada é a extração de características com backbone congelado: os pesos da R(2+1)D-18 são mantidos fixos durante todo o projeto (com fine-tuning parcial como experimento opcional posterior), e apenas classificadores leves — MLPs de duas camadas — são treinados sobre os vetores de características extraídos. Essa abordagem traz múltiplas vantagens:

- **Eficiência computacional:** a extração ocorre uma única vez por amostra e por modalidade; os vetores são armazenados e reutilizados em cada época de treinamento do classificador sem reprocessamento dos vídeos;
- **Estabilidade:** o classificador treinado sobre vetores pré-computados converge rapidamente e é facilmente reproduzível;
- **Comparabilidade:** os três experimentos (RGB, NIR e fusão) compartilham os mesmos vetores extraídos, garantindo que as diferenças de desempenho sejam atribuíveis às modalidades e não a variações de configuração do backbone.

### 6.5 Fusão Multimodal: Combinando RGB e Infravermelho

A fusão multimodal é o processo de integrar informações provenientes de duas ou mais fontes sensoriais distintas para produzir uma representação mais completa e robusta do fenômeno analisado. Na literatura de visão computacional e aprendizado de máquina multimodal, três estratégias principais de fusão são identificadas (BALTRUSAITIS et al., 2019):

**Fusão antecipada (early fusion):** as modalidades são combinadas no nível da entrada — por exemplo, concatenando canais RGB e infravermelhos em um único tensor antes da rede neural. É simples de implementar mas exige que as modalidades estejam alinhadas espacialmente e temporalmente, e pode confundir o aprendizado quando as distribuições de pixel são muito diferentes.

**Fusão tardia (late fusion):** classificadores independentes são treinados para cada modalidade; suas saídas (probabilidades ou logits) são combinadas por média, votação ou outro mecanismo. Preserva a especificidade de cada modalidade mas não permite que as representações interajam durante a extração de características.

**Fusão intermediária (intermediate fusion):** os vetores de características extraídos de cada modalidade são combinados — tipicamente por concatenação — e passados a um classificador compartilhado. Essa estratégia é a adotada no presente projeto como abordagem principal, pois preserva as representações específicas de cada modalidade e permite ao classificador aprender a pesar adaptativamente as contribuições de cada modalidade para cada classe.

A modalidade infravermelha próxima (NIR) oferece vantagens complementares ao RGB em várias condições operacionais. Câmeras NIR capturam radiação eletromagnética na faixa de 700 nm a 1.000 nm, invisível ao olho humano, por meio de iluminadores ativos de LED infravermelho. Ao contrário das câmeras térmicas, que capturam emissão de calor na faixa do infravermelho médio e longo, as câmeras NIR produzem imagens com resolução visual semelhante ao RGB, mas com sensibilidade independente da iluminação ambiente — funcionando tanto em plena luz do dia quanto em escuridão total (MARTIN et al., 2019).

No contexto de monitoramento de motoristas, condições de contraluz, túneis, períodos noturnos e variações abruptas de iluminação comprometem severamente a qualidade dos vídeos RGB, mas são transparentes para câmeras NIR com iluminação ativa. A fusão das duas modalidades busca combinar a riqueza de informação cromática do RGB (em condições adequadas) com a robustez do NIR (em condições adversas), resultando em um sistema mais confiável em cenários reais de operação.

Trabalhos recentes diretamente relacionados ao reconhecimento de ações no interior de veículos corroboram a vantagem das abordagens multimodais, mas também apontam limitações específicas que justificam a avaliação experimental. Jegham et al. (2021) demonstraram que a combinação de modalidades visuais complementares — no caso deles, RGB e profundidade — pode reduzir interferências ambientais e melhorar a discriminação entre atividades semelhantes em aparência. Já Lin et al. (2024), avaliando combinações de RGB, infravermelho e profundidade no Drive&Act, constataram que as entradas multimodais geralmente superam as unimodais, mas que o ganho específico da combinação RGB e infravermelho pode ser limitado pela semelhança entre as representações das duas modalidades. Essa constatação não invalida a hipótese do presente projeto, mas reforça que a contribuição da fusão RGB–NIR deve ser medida experimentalmente e não pressuposta a priori.

### 6.6 O Dataset Drive&Act

O Drive&Act é um dataset multimodal de larga escala para pesquisa de reconhecimento de atividades de motoristas, desenvolvido por Martin et al. (2019) em colaboração do Instituto de Tecnologia de Karlsruhe (KIT) com parceiros acadêmicos e industriais. O dataset foi concebido especificamente para atender às demandas de pesquisa em veículos altamente automatizados, onde o motorista pode realizar outras tarefas durante a condução automatizada e deve ser monitorado para retomada do controle em situações de necessidade.

**Escala e conteúdo.** O Drive&Act contém mais de 12 horas de vídeo e aproximadamente 9,6 milhões de quadros, registrando motoristas realizando atividades secundárias em um veículo real adaptado com seis câmeras sincronizadas. As câmeras são posicionadas em diferentes regiões da cabine — coluna de direção (A-column), teto (ceiling), espelho interno (inner mirror) e banco do co-piloto (co-driver) — cobrindo o motorista a partir de múltiplos ângulos.

**Modalidades disponíveis.** Para cada câmera e cada sequência, o Drive&Act disponibiliza vídeos em RGB (espectro visível), infravermelho próximo (NIR), profundidade (depth) e estimativas de esqueleto 3D. A presença simultânea de RGB e NIR nas mesmas câmeras e sequências é o que possibilita o desenvolvimento de abordagens de fusão com correspondência temporal garantida.

**Hierarquia de anotações.** As atividades são anotadas em três níveis hierárquicos: (a) tarefas de alto nível — como "usar smartphone" ou "interagir com laptop"; (b) ações semânticas de nível intermediário — como "digitar no smartphone" ou "abrir o laptop"; e (c) unidades atômicas de ação — decomposição em triplas de verbo, objeto e localização. O presente projeto utiliza o nível intermediário como nível principal de anotação, por oferecer o equilíbrio mais adequado entre especificidade semântica e volume de amostras disponíveis por categoria.

**Relevância para o projeto.** Com 83 categorias no nível intermediário, múltiplas câmeras e modalidades e participantes variados, o Drive&Act é o benchmark mais completo atualmente disponível para avaliação de DMS multimodais. A disponibilidade de pares RGB–NIR sincronizados permite a comparação direta e controlada entre abordagens unimodais e multimodais sobre as mesmas amostras — requisito fundamental para a validade científica dos experimentos propostos neste projeto.

Trabalhos recentes como CM2-Net (WANG et al., 2024a), MultiFuser (WANG et al., 2024b), TransDARC (PENG et al., 2022) e Lin et al. (2024) foram desenvolvidos e avaliados neste dataset, consolidando-o como referência da área e permitindo comparações futuras dos resultados deste projeto com o estado da arte.

---

## 7. METODOLOGIA

### 7.1 Caracterização da Pesquisa

Este trabalho caracteriza-se como pesquisa aplicada, de abordagem quantitativa e natureza experimental. Do ponto de vista dos procedimentos técnicos, enquadra-se como pesquisa computacional experimental, combinando desenvolvimento de software, análise de dados e avaliação de modelos de aprendizado de máquina em ambiente controlado.

O projeto segue princípios de reprodutibilidade científica: sementes aleatórias são fixadas em todos os componentes (Python, NumPy, PyTorch e CUDA); a divisão dos dados é mantida constante entre todos os experimentos; métricas de avaliação são calculadas exclusivamente sobre conjuntos de teste que não participaram do treinamento nem da seleção de hiperparâmetros.

O ambiente de execução principal é o Google Colab, com acelerador GPU para o processamento de vídeos e extração de características. Artefatos persistentes — anotações processadas, metadados, vetores de características, checkpoints de treinamento e resultados — são mantidos no Google Drive para recuperação automática em caso de interrupção da sessão.

### 7.2 Base de Dados e Seleção das Classes

**Base de dados.** O projeto utiliza o dataset Drive&Act (MARTIN et al., 2019), com vídeos nas modalidades RGB e infravermelho próximo (NIR), organizados por participante, sequência e câmera, com anotações de atividade no nível intermediário.

**Seleção de câmeras.** Das seis câmeras disponíveis no Drive&Act, é selecionado o par de câmeras com maior disponibilidade de vídeos nas duas modalidades simultaneamente, posicionadas em ângulo compatível para garantir a coerência visual entre os pares RGB–NIR. A seleção é documentada com justificativa baseada no inventário de câmeras e na análise de compatibilidade entre modalidades.

**Seleção das classes.** São selecionadas exatamente seis classes finais de atividades para o projeto. A seleção considera: (a) volume de segmentos anotados em cada modalidade; (b) número de amostras com pares RGB–NIR válidos; (c) distribuição entre participantes e sequências; (d) clareza semântica e distinguibilidade visual das atividades; (e) relevância para o monitoramento do motorista; e (f) equilíbrio relativo entre as classes. Quando necessário, rótulos originais semanticamente compatíveis são agrupados em uma única classe final.

O processo de seleção produz três propostas de agrupamento documentadas, com estatísticas completas por rótulo e por classe candidata, antes da definição final. As classes selecionadas abrangem atividades representativas do espectro de comportamentos monitorados em sistemas DMS, incluindo atividades seguras (direção normal) e atividades de distração ou risco.

**Distribuição dos dados.** As amostras pareadas são divididas em treinamento (70%), validação (15%) e teste (15%). A divisão é realizada preferencialmente por participante — garantindo que nenhum participante apareça em mais de um subconjunto —, com estratificação pelas seis classes finais para preservar a distribuição de rótulos. A mesma divisão é utilizada pelos três classificadores experimentais, assegurando comparabilidade.

### 7.3 Preparação dos Vídeos

**Pareamento RGB e NIR.** Cada amostra é constituída por um segmento de vídeo RGB e pelo segmento NIR correspondente ao mesmo participante, à mesma sequência, à mesma atividade e ao mesmo intervalo temporal anotado. O pareamento é realizado com base nos identificadores presentes nas anotações e nos timestamps de início e fim de cada atividade.

Durante esse processo, são verificadas a existência dos arquivos, a validade dos caminhos, a duração positiva dos segmentos e a consistência dos rótulos. Amostras com modalidade ausente, timestamps inválidos, duração incompatível ou correspondência ambígua são registradas em relatório e excluídas do conjunto experimental principal. Dessa forma, os classificadores RGB, NIR e de fusão são treinados e avaliados com base em amostras que possuem pares válidos nas duas modalidades.

**Extração dos clipes.** A arquitetura R(2+1)D-18 recebe como entrada clipes compostos por 16 quadros. Para cada intervalo anotado, os quadros são amostrados uniformemente ao longo do segmento, buscando representar a evolução temporal da atividade.

Quando o segmento possui mais de 16 quadros, são selecionadas posições distribuídas ao longo de toda a duração. Quando apresenta menos de 16 quadros disponíveis, o último quadro válido é repetido até que o clipe alcance a quantidade exigida pela arquitetura.

Após o redimensionamento, os tensores de entrada apresentam o seguinte formato:

```
RGB: 3 × 16 × 112 × 112
NIR: 3 × 16 × 112 × 112
```

As dimensões correspondem, respectivamente, a canais, quadros, altura e largura, representadas por C × T × H × W.

Os vídeos NIR do Drive&Act são armazenados com três canais nos arquivos do dataset, resultado do formato de leitura pelo codec de vídeo, que representa a imagem monocromática em uma estrutura de três canais com valores idênticos. Os três canais carregam o mesmo valor de intensidade registrado pelo sensor NIR, sem qualquer informação cromática.

**Pré-processamento da modalidade RGB.** Os quadros RGB são redimensionados diretamente para 112 × 112 pixels. Os valores são então normalizados utilizando média de (0,43216; 0,39467; 0,37645) e desvio padrão de (0,22803; 0,22145; 0,21699), correspondentes às estatísticas do Kinetics-400 associadas ao pré-treinamento da R(2+1)D-18.

**Pré-processamento da modalidade NIR.** Os quadros NIR são igualmente redimensionados diretamente para 112 × 112 pixels. Os valores são normalizados com as mesmas estatísticas do Kinetics-400 utilizadas para o RGB — média de (0,43216; 0,39467; 0,37645) e desvio padrão de (0,22803; 0,22145; 0,21699). Essa decisão foi adotada como simplificação inicial do pipeline, considerando que os vídeos NIR possuem distribuição de intensidade diferente da distribuição RGB do Kinetics-400. O cálculo de estatísticas de normalização específicas para a modalidade NIR constitui um refinamento previsto para trabalho futuro.

Transformações relacionadas à alteração de cor, como ColorJitter, não são aplicadas à modalidade NIR, uma vez que os vídeos não apresentam informações cromáticas. O espelhamento horizontal também não é aplicado em nenhuma das modalidades, pois a posição do volante, das mãos e dos objetos no interior da cabine possui significado espacial relevante para a classificação.

**Separação entre os subconjuntos.** Todas as operações que dependem de informações estatísticas dos dados são realizadas exclusivamente com base no conjunto de treinamento. Os conjuntos de validação e teste não são utilizados para estimar parâmetros do pré-processamento, evitando o vazamento de informações entre as etapas experimentais.

### 7.4 Variáveis e Protocolo Experimental

**Variáveis do experimento.**

- *Variável independente:* a modalidade de entrada utilizada pelo classificador (RGB, NIR ou fusão RGB + NIR).
- *Variável dependente principal:* F1-score macro no conjunto de teste.
- *Variáveis controladas:* conjunto de `sample_id` de teste (idêntico nos quatro experimentos); backbone R(2+1)D-18 com pesos idênticos e congelados; arquitetura do classificador; otimizador; hiperparâmetros iniciais; número máximo de épocas; critério de parada antecipada; semente aleatória; subconjunto de teste composto exclusivamente por amostras com pares RGB–NIR válidos.

**Extração de características.** A R(2+1)D-18 pré-treinada no Kinetics-400 tem a camada de classificação final substituída por uma camada de identidade. Os clipes pré-processados são processados pelo backbone congelado em modo de inferência, produzindo vetores de características de dimensão fixa (determinada pela arquitetura, não fixada manualmente). Os vetores são armazenados em disco em shards de tamanho configurável, indexados por identificador único de amostra, modalidade e subconjunto (treino, validação, teste). As redes RGB e NIR são carregadas e utilizadas sequencialmente, com liberação explícita de memória entre as etapas, para otimizar o uso da GPU no ambiente Colab.

**Experimentos.** São executados quatro experimentos independentes com a mesma divisão de dados:

| Experimento | Entrada | Objetivo |
|---|---|---|
| 0 — Baseline | — | Classificar sempre pela classe majoritária do treino |
| 1 — RGB | Vetor RGB | Classificador MLP treinado sobre características RGB |
| 2 — NIR | Vetor NIR | Classificador MLP treinado sobre características NIR |
| 3 — Fusão | Vetor RGB + Vetor NIR (concatenados) | Classificador MLP treinado sobre a fusão intermediária |

A dimensão do vetor de fusão é calculada dinamicamente como a soma das dimensões dos dois vetores individuais, resultando em 1.024 dimensões. O vetor concatenado é então processado pelo classificador, que aplica normalização L2 seguida de LayerNorm antes das camadas lineares.

**Arquitetura do classificador.** A MLP utilizada em todos os experimentos segue a estrutura:

```
Entrada → normalização L2 → LayerNorm → Linear → ReLU → Dropout → Linear → 6 logits
```

Pesos de classe são calculados exclusivamente sobre o conjunto de treinamento quando há desbalanceamento, e utilizados na função CrossEntropyLoss. O treinamento usa otimizador AdamW, com early stopping monitorado pelo F1-score macro no conjunto de validação. O melhor classificador é salvo a cada melhoria no F1-score de validação.

**Métricas de avaliação.** Para cada experimento:
- Acurácia global
- Precisão, revocação e F1-score (macro e ponderado)
- Relatório por classe (precision, recall, F1-score e support)
- Matriz de confusão normalizada

A comparação entre os quatro experimentos é realizada sobre o mesmo subconjunto de teste composto exclusivamente por amostras com pares RGB–NIR válidos, garantindo a equidade científica da análise comparativa.

### 7.5 Demonstração de Inferência

Após o treinamento e a avaliação quantitativa, é implementado um módulo de inferência com três modos operacionais independentes:

- **Modo RGB:** recebe um vídeo RGB, extrai um clipe de 16 quadros, processa pela R(2+1)D-18 RGB e retorna a classe prevista com sua confiança.
- **Modo NIR:** recebe um vídeo infravermelho, extrai um clipe de 16 quadros, processa pela R(2+1)D-18 NIR e retorna a classe prevista com sua confiança.
- **Modo Fusão:** recebe um par de vídeos sincronizados (RGB + NIR), processa cada um pelo backbone respectivo, concatena os vetores e obtém a previsão do classificador de fusão.

A saída do módulo inclui: nome da classe prevista, identificador numérico, probabilidade de confiança e, opcionalmente, um mapeamento de nível de risco em quatro categorias (seguro, atenção, distraído, crítico) implementado como pós-processamento independente do classificador.

Adicionalmente, é implementada uma simulação de inferência em janelas consecutivas sobre vídeos contínuos, onde a detecção de uma classe de risco em múltiplas janelas sequenciais desencadeia um alerta experimental. A performance da simulação é medida em termos de tempo de leitura, pré-processamento, extração e inferência por janela, antes de qualquer afirmação sobre capacidade de processamento em tempo real.

### 7.6 Delimitação do Estudo

Este trabalho delimita-se aos seguintes aspectos:

- **Câmeras:** são utilizados apenas os vídeos provenientes de um par de câmeras do Drive&Act com disponibilidade simultânea de RGB e NIR. Câmeras adicionais não são incorporadas ao experimento principal, sendo tratadas como trabalho futuro.
- **Classes:** são selecionadas exatamente seis classes do nível intermediário de anotação. As demais categorias do Drive&Act não são incluídas na versão principal do projeto.
- **Backbone congelado:** o fine-tuning parcial ou completo da R(2+1)D-18 não é objeto deste trabalho; é listado como experimento futuro opcional, a ser conduzido somente após a avaliação completa da abordagem de backbone congelado.
- **Avaliação em ambiente controlado:** todos os experimentos são conduzidos sobre o dataset Drive&Act em condições de laboratório. Nenhuma validação em veículo real, em campo aberto ou com câmeras embarcadas de produção é realizada nesta etapa do projeto.
- **Tempo real:** nenhuma afirmação de processamento em tempo real é feita sem benchmark experimental documentado de latência por janela. A simulação por janelas é uma demonstração experimental e não substitui testes de desempenho em hardware embarcado.
- **Generalização:** afirmações de generalização para participantes desconhecidos ou condições de iluminação não representadas no Drive&Act não são realizadas sem evidência empírica adicional.

---

## 8. ETAPAS E ENTREGAS

O projeto divide-se em duas etapas principais, correspondendo aos semestres acadêmicos de 2026.

### 8.1 Primeira Etapa — Primeiro Semestre de 2026

**Entregável principal:** sistema de IA treinado e avaliado, com pipeline de inferência funcional, documentação dos experimentos e resultados reproduzíveis.

| Fase | Atividade | Período | Status |
|---|---|---|---|
| 0 — Auditoria | Inspeção do repositório, dos dados e das anotações; `docs/audit_report.md`; `docs/implementation_plan.md` | Mar./2026 | ✓ Concluída |
| 1 — Análise de classes | Estatísticas dos rótulos originais; três propostas de agrupamento; seleção e aprovação das seis classes finais | Mar.–Abr./2026 | ✓ Concluída |
| 2 — Pareamento e metadados | Pareamento RGB–NIR com `sample_id`; divisão treino/validação/teste; relatórios de pareamento | Abr./2026 | ✓ Concluída |
| 3 — Pré-processamento | Pipelines de leitura e transformação RGB e NIR; testes unitários dos tensores | Abr.–Mai./2026 | ✓ Concluída |
| 4 — Extração de características | R(2+1)D-18 RGB e NIR; shards com manifesto; sincronização com Drive | Mai.–Jun./2026 | ✓ Concluída |
| 5 — Classificadores e teste técnico | Implementação dos classificadores RGB, NIR e fusão; smoke test com subconjunto reduzido | Jun./2026 | ✓ Concluída |
| 6 — Treinamento completo | Quatro experimentos (baseline, RGB, NIR, fusão); salvamento de checkpoints e logs | Jun./2026 | — Pendente |
| 7 — Avaliação e comparação | Métricas por experimento; matrizes de confusão; análise de erros; tabela comparativa | Jun./2026 | — Pendente |
| 8 — Inferência | Módulo de inferência nos três modos; simulação por janelas; benchmark de latência | Jun./2026 | — Pendente |

### 8.2 Segunda Etapa — Segundo Semestre de 2026

**Entregável principal:** aplicação experimental funcional com o modelo integrado e capacidade de processar vídeos de câmera; artigo científico submetido.

| Fase | Atividade | Período | Status |
|---|---|---|---|
| 9 — Integração em aplicação | Integração do melhor modelo; processamento de vídeo ou fluxo de câmera; indicador de risco | Ago.–Set./2026 | — Planejado |
| 10 — Validação experimental | Testes com vídeos reais ou simulados; medição de latência; documentação de limitações | Set.–Out./2026 | — Planejado |
| 11 — Documentação final | Atualização da documentação técnica; preparação do artigo científico | Out.–Nov./2026 | — Planejado |
| 12 — Publicação | Submissão do artigo a periódico ou conferência indexada | Nov.–Dez./2026 | — Planejado |

---

## 9. RESULTADOS PARCIAIS OBTIDOS

As fases de análise de dados, pareamento multimodal, pré-processamento e extração de características foram concluídas integralmente até junho de 2026, permitendo a caracterização quantitativa do conjunto de dados e a validação do pipeline de extração antes do início do treinamento dos classificadores.

### 9.1 Caracterização do Conjunto de Dados

A análise das anotações do Drive&Act identificou 40 rótulos de ações no nível semântico intermediário (*mid-level*). Após aplicação dos critérios de seleção — volume mínimo de amostras, disponibilidade nas duas modalidades, qualidade do pareamento temporal e relevância para monitoramento do motorista —, 13 rótulos originais foram agrupados em seis classes finais e 27 rótulos foram excluídos por volume insuficiente ou irrelevância para o contexto de distração ao volante.

O pareamento temporal entre os vídeos RGB (câmera `kinect_color`) e NIR (câmera `a_column_co_driver`) resultou em **8.431 amostras integralmente pareadas**, com taxa de pareamento de **100%** — isto é, nenhuma amostra selecionada apresentou modalidade ausente ou inconsistência de intervalo temporal. A Tabela 9.1 apresenta a distribuição das amostras por classe e por divisão.

**Tabela 9.1 — Distribuição das amostras pareadas por classe e divisão**

| Classe | Rótulos originais agrupados | Treino | Val. | Teste | Total |
|---|---|---:|---:|---:|---:|
| sitting_still | sitting_still | 1.810 | 280 | 707 | 2.797 |
| manual_reach | fetching_an_object, placing_an_object | 960 | 214 | 270 | 1.444 |
| reading | reading_magazine, reading_newspaper | 738 | 236 | 267 | 1.241 |
| eating_drinking | eating, drinking, opening_bottle, closing_bottle | 738 | 204 | 311 | 1.253 |
| screen_interaction | using_multimedia_display, working_on_laptop | 621 | 93 | 152 | 866 |
| phone_use | interacting_with_phone, talking_on_phone | 535 | 127 | 168 | 830 |
| **Total** | — | **5.402** | **1.154** | **1.875** | **8.431** |

A divisão foi realizada por participante (*subject-based split*), garantindo que nenhum participante aparece simultaneamente em divisões diferentes. Os 15 participantes do Drive&Act foram distribuídos entre treino (vp1, vp2, vp3, vp4, vp6, vp7, vp8, vp9, vp10, vp12 — 10 sujeitos), validação (vp14, vp15 — 2 sujeitos) e teste (vp5, vp11, vp13 — 3 sujeitos).

### 9.2 Extração de Características Espaço-Temporais

A extração de características foi realizada separadamente para cada modalidade, utilizando instâncias independentes da R(2+1)D-18 pré-treinada no Kinetics-400 com backbone congelado. Para cada amostra, foram selecionados 16 quadros distribuídos uniformemente ao longo do intervalo anotado, resultando em tensores de entrada com forma 3 × 16 × 112 × 112 (canais × quadros × altura × largura). Os vetores de características produzidos pela camada final da rede (após remoção da camada de classificação original) possuem dimensão de 512 elementos por amostra.

A extração foi concluída para as **8.431 amostras RGB** e as **8.431 amostras NIR**, totalizando **16.862 vetores de 512 dimensões** armazenados em formato de shards `.pt` com manifesto de progresso para recuperação após interrupção. Os vetores de fusão serão construídos por concatenação simples (RGB ∥ NIR), resultando em vetores de 1.024 dimensões, imediatamente antes do treinamento do classificador de fusão.

---

## 10. RESULTADOS ESPERADOS

Ao final do projeto, esperam-se os seguintes resultados:

**1. Validação da hipótese multimodal.** Demonstração quantitativa de que a fusão intermediária RGB + NIR supera as abordagens unimodais em F1-score macro sobre o subconjunto de teste pareado do Drive&Act com seis classes selecionadas, em linha com ganhos relatados na literatura recente para fusão de modalidades complementares.

**2. Análise da contribuição de cada modalidade.** Identificação das classes de atividades que se beneficiam predominantemente do vídeo RGB, do vídeo NIR ou da fusão, fornecendo evidências empíricas para o projeto de DMS em condições de variação de iluminação. Especificamente, espera-se que o NIR demonstre vantagem relativa em atividades capturadas em condições de baixa luminosidade, ao passo que o RGB possa ser mais informativo em atividades com carga cromática relevante (e.g., leitura de telas coloridas, interação com objetos).

**3. Pipeline reproduzível e documentado.** Entrega de um sistema de software modular, configurável via arquivos YAML, com cobertura de testes unitários e de integração, executável no Google Colab com capacidade de recuperação automática após interrupção, adequado para reprodução por terceiros e expansão a novas modalidades ou datasets.

**4. Aplicação experimental funcional.** Demonstração da viabilidade de integração do modelo treinado em uma aplicação capaz de processar vídeos de câmeras e exibir a atividade prevista com indicador de risco em quatro níveis, abrindo caminho para estudos de validação em campo com câmeras embarcadas reais.

**5. Produção científica.** Submissão de artigo científico relatando a metodologia, os experimentos e os resultados reais obtidos, com contribuição para o estado da arte em reconhecimento de atividades de motoristas por abordagens multimodais baseadas em redes convolucionais 3D.

Os resultados serão apresentados por meio de métricas objetivas e reproduzíveis, sem projeções especulativas sobre acurácias ou generalizações não verificadas experimentalmente. Afirmações de superioridade entre modalidades serão sustentadas por comparação sobre o mesmo subconjunto de teste, com o mesmo protocolo experimental para todos os modelos.

---

## 11. REFERÊNCIAS

> **Nota sobre conformidade bibliográfica:** A entrada marcada com asterisco (*) utiliza uma palavra-chave do título como identificador provisório porque o nome do primeiro autor não estava disponível no momento da elaboração deste documento. Antes da versão final, essa entrada deve ter o identificador provisório substituído pelo sobrenome real do primeiro autor, em conformidade com a ABNT NBR 6023. O URL fornecido permite localizar a autoria correta.

BALTRUSAITIS, T.; AHUJA, C.; MORENCY, L.-P. Multimodal Machine Learning: A Survey and Taxonomy. **IEEE Transactions on Pattern Analysis and Machine Intelligence**, v. 41, n. 2, p. 423–443, 2019. DOI: 10.1109/TPAMI.2018.2798607.

HE, [Primeiro nome a verificar] et al. Deep learning for distracted driving recognition with multisource data: A comprehensive review. **Journal of Systems Architecture**, 2026. Disponível em: https://www.sciencedirect.com/science/article/abs/pii/S1383762126000482. *(Verificar primeiro autor.)*

JEGHAM, I. et al. Soft Spatial Attention-Based Multimodal Driver Action Recognition Using Deep Learning. **IEEE Sensors Journal**, v. 21, n. 18, p. 20518–20528, 2021. DOI: 10.1109/JSEN.2021.3093539.

LIN, F. et al. Multi-Modality Action Recognition Based on Dual Feature Shift in Vehicle Cabin Monitoring. In: IEEE INTERNATIONAL CONFERENCE ON ACOUSTICS, SPEECH AND SIGNAL PROCESSING (ICASSP), 2024. **Proceedings...** IEEE, 2024.

MARTIN, M. et al. Drive&Act: A Multi-Modal Dataset for Fine-Grained Driver Behavior Recognition in Autonomous Vehicles. In: INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV), 2019, Seoul. **Proceedings...** Seoul: IEEE, 2019. Disponível em: https://openaccess.thecvf.com/content_ICCV_2019/papers/Martin_DriveAct_A_Multi-Modal_Dataset_for_Fine-Grained_Driver_Behavior_Recognition_in_ICCV_2019_paper.pdf.

OBSERVATÓRIO NACIONAL DE SEGURANÇA VIÁRIA (ONSV). Câmeras embarcadas (câmeras de monitoramento de motoristas). 2025. Disponível em: https://www.onsv.org.br/blog-do-observatorio/cameras-embarcadas-cameras-de-monitoramento-de-motoristas. Acesso em: 23 jun. 2026.

ORGANIZAÇÃO MUNDIAL DA SAÚDE (OMS). **Global Status Report on Road Safety 2023**. Genebra: OMS, 2023.

PENG, K. et al. TransDARC: Transformer-based Driver Activity Recognition with Latent Space Feature Calibration. arXiv, mar. 2022. Disponível em: https://arxiv.org/abs/2203.00927.

TRAN, D. et al. A Closer Look at Spatiotemporal Convolutions for Action Recognition. In: CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2018, Salt Lake City. **Proceedings...** Salt Lake City: IEEE, 2018. Disponível em: https://arxiv.org/abs/1711.11248.

TRAN, D. et al. Learning Spatiotemporal Features with 3D Convolutional Networks. In: INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV), 2015, Santiago. **Proceedings...** Santiago: IEEE, 2015.

[ACTION RECOGNITION TRANSFER*, 2024]. Action Recognition in Videos Through a Transfer-Learning-Based Technique. **Mathematics**, v. 12, n. 20, 2024. DOI: 10.3390/math12203245. *(Verificar primeiro autor.)*

WANG, [Primeiro nome a verificar] et al. CM2-Net: Continual Cross-Modal Mapping Network for Driver Action Recognition. arXiv, jun. 2024. Disponível em: https://arxiv.org/abs/2406.11340. *(Verificar primeiro autor.)*

WANG, [Primeiro nome a verificar] et al. MultiFuser: Multimodal Fusion Transformer for Enhanced Driver Action Recognition. arXiv, ago. 2024. Disponível em: https://arxiv.org/abs/2408.01766. *(Verificar primeiro autor.)*

WANG, X. et al. Driver distraction detection via multi-scale domain adaptation network. **IET Intelligent Transport Systems**, v. 17, n. 8, 2023. Disponível em: https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/itr2.12366.

---

**Notas de rodapé**

¹ Dado divulgado institucionalmente pela Entrevias Rodovias em 2025 (ENTREVIAS, 2025 — comunicado institucional, não indexado academicamente). Utilizado apenas para contextualização de impacto prático; não constitui referência científica revisada por pares.

---

*Documento gerado em junho de 2026.*
