# Relatório de Auditoria — Fase 0

**Data:** 2026-06-20  
**Projeto:** Sistema Multimodal de Reconhecimento de Atividades de Motoristas  
**Responsável pela auditoria:** Claude Code  

---

## 1. Estado atual do repositório

### 1.1 Estrutura encontrada

Antes desta auditoria, o diretório do projeto (`c:\Users\odrgu\Desktop\3D CNN\`) continha apenas:

```
3D CNN/
└── CLAUDE.md
```

**Conclusão:** O projeto inicia do zero. Não há código, scripts, notebooks, configurações nem estrutura de pastas preexistente para este projeto.

### 1.2 Código existente

| Item | Estado |
|------|--------|
| Pipeline RGB | Não existe |
| Pipeline IR | Não existe |
| Extratores de características | Não existem |
| Classificadores | Não existem |
| Scripts de treinamento | Não existem |
| Scripts de avaliação | Não existem |
| Notebooks | Não existem |
| Configurações YAML | Não existem |
| Testes | Não existem |

**Partes reaproveitáveis de código:** Nenhuma — tudo será implementado do zero.

---

## 2. Estado dos dados

### 2.1 Dataset Drive&Act

| Item | Estado |
|------|--------|
| Dataset baixado | Não |
| Anotações de atividades | Não disponíveis localmente |
| Vídeos RGB | Não disponíveis localmente |
| Vídeos NIR | Não disponíveis localmente |
| Armazenamento planejado | Google Drive (acesso via Google Colab) |

### 2.2 Câmeras disponíveis no Drive&Act

A auditoria identificou a estrutura de câmeras do Drive&Act a partir da documentação oficial:

| Localização | Modalidades disponíveis |
|---|---|
| Center mirror | NIR |
| **A-Column co-driver** | **NIR, Depth, RGB, Kinect IR** ← câmera selecionada |
| A-Column driver | NIR |
| Ceiling | NIR |
| Steering wheel | NIR |

**Descoberta crítica:** A câmera **A-Column co-driver** é a ÚNICA posição que possui simultaneamente vídeos RGB e NIR. Todas as demais câmeras possuem apenas NIR.

**Conclusão da seleção de câmera:** O par RGB + NIR do projeto DEVE ser proveniente da câmera **A-Column co-driver**. Não há alternativa viável para o experimento multimodal.

### 2.3 Modalidades a adquirir

| Modalidade | Câmera | Necessidade |
|---|---|---|
| RGB | A-Column co-driver | Obrigatório |
| NIR | A-Column co-driver | Obrigatório |
| Activities (anotações) | — | Obrigatório |
| Depth | A-Column co-driver | Não necessário |
| Kinect IR | A-Column co-driver | Não necessário (usaremos NIR dedicado) |
| 3D Body Pose | — | Não necessário |
| Interior | — | Não necessário |

### 2.4 Nível de anotação a utilizar

Conforme especificado no CLAUDE.md (seção 12 do Adendo), o projeto utilizará o nível de anotação de **ações semânticas de nível intermediário (mid-level)**.

Não serão utilizados:
- Tarefas de nível superior (coarse-grained)
- Unidades atômicas de ação, objeto e localização (fine-grained)

---

## 3. Estado do ambiente de desenvolvimento local

### 3.1 Sistema operacional

- **SO:** Windows 11 Home Single Language
- **Python:** 3.11.9 (instalado)

### 3.2 Dependências Python

| Biblioteca | Estado local | Necessidade |
|---|---|---|
| PyTorch | Não instalado | Crítico |
| torchvision | Não instalado | Crítico |
| pandas | Não instalado | Crítico |
| numpy | Não instalado | Crítico |
| scikit-learn | Não instalado | Crítico |
| opencv-python | Não instalado | Crítico |
| tqdm | Não instalado | Necessário |
| matplotlib | Não instalado | Necessário |
| PyYAML | Não instalado | Necessário |
| pytest | Não instalado | Necessário |

**Conclusão:** O ambiente local não possui as dependências instaladas. Isso é esperado, pois o treinamento principal ocorrerá no Google Colab, que já possui PyTorch, torchvision, numpy e outras bibliotecas instaladas. A instalação local é opcional para edição de código.

### 3.3 GPU local

GPU local não foi verificada pois o treinamento principal não ocorrerá no ambiente local. O Google Colab será o ambiente de execução com GPU.

---

## 4. Inconsistências identificadas entre o CLAUDE.md e a realidade

| # | Inconsistência | Impacto | Resolução |
|---|---|---|---|
| 1 | CLAUDE.md prevê inspeção de código existente; o repositório está vazio | Baixo — o projeto começa do zero, sem código para auditar | A Fase 0 documenta o estado inicial e prossegue para o planejamento |
| 2 | CLAUDE.md prevê inventário de arquivos de anotação existentes; não há dados localmente | Médio — análise de classes e pareamento dependem dos dados | As fases de análise (2 e 3) só poderão ser executadas após a aquisição dos dados no Google Drive |
| 3 | CLAUDE.md menciona IR e NIR sem especificar qual câmera usar inicialmente | Baixo — resolvido pela auditoria da documentação oficial | A-Column co-driver é a única opção viável para o par RGB + NIR |
| 4 | CLAUDE.md não especifica onde o Drive&Act está hospedado | Baixo | O dataset é obtido no site oficial do Drive&Act mediante registro |

---

## 5. O que existe

| Item | Estado |
|---|---|
| Especificação do projeto (CLAUDE.md) | Completa |
| Estrutura de diretórios do projeto | Criada nesta auditoria |
| Identificação da câmera RGB + NIR | Concluída (A-Column co-driver) |
| Conhecimento do nível de anotação | Confirmado (mid-level activities) |

---

## 6. O que falta

### Pré-requisitos imediatos (bloqueadores)

1. **Download dos dados:** Anotações de atividades, vídeos RGB e NIR da A-Column co-driver, disponibilizados no Google Drive
2. **Acesso ao Google Colab:** Conta Google com Google Drive configurado para o projeto

### O que será criado nas próximas fases

| Arquivo/Componente | Fase prevista |
|---|---|
| `configs/base.yaml`, `configs/colab.yaml`, etc. | Fase 1 |
| `notebooks/00_configuracao_colab.ipynb` | Fase 1 |
| `src/config.py` | Fase 1 |
| Análise das anotações e classes | Fase 2 |
| Pareamento RGB-NIR | Fase 2 |
| Divisão treino/validação/teste | Fase 2 |
| `src/data/` (todos os módulos) | Fase 3 |
| `src/models/feature_extractor.py` | Fase 4 |
| Extração de características RGB e NIR | Fase 4 |
| `src/models/classifiers.py` e `fusion.py` | Fase 5 |
| Testes técnicos | Fase 6 |
| Treinamento completo | Fase 7 |
| Avaliação e comparação | Fase 8 |
| Inferência nos três modos | Fase 9 |
| Documentação acadêmica | Fase 10 |

---

## 7. Decisões tomadas nesta fase

### Câmera selecionada: A-Column co-driver
**Justificativa:** Única câmera com RGB e NIR disponíveis simultaneamente.  
**Impacto:** Todos os pares RGB-NIR virão dessa posição.

### Modalidade infravermelha: NIR (não Kinect IR)
**Justificativa:** O NIR é capturado por uma câmera dedicada de alta qualidade. O Kinect IR é a emissão infravermelha do sensor de profundidade Kinect, com características diferentes. O projeto especifica NIR como modalidade infravermelha.  
**Documentar:** Verificar na documentação oficial do Drive&Act a resolução, taxa de quadros e sincronização do NIR vs. Kinect IR.

### Nível de anotação: mid-level (ações semânticas intermediárias)
**Justificativa:** Equilíbrio entre granularidade semântica e quantidade de amostras. Especificado explicitamente no CLAUDE.md (Adendo, seção 12).

### Ambiente de execução principal: Google Colab
**Justificativa:** GPU gratuita, acesso ao Google Drive, sem necessidade de hardware local especializado.

---

## 8. Próxima etapa proposta

**Fase 1 — Planejamento e Preparação do Google Colab**

Criar:
- `docs/implementation_plan.md` — plano completo de implementação
- `configs/base.yaml` — configuração base do projeto
- `configs/colab.yaml` — configuração específica para Colab
- `notebooks/00_configuracao_colab.ipynb` — notebook de configuração do ambiente Colab
- `requirements-colab.txt` — dependências para instalação no Colab

Essa fase não requer dados — apenas a estrutura e os arquivos de configuração.

---

*Relatório gerado em: 2026-06-20*  
*Status: Auditoria concluída — aguardando aprovação para avançar*
