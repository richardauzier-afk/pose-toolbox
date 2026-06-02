# Pose Toolbox

Toolbox unificada para extração de pontos-chave corporais a partir de vídeos, com interface de linha de comando e saída padronizada em CSV ou NumPy. A versão implementada deste repositório prioriza uma entrega funcional e reproduzível com três modelos operacionais: MediaPipe, YOLOv8-Pose e MoveNet. [1][2][3]

## Visão geral

O objetivo do projeto é permitir que um mesmo vídeo seja processado por múltiplos extratores de pose usando um fluxo único de execução, facilitando comparação experimental e validação de pipeline. A implementação atual foi consolidada em torno de modelos com integração Python mais direta e menor atrito de instalação no ambiente de desenvolvimento utilizado. [1][2][4][5]

## Modelos incluídos

| Modelo | Origem | Tipo de saída | Status no repositório |
|---|---|---|---|
| MediaPipe | Google AI Edge [3] | 33 landmarks, incluindo coordenadas de pose e visibilidade | Funcional |
| YOLOv8-Pose | Ultralytics [4] | 17 keypoints de pose humana | Funcional |
| MoveNet | TensorFlow / Google [5] | 17 keypoints de pose humana | Funcional |

## Estrutura do projeto

```text
pose-toolbox/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   └── models_config.yaml
├── data/
│   ├── input/
│   └── output/
├── models/
│   └── mediapipe/
├── src/
│   ├── extractors/
│   ├── utils/
│   └── main.py
└── scripts/
    └── run_all_models.sh
```

A estrutura acima reflete a organização criada pelo script de setup e pela implementação atual do pipeline principal. Os resultados são gravados em `data/output/`, enquanto os vídeos de teste devem ser colocados em `data/input/`. [1][2]

## Requisitos

- Python 3.9+
- Ambiente virtual ou Conda já ativado
- Dependências instaladas a partir de `requirements.txt`
- Um vídeo de entrada em `data/input/`

O setup executado neste projeto foi usado em um ambiente Conda com Python 3.12, e o repositório também baixa ou espera modelos auxiliares como o `pose_landmarker.task` do MediaPipe. [1][2]

## Instalação

Crie ou ative um ambiente Python e instale as dependências do projeto:

```bash
python -m venv venv
source venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Se estiver usando o script de bootstrap do projeto, ele cria a estrutura do repositório, tenta baixar o modelo do MediaPipe e instala os pacotes centrais automaticamente. O script de setup documentado no repositório foi projetado para montar a base do projeto e instalar dependências como `mediapipe`, `ultralytics`, `tensorflow` e `tensorflow-hub`. [1][2]

## Preparação de dados

Coloque o vídeo que será processado dentro de `data/input/`. Por exemplo:

```text
data/input/teste.mp4
```

A saída será criada automaticamente em `data/output/` com nomes derivados do arquivo de entrada e do modelo usado, como `teste_mediapipe.csv`. [1]

## Listar modelos disponíveis

```bash
python src/main.py --list-models
```

A interface principal do projeto inclui a opção `--list-models`, usada para inspecionar os modelos registrados no pipeline. [1]

## Execução básica

### MediaPipe

```bash
python src/main.py --video data/input/teste.mp4 --model mediapipe --output data/output/
```

### YOLOv8-Pose

```bash
python src/main.py --video data/input/teste.mp4 --model yolov8_pose --output data/output/
```

### MoveNet

```bash
python src/main.py --video data/input/teste.mp4 --model movenet --output data/output/
```

O comando principal aceita argumentos como `--video`, `--model`, `--output`, `--format`, `--device`, `--start-frame`, `--end-frame`, `--step` e `--confidence`, permitindo controlar o processamento de vídeo e o formato de saída. [1]

## Rodar todos os modelos

```bash
bash scripts/run_all_models.sh data/input/teste.mp4
```

O script `run_all_models.sh` existe para executar os modelos suportados em sequência sobre o mesmo vídeo, gerando saídas separadas para comparação posterior. [1][2]

## Formatos de saída

Por padrão, o projeto grava CSV com as colunas abaixo:

```text
frame,model,person_id,keypoint_id,keypoint_name,x,y,z,visibility
```

A implementação atual também suporta saída em NumPy (`--format numpy`) ou ambas (`--format both`), além do CSV padrão. [1]

## Exemplo de validação

Depois da execução, confira os arquivos gerados:

```bash
ls -lh data/output
```

Para inspecionar rapidamente um CSV:

```bash
head -n 5 data/output/*_mediapipe.csv
```

Também foi preparado um script auxiliar de validação para checar CLI, testes funcionais e consistência básica dos CSVs, incluindo colunas esperadas, frames e contagem de keypoints. [1]

## Observações

- O modelo do MediaPipe deve estar disponível em `models/mediapipe/pose_landmarker.task`. [1]
- Nem todos os backends de pose possuem a mesma semântica de keypoints, então comparações entre modelos devem considerar diferenças de número de landmarks e convenções anatômicas. [3][4][5]
- Em ambientes sem CUDA, use `--device cpu`. [1]

