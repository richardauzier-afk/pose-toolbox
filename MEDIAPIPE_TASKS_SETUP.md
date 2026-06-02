# MediaPipe Tasks setup

Este projeto usa a API moderna **MediaPipe Tasks / Pose Landmarker**.

## Baixe o modelo
O setup tenta baixar automaticamente um arquivo `pose_landmarker.task` e salvar em:

```bash
pose-toolbox/models/mediapipe/pose_landmarker.task
```

## Execução

```bash
python src/main.py --video data/input/seu_video.avi --model mediapipe
```
