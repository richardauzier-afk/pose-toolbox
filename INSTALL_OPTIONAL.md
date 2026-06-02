# Instalação opcional e observações

O setup principal tenta instalar automaticamente:
- ultralytics
- tensorflow
- tensorflow-hub

## macOS arm64

No macOS Apple Silicon, TensorFlow pode falhar via pip puro. Se isso acontecer, rode manualmente no ambiente já ativado:

```bash
pip install -U setuptools wheel
pip install ultralytics tensorflow tensorflow-hub
bash scripts/download_pose_models.sh
```
