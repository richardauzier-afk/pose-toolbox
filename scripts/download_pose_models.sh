#!/usr/bin/env bash
set -euo pipefail
mkdir -p models/yolo
python - <<'PY2'
from pathlib import Path
from urllib.request import urlretrieve
base = Path('models')
base.mkdir(exist_ok=True)
files = {
    'yolo/yolov8n-pose.pt': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt',
}
for rel, url in files.items():
    dst = base / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        print('download', url)
        urlretrieve(url, dst)
        print('saved', dst)
PY2
