#!/usr/bin/env bash
set -euo pipefail
VIDEO="${1:?Uso: bash scripts/run_all_models.sh <video>}"
shift
EXTRA="${*}"
MODELS=('mediapipe' 'yolov8_pose' 'movenet')
OUT='data/output/'
mkdir -p "$OUT"
for M in "${MODELS[@]}"; do
  python src/main.py --video "$VIDEO" --model "$M" --output "$OUT" $EXTRA
done
