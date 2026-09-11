#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
DATASET=${1:?usage: scripts/test.sh <L3D|L3D-2K|P2ILF> [model_path]}
MODEL=${2:-experiments/$DATASET/best_path.pth}
CUDA_VISIBLE_DEVICES=${GPUS:-0} python test.py \
  --data_path "${DATA_ROOT:-datasets/$DATASET}" \
  --model_path "$MODEL" \
  --split test
