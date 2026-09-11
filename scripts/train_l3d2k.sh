#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0,1,2,3,4}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc_per_node="$NPROC" train.py \
  --data_path "${DATA_ROOT:-datasets/L3D-2K}" \
  --save_dir experiments/L3D-2K \
  --epochs 100 --batch_size 1 --lr 1e-4 "$@"
