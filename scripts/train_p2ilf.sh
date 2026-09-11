#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0,1,2,3,4}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc_per_node="$NPROC" train.py \
  --data_path "${DATA_ROOT:-datasets/P2ILF}" \
  --save_dir experiments/P2ILF \
  --epochs 100 --batch_size 1 --lr 1e-4 "$@"
