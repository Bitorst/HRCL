#!/usr/bin/env bash
# Concatenation baseline (no UR/CCS/HRSR; gamma=1) for the Table II ablation row.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=KS_concat
RUN=outputs/${TAG}
mkdir -p "${RUN}/logs"
python train.py --ckpt_path "${RUN}" \
  --modality full --dataset KineticSound --num_frame 1 --use_video_frames 3 --fps 1 \
  --batch_size 64 --gpu_ids 0 --modulation Normal --train --gamma 1 --T 4.0 \
  --keep_best_only --epochs 100 --random_seed 0 \
  2>&1 | tee "${RUN}/logs/train.log"
python evaluate.py --pattern "${TAG}" --dataset KineticSound --frames 3 --batch_size 16 --save
