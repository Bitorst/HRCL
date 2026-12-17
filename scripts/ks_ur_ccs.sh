#!/usr/bin/env bash
# UR+CCS: adds complementary error routing (CED).
# Paper lane: KS_ur_ccs (seed 0, 100 epochs, batch 64, SGD lr 1e-3).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=KS_ur_ccs
RUN=outputs/${TAG}
mkdir -p "${RUN}/logs"
python train.py --ckpt_path "${RUN}" \
  --modality full --dataset KineticSound --num_frame 1 --use_video_frames 3 --fps 1 \
  --batch_size 64 --gpu_ids 0 --modulation Normal --train --gamma 4 --T 4.0 \
  --keep_best_only --epochs 100 --random_seed 0 --ced --ced_start 5 \
  2>&1 | tee "${RUN}/logs/train.log"
python evaluate.py --pattern "${TAG}" --dataset KineticSound --frames 3 --batch_size 16 --save
