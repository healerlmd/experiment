#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
exec /root/miniconda3/envs/voxelnext/bin/python train.py \
  --cfg_file cfgs/osdar23_models/voxelnext_ptv3.yaml \
  --extra_tag c5_serialized_160ep_bs4 \
  --batch_size 4 --epochs 160 --workers 4 --fix_random_seed \
  --ckpt_save_interval 1 --max_ckpt_save_num 10
