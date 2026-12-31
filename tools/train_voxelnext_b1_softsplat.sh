#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

name=voxelnext_b1_softsplat
tag=existing_160ep_bs4
ckpt_dir="../output/osdar23_models/$name/$tag/ckpt"
# train.py automatically resumes when it finds any .pth in the run directory.
if compgen -G "$ckpt_dir/*.pth" > /dev/null; then
    echo "Existing B1 weights in $ckpt_dir. Use train.py with an explicit --ckpt to resume." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
exec /root/miniconda3/envs/voxelnext/bin/python train.py \
  --cfg_file "cfgs/osdar23_models/$name.yaml" --extra_tag "$tag" \
  --batch_size 4 --epochs 160 --workers 4 --fix_random_seed \
  --ckpt_save_interval 1 --max_ckpt_save_num 15
