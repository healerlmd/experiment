#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
name=voxelnext_c1_pointrend
tag=c3_160ep_bs4
keep=13
run="../output/osdar23_models/$name/$tag"
python_bin=/root/miniconda3/envs/voxelnext/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" OMP_NUM_THREADS=1
# train.py includes the first epoch (epochs - num_epochs_to_eval) in evaluation.
args=(--cfg_file "cfgs/osdar23_models/$name.yaml" --extra_tag "$tag"
      --batch_size 4 --epochs 160 --workers 4 --fix_random_seed
      --ckpt_save_interval 1 --max_ckpt_save_num "$keep"
      --num_epochs_to_eval "$((keep - 1))")
if [[ $# == 1 && $1 == --check ]]; then
    exec "$python_bin" -c 'from train import parse_config
args, cfg = parse_config()
print(args, cfg.MODEL.DENSE_HEAD.C1)
print("Post-training evaluation epochs", args.epochs - args.num_epochs_to_eval, "through", args.epochs)
print(cfg.ROOT_DIR / "output" / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag)' "${args[@]}"
fi
[[ $# == 0 ]] || { echo 'Only --check is supported' >&2; exit 2; }
# train.py otherwise resumes the newest checkpoint in this directory automatically.
if compgen -G "$run/ckpt/*.pth" >/dev/null; then
    echo "Found C1 weights in $run/ckpt. Use train.py with an explicit --ckpt to resume." >&2
    exit 1
fi
"$python_bin" - "$keep" <<'PY'
import shutil
import sys
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device visible for C1.')
# Allow 107 MiB per checkpoint including latest_model, plus 1 GiB for other writes.
required_mib = (int(sys.argv[1]) + 1) * 107 + 1024
if shutil.disk_usage('../output').free < required_mib * 2**20:
    raise SystemExit(f'C1 needs at least {required_mib} MiB free on the output filesystem.')
PY
exec "$python_bin" train.py "${args[@]}"
