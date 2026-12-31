#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
name=voxelnext_b2_pointgroup
tag=conv3_160ep_bs4
run="../output/osdar23_models/$name/$tag"
if compgen -G "$run/ckpt/*.pth" >/dev/null; then
    echo "Found weights in $run/ckpt. Refusing automatic resume. Use an explicit --ckpt for continuation." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
python_bin=/root/miniconda3/envs/voxelnext/bin/python
args=(--cfg_file "cfgs/osdar23_models/$name.yaml" --extra_tag "$tag"
      --batch_size 4 --epochs 160 --workers 4 --fix_random_seed
      --ckpt_save_interval 1 --max_ckpt_save_num 13)
if [[ ${1:-} == --check ]]; then
    exec "$python_bin" -c 'from train import parse_config; args, cfg = parse_config(); print(args, cfg.MODEL.BACKBONE_3D.B2)' "${args[@]}"
fi
[[ $# == 0 ]] || { echo 'Only --check is supported' >&2; exit 2; }
"$python_bin" - <<'PY'
import shutil, torch, torch_scatter, scipy.spatial
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device visible. Select a GPU before starting B2.')
if shutil.disk_usage('../output').free < (14 * 105 + 1536) * 2**20:
    raise SystemExit('B2 needs 14 checkpoint slots plus 1.5 GiB reserved. Check available space.')
# Detect a missing CUDA scatter kernel before the 20-epoch warmup.
x = torch.ones((2, 1), device='cuda', requires_grad=True)
torch_scatter.scatter_max(x, torch.zeros(2, device='cuda', dtype=torch.long), dim=0)[0].sum().backward()
torch.cuda.synchronize()
PY
exec "$python_bin" train.py "${args[@]}"
