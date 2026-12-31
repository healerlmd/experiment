#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name=voxelnext_b2_pointgroup
tag=conv3_160ep_bs4
root=../output/osdar23_models
run="$root/$name/$tag"
ckpt="$run/ckpt/checkpoint_epoch_160.pth"
baseline="$root/voxelnext_maxpool_classwise_x1536/iou_maxpool_160ep/eval/eval_all_default/all_epochs/epoch_160/val/result.pkl"
python_bin=/root/miniconda3/envs/voxelnext/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
if [[ ${1:-} == --check ]]; then
    exec "$python_bin" -c '
import sys, test
for mode in ("both", "original", "shifted", "disabled"):
    sys.argv[-1] = mode
    args, cfg = test.parse_config()
    assert cfg.MODEL.BACKBONE_3D.B2.MODE == mode
    print(cfg.TAG, mode)' --cfg_file "cfgs/osdar23_models/$name.yaml" --set MODEL.BACKBONE_3D.B2.MODE both
fi
[[ $# == 0 ]] || { echo 'Only --check is supported' >&2; exit 2; }
[[ -f "$ckpt" ]] || { echo "Missing $ckpt" >&2; exit 1; }
results=()
if [[ -f "$baseline" ]]; then results+=("$baseline"); fi
for mode in both original shifted disabled; do
    # Use the same seed for data loader workers in all four processes.
    "$python_bin" -c 'import torch, test; torch.manual_seed(666); test.main()' \
        --cfg_file "cfgs/osdar23_models/$name.yaml" --extra_tag "$tag" --batch_size 4 --workers 4 \
        --ckpt "$ckpt" --eval_tag "$mode" --set MODEL.BACKBONE_3D.B2.MODE "$mode"
    results+=("$run/eval/epoch_160/val/$mode/result.pkl")
done
"$python_bin" analyze_voxelnext_b2_pointgroup.py "${results[@]}"
