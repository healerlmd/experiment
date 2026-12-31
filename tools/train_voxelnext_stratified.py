"""Validate a matching baseline checkpoint and launch one C5 fine-tune."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file
from pcdet.models.backbones_3d.spconv_backbone_voxelnext_stratified import VoxelResBackBone8xVoxelNeXtStratified


DEFAULT_CHECKPOINT = ROOT / 'output/osdar23_models/voxelnext_maxpool_classwise_x1536/iou_maxpool_160ep/ckpt/checkpoint_epoch_160.pth'


def validate_checkpoint(cfg, checkpoint_path):
    """Read only, including on machines without CUDA."""
    if not checkpoint_path.is_file():
        raise ValueError('Baseline checkpoint does not exist: {}'.format(checkpoint_path))
    sizes = [p.VOXEL_SIZE for p in cfg.DATA_CONFIG.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels']
    if len(sizes) != 1:
        raise ValueError('Expected exactly one voxelization processor')
    voxel_size = np.asarray(sizes[0])
    extent = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
    grid_size = np.round((extent[3:] - extent[:3]) / voxel_size).astype(np.int64)
    features = cfg.MODEL.VFE.get('OUT_CHANNELS', len(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list))
    model = VoxelResBackBone8xVoxelNeXtStratified(
        cfg.MODEL.BACKBONE_3D, features, grid_size, voxel_size=voxel_size)
    checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
    state = checkpoint.get('model_state', {})
    baseline = {key[len('backbone_3d.'):]: value for key, value in state.items() if key.startswith('backbone_3d.')}
    target = model.state_dict()
    prefix = 'conv5.stratified_attention.'
    missing = [key for key in target if not key.startswith(prefix) and key not in baseline]
    mismatched = [key for key in baseline if key not in target or baseline[key].shape != target[key].shape]
    if missing or mismatched:
        raise ValueError('Baseline backbone mismatch. Missing {}. Incompatible {}.'.format(missing, mismatched))
    model.load_state_dict(baseline, strict=False)
    # The default run has a saved complete configuration. Check VFE/head/data
    # as well, since matching backbone shapes alone cannot establish compatibility.
    saved_path = checkpoint_path.parent.parent / 'voxelnext_maxpool_classwise_x1536.yaml'
    if saved_path.is_file():
        saved = cfg_from_yaml_file(str(saved_path), EasyDict())
        for name in ('VFE', 'DENSE_HEAD', 'POST_PROCESSING'):
            if saved.MODEL[name] != cfg.MODEL[name]:
                raise ValueError('Saved baseline configuration differs in MODEL.{}'.format(name))
        for name in ('DATA_CONFIG', 'CLASS_NAMES'):
            if saved[name] != cfg[name]:
                raise ValueError('Saved baseline configuration differs in {}'.format(name))
    print('Baseline checkpoint {}'.format(checkpoint_path))
    print('Baseline epoch {}'.format(checkpoint.get('epoch', 'unknown')))
    print('All {} original backbone tensors match'.format(len(baseline)))
    print('New attention parameters {}'.format(sum(p.numel() for p in model.conv5.stratified_attention.parameters())))
    print('Single fine-tune, {} epochs, peak learning rate {}'.format(
        cfg.OPTIMIZATION.NUM_EPOCHS, cfg.OPTIMIZATION.LR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--check-only', action='store_true', help='Check configuration and weights without starting training')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--extra_tag', default='c5_stratified_finetune160_bs4')
    parser.add_argument('--ckpt_save_interval', type=int, default=1)
    parser.add_argument('--max_ckpt_save_num', type=int, default=10,
                        help='Retained epoch checkpoints; latest_model.pth is additional')
    args = parser.parse_args()
    if args.ckpt_save_interval <= 0 or args.max_ckpt_save_num <= 0:
        parser.error('Checkpoint interval and retained checkpoint count must be positive')
    checkpoint_path = args.checkpoint.expanduser().resolve()
    os.chdir(str(ROOT / 'tools'))
    cfg_file = 'cfgs/osdar23_models/voxelnext_stratified.yaml'
    cfg = cfg_from_yaml_file(cfg_file, EasyDict())
    try:
        validate_checkpoint(cfg, checkpoint_path)
    except ValueError as error:
        parser.error(str(error))
    print('Batch size per GPU {}'.format(cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU))
    print('Save every {} epoch(s), retain {} epoch checkpoints plus latest_model.pth'.format(
        args.ckpt_save_interval, args.max_ckpt_save_num))
    if args.check_only:
        return
    if not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Configuration and checkpoint checks passed, but training was not started.')
    sys.argv = [str(ROOT / 'tools/train.py'), '--cfg_file', cfg_file,
                '--pretrained_model', str(checkpoint_path), '--workers', str(args.workers),
                '--epochs', str(cfg.OPTIMIZATION.NUM_EPOCHS),
                '--batch_size', str(cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU),
                '--ckpt_save_interval', str(args.ckpt_save_interval),
                '--max_ckpt_save_num', str(args.max_ckpt_save_num),
                '--extra_tag', args.extra_tag, '--fix_random_seed']
    runpy.run_path(str(ROOT / 'tools/train.py'), run_name='__main__')


if __name__ == '__main__':
    main()
