"""Opt-in C5 Stratified Transformer adaptation with original backbone keys."""
from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt


class VoxelResBackBone8xVoxelNeXtStratified(VoxelResBackBone8xVoxelNeXt):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)
        cfg = model_cfg.get('STRATIFIED_ATTENTION', {})
        if not cfg.get('ENABLED', False):
            return
        from .stratified_modules import SparseStratifiedInteraction
        voxel_size = kwargs.get('voxel_size')
        if voxel_size is None or len(voxel_size) != 3 or any(v <= 0 for v in voxel_size):
            raise ValueError('Enabled C5 attention requires the input voxel_size in xyz order')
        channels = model_cfg.get('CHANNELS', [16, 32, 64, 128, 128])[4]
        c5_spacing = [float(v) * 16 for v in voxel_size]
        self.conv5.add_module('stratified_attention',
                              SparseStratifiedInteraction(channels, cfg, c5_spacing))
