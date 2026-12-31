"""Optional PTv3 interaction after C5, before C6 and BEV fusion."""
from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt


class VoxelResBackBone8xVoxelNeXtPTv3(VoxelResBackBone8xVoxelNeXt):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)
        cfg = model_cfg.get('PTV3', {})
        if not cfg.get('ENABLED', False):
            return
        from .ptv3_modules import SparsePTv3
        voxel_size = kwargs.get('voxel_size')
        if voxel_size is None or len(voxel_size) != 3 or any(v <= 0 for v in voxel_size):
            raise ValueError('PTv3 requires the input voxel size in xyz order')
        spacing = [float(v) * 16 for v in voxel_size]
        # Four padded stride-2 convolutions through C5, including the extra z plane.
        shape = tuple((int(n) + 15) // 16 for n in self.sparse_shape)
        channels = self.conv5[-1].conv2.out_channels
        self.conv5.add_module('ptv3', SparsePTv3(channels, cfg, shape, spacing))
