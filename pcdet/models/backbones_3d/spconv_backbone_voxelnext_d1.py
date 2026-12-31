"""Replace the C4/C5/C6 projection with sparse DySample+ on the same BEV union."""
import torch

from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt


class VoxelResBackBone8xVoxelNeXtD1(VoxelResBackBone8xVoxelNeXt):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)
        cfg = model_cfg.D1
        self.d1 = None
        if cfg.ENABLED:
            from .d1_modules import SparseDySampleFusion
            channels = self.backbone_channels['x_conv4']
            if model_cfg.get('CHANNELS', [128])[-1] != channels:
                raise ValueError('D1 requires equal C4, C5 and C6 channels')
            # Do not change the downstream head's RNG sequence.
            with torch.random.fork_rng(devices=[]):
                self.d1 = SparseDySampleFusion(channels, cfg)

    def fuse_multiscale(self, x_conv4, x_conv5, x_conv6):
        if self.d1 is None:
            return super().fuse_multiscale(x_conv4, x_conv5, x_conv6)
        fused = self.d1(self.bev_out(x_conv4), self.bev_out(x_conv5), self.bev_out(x_conv6))
        return fused, x_conv4
