"""D2 replaces just the multiscale projection in the OSDaR23 backbone."""
import torch

from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt


class VoxelResBackBone8xVoxelNeXtD2(VoxelResBackBone8xVoxelNeXt):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)
        self.d2 = None
        if model_cfg.D2.ENABLED:
            from .d2_modules import SparseFreqFusion
            channels = self.backbone_channels['x_conv4']
            if model_cfg.get('CHANNELS', [128])[-1] != channels:
                raise ValueError('D2 requires equal C4, C5 and C6 channels')
            # Preserve the random initialization sequence of the original head.
            with torch.random.fork_rng(devices=[]):
                self.d2 = SparseFreqFusion(channels, model_cfg.D2)

    def fuse_multiscale(self, x_conv4, x_conv5, x_conv6):
        if self.d2 is None:
            return super().fuse_multiscale(x_conv4, x_conv5, x_conv6)
        fused = self.d2(self.bev_out(x_conv4), self.bev_out(x_conv5), self.bev_out(x_conv6))
        return fused, x_conv4
