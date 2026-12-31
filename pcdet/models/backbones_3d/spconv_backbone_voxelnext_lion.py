"""Opt-in VoxelNeXt variant. Both switches off delegates to the original backbone."""
from ...utils.spconv_utils import spconv
from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt


class VoxelResBackBone8xVoxelNeXtLION(VoxelResBackBone8xVoxelNeXt):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)
        local = model_cfg.get('LOCAL_GLOBAL_FUSION', {})
        multi = model_cfg.get('MULTI_SCALE_FUSION', {})
        channels = self.backbone_channels['x_conv4']
        for cfg in (local, multi):
            if cfg.get('ENABLED', False) and cfg.get('CHANNELS', channels) != channels:
                raise ValueError('Fusion channels must match Conv4')
        if local.get('ENABLED', False):
            from .lion_modules.local_global_fusion import LocalGlobalFusionBlock
            self.conv4 = spconv.SparseSequential(
                self.conv4[0], self.conv4[1], LocalGlobalFusionBlock(self.conv4[2], channels, local)
            )
        self.multi_scale_fusion = None
        if multi.get('ENABLED', False):
            from .lion_modules.sparse_adaptive_fusion import SparseAdaptiveFusion
            if model_cfg.get('CHANNELS', [128])[-1] != channels:
                raise ValueError('Conv4, Conv5 and Conv6 must have equal channels')
            self.multi_scale_fusion = SparseAdaptiveFusion(channels, multi)

    def forward(self, batch_dict):
        if self.multi_scale_fusion is None:
            return super().forward(batch_dict)

        x = spconv.SparseConvTensor(
            batch_dict['voxel_features'], batch_dict['voxel_coords'].int(),
            self.sparse_shape, batch_dict['batch_size']
        )
        c1 = self.conv1(self.conv_input(x))
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)
        c5 = self.conv5(c4)
        c6 = self.conv6(c5)
        out = self.multi_scale_fusion(self.bev_out(c4), self.bev_out(c5), self.bev_out(c6))
        batch_dict.update({
            'encoded_spconv_tensor': self.shared_conv(self.conv_out(out)),
            'encoded_spconv_tensor_stride': 8,
            'multi_scale_3d_features': {'x_conv1': c1, 'x_conv2': c2, 'x_conv3': c3, 'x_conv4': c4},
            'multi_scale_3d_strides': {'x_conv1': 1, 'x_conv2': 2, 'x_conv3': 4, 'x_conv4': 8},
        })
        return batch_dict
