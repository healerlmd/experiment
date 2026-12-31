from .softsplat_modules import SparseSoftSplat
from .voxelnext_head_maxpool import VoxelNeXtHeadMaxPool


class VoxelNeXtHeadB1SoftSplat(VoxelNeXtHeadMaxPool):
    """Refine shared_conv output before both the original training and inference paths."""
    def __init__(self, model_cfg, input_channels, **kwargs):
        super().__init__(model_cfg=model_cfg, input_channels=input_channels, **kwargs)
        cfg = model_cfg.B1
        self.b1 = SparseSoftSplat(input_channels, cfg, self.feature_map_stride,
                                  self.point_cloud_range, self.voxel_size) if cfg.ENABLED else None

    def forward(self, data_dict):
        if self.b1 is not None:
            bev, aux, stats = self.b1(data_dict['encoded_spconv_tensor'], data_dict['voxel_coords'],
                                      data_dict['gt_boxes'] if self.training else None)
            data_dict['encoded_spconv_tensor'] = bev
            if self.training:
                self.forward_ret_dict['b1_aux'] = aux
                self.forward_ret_dict['b1_stats'] = stats
        return super().forward(data_dict)

    def get_loss(self):
        loss, metrics = super().get_loss()
        if self.b1 is not None:
            aux = self.forward_ret_dict['b1_aux']
            loss = loss + aux
            metrics.update(self.forward_ret_dict['b1_stats'], b1_loss=aux.item(), rpn_loss=loss.item())
        return loss, metrics
