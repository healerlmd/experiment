import torch

from .c1_modules import SparsePointRend
from .voxelnext_head_maxpool import VoxelNeXtHeadMaxPool


class VoxelNeXtHeadC1PointRend(VoxelNeXtHeadMaxPool):
    """One refinement before the original MaxPool train and inference paths."""
    def __init__(self, model_cfg, input_channels, **kwargs):
        super().__init__(model_cfg=model_cfg, input_channels=input_channels, **kwargs)
        cfg = model_cfg.C1
        self.c1 = None
        if cfg.ENABLED:
            self.c1 = SparsePointRend(input_channels, cfg, float(kwargs['point_cloud_range'][2]),
                                      float(kwargs['voxel_size'][2]))
            self.aux_weight = cfg.AUX_WEIGHT

    def forward(self, data_dict):
        if self.c1 is not None:
            if (data_dict['multi_scale_3d_strides']['x_conv3'] != 4 or
                    data_dict['encoded_spconv_tensor_stride'] != 8 or self.feature_map_stride != 8):
                raise ValueError('C1 expects stride-4 C3 and stride-8 BEV')
            bev, logits, rows = self.c1(data_dict['encoded_spconv_tensor'],
                                        data_dict['multi_scale_3d_features']['x_conv3'])
            data_dict['encoded_spconv_tensor'] = bev
            if self.training:
                self.forward_ret_dict.update(c1_logits=logits, c1_rows=rows)
        return super().forward(data_dict)

    def get_loss(self):
        loss, metrics = super().get_loss()
        if self.c1 is not None:
            ret = self.forward_ret_dict
            target = torch.cat(ret['target_dicts']['heatmaps'], dim=1).amax(1, keepdim=True)
            # The parent concatenates targets in scene order, with original row order within scenes.
            order = torch.sort(ret['batch_index'], stable=True).indices
            prob = self.sigmoid(ret['c1_logits'].float())
            aux = self.hm_loss_func(prob[order], target) * self.aux_weight
            loss = loss + aux
            refined = torch.zeros_like(prob, dtype=torch.bool)
            refined[ret['c1_rows']] = True
            positive = target.eq(1)
            coverage = (refined[order] & positive).sum() / positive.sum().clamp_min(1)
            metrics.update(c1_loss=aux.detach(), c1_positive_coverage=coverage,
                           c1_refined_fraction=refined.sum() / max(len(prob), 1), rpn_loss=loss.item())
        return loss, metrics
