"""Sparse dual-resolution detection inspired by HigherHRNet (Cheng et al., CVPR 2020).

Reference: HRNet/HigherHRNet-Human-Pose-Estimation, aa23881492ff, W32-512.
The C3 lateral, sparse support and two 3D box decoders are VoxelNeXt adaptations.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from ...utils.spconv_utils import spconv
from .voxelnext_head_maxpool import VoxelNeXtHeadMaxPool


class SparseBasicBlock2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path = spconv.SparseSequential(
            spconv.SubMConv2d(channels, channels, 3, padding=1, bias=False, indice_key='c2_res'),
            nn.BatchNorm1d(channels), nn.ReLU(),
            spconv.SubMConv2d(channels, channels, 3, padding=1, bias=False, indice_key='c2_res'),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x):
        y = self.path(x)
        return y.replace_feature(F.relu(y.features + x.features))


def merge_c3(up, c3, project):
    """Sum in height and take the union in (batch, y, x), in scene order."""
    h, w = up.spatial_shape
    if list(c3.spatial_shape[1:]) != [h, w] or up.batch_size != c3.batch_size:
        raise ValueError('C3 and deconvolution must share the same BEV grid')

    def keys(indices):
        return (indices[:, 0] * h + indices[:, -2]) * w + indices[:, -1]

    c3_keys, inv = torch.unique(keys(c3.indices), return_inverse=True)
    pooled = c3.features.new_zeros((c3_keys.numel(), c3.features.size(1)))
    pooled.index_add_(0, inv, c3.features)
    all_keys, rows = torch.unique(torch.cat((keys(up.indices), c3_keys)), sorted=True, return_inverse=True)
    merged = up.features.new_zeros((all_keys.numel(), up.features.size(1)))
    n = up.features.size(0)
    merged.index_add_(0, rows[:n], up.features)
    if c3_keys.numel():
        merged.index_add_(0, rows[n:], project(pooled).to(merged.dtype))
    by = torch.div(all_keys, w, rounding_mode='floor')
    coords = torch.stack((torch.div(by, h, rounding_mode='floor'), by % h, all_keys % w), dim=1)
    return spconv.SparseConvTensor(merged, coords.int(), [h, w], up.batch_size)


class HigherResolution(nn.Module):
    def __init__(self, channels, classes, cfg):
        super().__init__()
        self.upsample = spconv.SparseSequential(
            spconv.SparseConvTranspose2d(channels + classes, channels, 4, stride=2,
                                         padding=1, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(),
        )
        # A shared 1x1 projection. Normalize the height sum before adding it to the BN path.
        self.project = nn.Sequential(nn.Linear(cfg.C3_CHANNELS, channels, bias=False),
                                     nn.BatchNorm1d(channels))
        self.blocks = nn.Sequential(*(SparseBasicBlock2D(channels) for _ in range(cfg.NUM_BASIC_BLOCKS)))
        for module in self.modules():
            if isinstance(module, (spconv.SubMConv2d, spconv.SparseConvTranspose2d, nn.Linear)):
                nn.init.normal_(module.weight, std=0.001)

    def forward(self, coarse, logits, c3):
        # As in CAT_OUTPUT, pass raw predictions and allow gradients into the coarse head.
        x = coarse.replace_feature(torch.cat((coarse.features, logits), dim=1))
        return self.blocks(merge_c3(self.upsample(x), c3, self.project))


def fuse_heatmaps(coarse, coarse_prob, fine, fine_prob):
    """Interpolate probabilities and valid support together, then average supported levels."""
    # Only C+1 score/mask planes are dense. The 128-channel feature paths remain sparse.
    h, w = coarse.spatial_shape
    scores = coarse_prob.new_zeros((coarse.batch_size, h, w, coarse_prob.size(1) + 1))
    scores[tuple(coarse.indices.long().T)] = F.pad(coarse_prob, (0, 1), value=1.)
    up = F.interpolate(scores.permute(0, 3, 1, 2), size=list(fine.spatial_shape),
                       mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    samples = up[tuple(fine.indices.long().T)]
    support = samples[:, -1:]
    interp = samples[:, :-1] / support.clamp_min(1e-6)
    return torch.where(support > 0, (fine_prob + interp) * 0.5, fine_prob)


def joint_maxpool(boxes, scores, labels, cell_sizes, kernels, limit):
    """Class-wise local maxima in decoded metric coordinates, shared by both strides.

    Pairwise comparisons are bounded by 2*topk. They also handle two candidates
    in the exact same cell, which is not a valid sparse convolution input.
    """
    keep = []
    for cls, (size, kernel) in enumerate(zip(cell_sizes, kernels)):
        rows = torch.where(labels == cls)[0]
        if rows.numel() == 0:
            continue
        rows = rows[torch.sort(scores[rows], descending=True, stable=True).indices]
        xy = boxes[rows, :2]
        grid = ((xy - xy.amin(0)) / size).round().int()
        near = (grid[:, None] - grid[None, :]).abs().amax(2) <= kernel // 2
        # Earlier rows have higher scores. Equal scores prefer the first candidate.
        keep.append(rows[~near.tril(diagonal=-1).any(1)])
    if not keep:
        return labels.new_empty(0)
    rows = torch.cat(keep)
    return rows[torch.sort(scores[rows], descending=True, stable=True).indices[:limit]]


class VoxelNeXtHeadC2HigherHRNet(VoxelNeXtHeadMaxPool):
    def __init__(self, model_cfg, input_channels, **kwargs):
        super().__init__(model_cfg=model_cfg, input_channels=input_channels, **kwargs)
        cfg = model_cfg.C2
        self.higher = None
        if not cfg.ENABLED:
            return
        if (self.feature_map_stride != 8 or not self.iou_branch or not self.maxpool_per_class
                or self.class_names_each_head != [list(self.class_names)]):
            raise ValueError('C2 expects a single stride-8 classwise MaxPool head with IoU in dataset order')
        self.higher = HigherResolution(input_channels, self.num_class, cfg)
        fine_cfg = deepcopy(model_cfg)
        fine_cfg.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE = 4
        fine_cfg.TARGET_ASSIGNER_CONFIG.GAUSSIAN_RADIUS_STRIDE = self.feature_map_stride
        self.fine = VoxelNeXtHeadMaxPool(model_cfg=fine_cfg, input_channels=input_channels, **kwargs)
        self.fine_weight = cfg.FINE_LOSS_WEIGHT

    def forward(self, data_dict):
        if self.higher is None:
            return super().forward(data_dict)
        if (data_dict['multi_scale_3d_strides']['x_conv3'] != 4 or
                data_dict['encoded_spconv_tensor_stride'] != 8):
            raise ValueError('C2 expects C3 stride 4 and final BEV stride 8')
        coarse = data_dict['encoded_spconv_tensor']
        c3 = data_dict['multi_scale_3d_features']['x_conv3']
        if not self.training and coarse.features.size(0) == 0:
            # spconv cannot run the transposed convolution on an entirely empty batch.
            data_dict['final_box_dicts'] = [dict(
                pred_boxes=coarse.features.new_empty((0, 7)), pred_scores=coarse.features.new_empty(0),
                pred_labels=coarse.indices.new_empty(0, dtype=torch.long),
            ) for _ in range(coarse.batch_size)]
            return data_dict
        if self.training:
            # Sparse target assignment concatenates the heatmap rows in scene order.
            order = torch.sort(coarse.indices[:, 0], stable=True).indices
            coarse = spconv.SparseConvTensor(coarse.features[order], coarse.indices[order],
                                             coarse.spatial_shape, coarse.batch_size)
            super().forward(dict(encoded_spconv_tensor=coarse, gt_boxes=data_dict['gt_boxes']))
            logits = self.forward_ret_dict['pred_dicts'][0]['hm']
            fine = self.higher(coarse, logits, c3)
            self.fine(dict(encoded_spconv_tensor=fine, gt_boxes=data_dict['gt_boxes']))
        else:
            pred8 = self.heads_list[0](coarse)
            fine = self.higher(coarse, pred8['hm'], c3)
            pred4 = self.fine.heads_list[0](fine)
            data_dict['final_box_dicts'] = self.decode(coarse, pred8, fine, pred4)
        return data_dict

    def get_loss(self):
        loss8, metrics = super().get_loss()
        if self.higher is None:
            return loss8, metrics
        loss4, fine_metrics = self.fine.get_loss()
        total = loss8 + self.fine_weight * loss4
        metrics.update({'c2_fine_' + name: value for name, value in fine_metrics.items()})
        metrics.update(c2_coarse_loss=loss8.detach(), rpn_loss=total.item())
        return total, metrics

    def _candidates(self, head, x, pred, probs, batch):
        post = self.model_cfg.POST_PROCESSING
        rows = torch.where(x.indices[:, 0] == batch)[0]
        flat = probs[rows].flatten()
        scores, ids = flat.topk(min(flat.numel(), post.MAX_OBJ_PER_SAMPLE))
        valid = scores > post.SCORE_THRESH
        scores, ids = scores[valid], ids[valid]
        labels = ids % self.num_class
        rows = rows[torch.div(ids, self.num_class, rounding_mode='floor')]
        fields = {k: pred[k][rows].float() for k in ('center', 'center_z', 'dim', 'rot')}
        boxes = head._get_predicted_boxes(fields, x.indices[rows, 1:])
        quality = ((pred['iou'][rows, 0].float() + 1) * 0.5).clamp(0, 1)
        power = scores.new_tensor(self.rectifier)[labels]
        scores = scores.pow(1 - power) * quality.pow(power)
        bounds = boxes.new_tensor(post.POST_CENTER_LIMIT_RANGE)
        valid = ((boxes[:, :3] >= bounds[:3]) & (boxes[:, :3] <= bounds[3:])).all(1)
        valid &= torch.isfinite(boxes).all(1) & (scores > post.SCORE_THRESH)
        return boxes[valid], scores[valid], labels[valid]

    def decode(self, coarse, pred8, fine, pred4):
        prob8 = pred8['hm'].float().sigmoid()
        prob4 = fuse_heatmaps(coarse, prob8, fine, pred4['hm'].float().sigmoid())
        results = []
        for batch in range(coarse.batch_size):
            # Offset units differ. Decode separately before pooling the joint candidates.
            high = self._candidates(self.fine, fine, pred4, prob4, batch)
            low = self._candidates(self, coarse, pred8, prob8, batch)
            boxes, scores, labels = (torch.cat(pair) for pair in zip(high, low))
            keep = joint_maxpool(boxes, scores, labels, self.voxel_size_list, self.kernel_size_list,
                                 self.model_cfg.POST_PROCESSING.MAX_OBJ_PER_SAMPLE)
            results.append(dict(pred_boxes=boxes[keep], pred_scores=scores[keep], pred_labels=labels[keep] + 1))
        return results
