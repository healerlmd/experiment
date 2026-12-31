"""Sparse alignment on the union of VoxelNeXt's stride-8 BEV anchors."""
import torch
from torch import nn

from ....utils.spconv_utils import spconv
from . import LayerScale


def _key(coords, height, width):
    batch, y, x = coords.long().unbind(-1)
    return (batch * height + y) * width + x


def interpolate(bev, features, queries, scale):
    """Masked bilinear interpolation at [batch,y,x] / scale, without densifying."""
    height, width = map(int, bev.spatial_shape)
    batch, y, x = queries.long().unbind(1)
    if not len(features):
        return features.new_zeros((len(queries), features.size(1))), torch.zeros_like(batch, dtype=torch.bool)
    # Integer numerators avoid round-off at exact grid locations.
    dy, dx = y % scale, x % scale
    y0 = torch.div(y, scale, rounding_mode='floor')
    x0 = torch.div(x, scale, rounding_mode='floor')
    ys = torch.stack((y0, y0, y0 + 1, y0 + 1), dim=1)
    xs = torch.stack((x0, x0 + 1, x0, x0 + 1), dim=1)
    weights = torch.stack(((scale - dy) * (scale - dx), (scale - dy) * dx,
                           dy * (scale - dx), dy * dx), dim=1)
    keys, order = _key(bev.indices, height, width).sort()
    query_keys = (batch[:, None] * height + ys) * width + xs
    pos = torch.searchsorted(keys, query_keys).clamp_max(len(keys) - 1)
    valid = (ys < height) & (xs < width) & (keys[pos] == query_keys)
    weights = (weights * valid).float()
    total = weights.sum(dim=1, keepdim=True)
    weights = (weights / total.clamp_min(1)).to(features.dtype)
    return (features[order[pos]] * weights.unsqueeze(-1)).sum(1), total[:, 0] > 0


class SparseAdaptiveFusion(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.scales = tuple(cfg.get('SCALES', [1, 2, 4]))
        if self.scales != (1, 2, 4) or cfg.get('ALIGNMENT', 'bilinear') != 'bilinear':
            raise ValueError('Expected bilinear alignment of strides 8, 16, 32')
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Linear(channels, channels), nn.LayerNorm(channels))
            for _ in self.scales
        )
        hidden = cfg.get('HIDDEN_CHANNELS', 64)
        self.gate = None
        if cfg.get('USE_SCALE_GATE', True):
            self.gate = nn.Sequential(nn.Linear(3 * channels + 3, hidden), nn.LayerNorm(hidden),
                                      nn.ReLU(), nn.Linear(hidden, 3))
        self.output = nn.Linear(channels, channels, bias=False)
        self.scale = LayerScale(cfg.get('LAYER_SCALE_INIT', 0.01)) if cfg.get('USE_RESIDUAL', True) else None

    def forward(self, bev4, bev5, bev6):
        levels = (bev4, bev5, bev6)
        anchors = []
        for bev, stride in zip(levels, self.scales):
            coords = bev.indices.clone()
            coords[:, 1:] *= stride
            anchors.append(coords)
        union, inverse = torch.unique(torch.cat(anchors), dim=0, return_inverse=True)
        rows = inverse.split([len(a) for a in anchors])
        features = [project(bev.features) for project, bev in zip(self.projections, levels)]
        fine = features[0].new_zeros((len(union), features[0].size(1)))
        fine = fine.index_copy(0, rows[0], features[0])
        fine_valid = union.new_zeros(len(union), dtype=torch.bool)
        fine_valid[rows[0]] = True
        mid, mid_valid = interpolate(bev5, features[1], union, 2)
        coarse, coarse_valid = interpolate(bev6, features[2], union, 4)
        mask = torch.stack((fine_valid, mid_valid, coarse_valid), dim=1)
        # Every union site is an exact anchor of at least one level.
        if self.gate is None:
            weights = mask.float() / mask.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            logits = self.gate(torch.cat((fine, mid, coarse, mask.to(fine.dtype)), dim=1))
            weights = logits.float().masked_fill(~mask, -torch.inf).softmax(dim=1)
        w4, w5, w6 = weights.to(fine.dtype).split(1, dim=1)
        out = self.output(w4 * fine + w5 * mid + w6 * coarse)
        if self.scale is not None:
            raw = torch.cat([bev.features for bev in levels])
            residual = raw.new_zeros((len(union), raw.size(1))).index_add_(0, inverse, raw)
            out = residual + self.scale(out)
        return spconv.SparseConvTensor(out, union, bev4.spatial_shape, bev4.batch_size)
