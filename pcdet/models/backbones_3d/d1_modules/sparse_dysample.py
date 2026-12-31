"""Sparse LP adaptation of DySample+ (Liu et al., ICCV 2023).

The input BEVs have unique [batch, y, x] indices. Only the projected union
is queried. No dense feature map or additional sparse convolution is needed.
"""
import torch
from torch import nn

from ....utils.spconv_utils import spconv


def _keys(indices, height, width, scale=1):
    batch, y, x = indices.long().unbind(1)
    return (batch * height + y * scale) * width + x * scale


def _corners(sorted_keys, order, height, width, batch, xy):
    """Return source rows and masked bilinear weights for [N, G, 2] points."""
    floor = xy.floor()
    dx, dy = (xy - floor).unbind(-1)
    x, y = floor.long().unbind(-1)
    xs = torch.stack((x, x + 1, x, x + 1), -1)
    ys = torch.stack((y, y, y + 1, y + 1), -1)
    weights = torch.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), -1)
    key = (batch[:, None, None] * height + ys) * width + xs
    pos = torch.searchsorted(sorted_keys, key).clamp_max(len(order) - 1)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height) & (sorted_keys[pos] == key)
    return order[pos], weights * valid


class ChannelGain(nn.Module):
    # adam_onecycle collects parameters from leaf modules.
    def __init__(self, channels, initial):
        super().__init__()
        self.weight = nn.Parameter(torch.full((channels,), float(initial)))

    def forward(self, x):
        return x * self.weight


class SparseDySample(nn.Module):
    def __init__(self, channels, scale, groups, gain, single_gain):
        super().__init__()
        if groups < 1 or channels % groups:
            raise ValueError('D1 channel count must be divisible by the group count')
        self.scale, self.groups = scale, groups
        self.single_gain = single_gain
        outputs = 2 * groups * scale**2
        self.offset = nn.Linear(channels, outputs)
        self.scope = nn.Linear(channels, outputs, bias=False)
        nn.init.normal_(self.offset.weight, std=0.001)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.scope.weight)
        self.gain = ChannelGain(channels, gain)

    def forward(self, source, queries):
        values = source.features
        channels = values.size(1)
        if not len(values) or not len(queries):
            return values.new_zeros((len(queries), channels))
        height, width = map(int, source.spatial_shape)
        keys, order = _keys(source.indices, height, width).sort()
        batch, y, x = queries.long().unbind(1)
        s, g = self.scale, self.groups
        # Strided, symmetrically padded convolutions share the origin. Use q/s
        # instead of the half-pixel shift used in image resizing.
        base = torch.stack((x, y), -1).float()[:, None, :] / s
        fixed_rows, fixed_w = _corners(keys, order, height, width, batch, base)
        parent = fixed_rows[:, 0, 0]
        has_parent = fixed_w[:, 0, 0] > 0
        phase = (y % s) * s + x % s
        aligned = has_parent & (phase == 0)

        # 1x1 LP projections on native coarse rows. Select the pixel-shuffle
        # phase directly, with channel order [axis, group, sub_y, sub_x].
        delta = self.offset(values).float() * (0.5 * self.scope(values).float().sigmoid())
        delta = delta.view(-1, 2, g, s*s).permute(0, 3, 2, 1)[parent, phase]
        # A missing parent cannot predict offsets. Use the remaining fixed support.
        fixed_single = (fixed_w > 0).sum(-1) == 1
        movable = has_parent & (aligned | ~fixed_single[:, 0])
        xy = base + delta * movable[:, None, None]
        rows, weights = _corners(keys, order, height, width, batch, xy)
        mass = weights.sum(-1)
        single = (weights > 0).sum(-1) == 1
        # Never move an existing anchor to a lone unrelated point. Keep the
        # derivative at exact grid points when the original anchor is sampled.
        lost_anchor = ((rows != parent[:, None, None]) & (weights > 0)).any(-1)
        fallback = (aligned[:, None] & ((mass < 1e-6) | (single & lost_anchor)))
        weak = ~aligned[:, None] & single & (mass >= 1e-6)
        fixed = (fallback | weak).unsqueeze(-1)
        rows = torch.where(fixed, fixed_rows, rows)
        weights = torch.where(fixed, fixed_w, weights)
        total = weights.sum(-1, keepdim=True)
        weights = weights / total.clamp_min(1e-6) * (total >= 1e-6)
        groups = torch.arange(g, device=values.device)[None, :, None]
        corners = values.view(-1, g, channels // g)[rows, groups]
        sampled = (corners * weights.unsqueeze(-1)).sum(2)
        sampled = torch.where(weak[..., None], sampled * self.single_gain, sampled)
        sampled = sampled.reshape(-1, channels)
        return torch.where(aligned[:, None], sampled, self.gain(sampled)).to(values.dtype)


class SparseDySampleFusion(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.c5 = SparseDySample(channels, 2, cfg.GROUPS, cfg.C5_GAIN, cfg.SINGLE_CORNER_GAIN)
        self.c6 = SparseDySample(channels, 4, cfg.GROUPS, cfg.C6_GAIN, cfg.SINGLE_CORNER_GAIN)

    def forward(self, c4, c5, c6):
        h, w = map(int, c4.spatial_shape)
        keys = [_keys(bev.indices, h, w, scale) for bev, scale in zip((c4, c5, c6), (1, 2, 4))]
        union, inverse = torch.unique(torch.cat(keys), sorted=True, return_inverse=True)
        by = torch.div(union, w, rounding_mode='floor')
        indices = torch.stack((torch.div(by, h, rounding_mode='floor'), by % h, union % w), 1).int()
        fine = c4.features.new_zeros((len(union), c4.features.size(1)))
        fine = fine.index_copy(0, inverse[:len(c4.indices)], c4.features)
        fused = fine + self.c5(c5, indices) + self.c6(c6, indices)
        return spconv.SparseConvTensor(fused, indices, c4.spatial_shape, c4.batch_size)
