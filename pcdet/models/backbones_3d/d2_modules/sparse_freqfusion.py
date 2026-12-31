"""Sparse BEV adaptation of Chen et al., FreqFusion (TPAMI 2024).

Reference: Linwei-Chen/FreqFusion @ 84cf2270dd51, mmdetection/mmdet/models/necks
(FreqFusion.py and fpn_carafe.py, Apache-2.0). Independent PyTorch implementation.
Each level stores unique [batch, y, x] rows. Only the integer lookup is grid-sized.
"""
import torch
from torch import nn
from torch.nn import functional as F

from ....utils.spconv_utils import spconv


def _gather(features, rows):
    # -1 denotes a missing site, including when the entire source is empty.
    return torch.cat((features, features.new_zeros((1, features.size(1)))))[rows]


class _Grid:
    def __init__(self, coords, shape, batch_size):
        self.coords = coords.long()
        self.h, self.w = map(int, shape)
        self.batch_size = batch_size
        self.index = self.coords.new_full((batch_size, self.h, self.w), -1)
        self.index[tuple(self.coords.T)] = torch.arange(len(coords), device=coords.device)

    def lookup(self, batch, y, x):
        valid = (y >= 0) & (y < self.h) & (x >= 0) & (x < self.w)
        rows = self.index[batch, y.clamp(0, self.h - 1), x.clamp(0, self.w - 1)]
        return rows.masked_fill(~valid, -1)

    def window(self, kernel, dilation=1, queries=None):
        b, y, x = (self.coords if queries is None else queries).unbind(1)
        k = torch.arange(kernel * kernel, device=b.device)
        dy = (torch.div(k, kernel, rounding_mode='floor') - kernel // 2) * dilation
        dx = (k % kernel - kernel // 2) * dilation
        return self.lookup(b[:, None], y[:, None] + dy, x[:, None] + dx)


def _union(fine, coarse):
    h, w = map(int, fine.spatial_shape)
    if fine.batch_size != coarse.batch_size or list(coarse.spatial_shape) != [(h+1)//2, (w+1)//2]:
        raise ValueError('D2 expects adjacent stride-2 BEV levels from the same batch')
    keys = []
    for tensor, scale in ((fine, 1), (coarse, 2)):
        b, y, x = tensor.indices.long().unbind(1)
        keys.append((b * h + y * scale) * w + x * scale)
    key, inverse = torch.unique(torch.cat(keys), sorted=True, return_inverse=True)
    by = torch.div(key, w, rounding_mode='floor')
    coords = torch.stack((torch.div(by, h, rounding_mode='floor'), by % h, key % w), 1)
    return _Grid(coords, (h, w), fine.batch_size), inverse[:len(fine.indices)]


def _weights(logits, rows, window):
    # Mask before softmax so a very large logit at a hole cannot suppress valid sites.
    valid = rows >= 0
    scores = logits.float().masked_fill(~valid, torch.finfo(torch.float32).min)
    weights = scores.softmax(-1) * window.float() * valid
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)


def _reassemble(features, rows, weights):
    patches = _gather(features, rows)
    return torch.bmm(weights.to(patches.dtype).unsqueeze(1), patches).squeeze(1)


def _sample(grid, features, delta, supported):
    """Resample the already reassembled fine-grid values in independent channel groups."""
    b, y, x = grid.coords.unbind(1)
    # One unit of learned displacement on the parent grid spans two output cells.
    xy = torch.stack((x, y), 1)[:, None].float() + 2 * delta.float()
    floor = xy.floor()
    dx, dy = (xy - floor).unbind(-1)
    x0, y0 = floor.long().unbind(-1)
    rows = grid.lookup(b[:, None, None], torch.stack((y0, y0, y0+1, y0+1), -1),
                       torch.stack((x0, x0+1, x0, x0+1), -1))
    weights = torch.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), -1)
    weights = weights * ((rows >= 0) & supported[rows.clamp_min(0)])
    mass = weights.sum(-1, keepdim=True)
    groups = delta.size(1)
    grouped = features.reshape(len(features), groups, features.size(1)//groups)
    corners = grouped[rows.clamp_min(0), torch.arange(groups, device=rows.device)[None, :, None]]
    interp = (corners * (weights / mass.clamp_min(1e-6)).to(features.dtype)[..., None]).sum(2)
    return torch.where(mass >= 1e-6, interp, grouped).flatten(1)


class _SceneNorm(nn.Module):
    """GroupNorm over active positions and eight channels per group, per scene."""
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x, grid):
        batch = grid.coords[:, 0]
        groups = x.size(1) // 8
        v = x.float().reshape(len(x), groups, 8)
        count = v.new_zeros(grid.batch_size).index_add_(0, batch, v.new_full((len(x),), 8))

        def mean(values):
            sums = v.new_zeros((grid.batch_size, groups)).index_add_(0, batch, values.sum(2))
            return (sums / count[:, None].clamp_min(1))[batch, :, None]

        centered = v - mean(v)
        normed = centered * torch.rsqrt(mean(centered.square()) + 1e-5)
        return normed.flatten(1) * self.weight + self.bias


def _conv3(in_channels, out_channels, kernel_generator=False):
    # Sparse 3x3 cross-correlation, patch order [dy, dx, channel]. Match the
    # reference's outer init_weights(), including its reset of sampler weights.
    layer = nn.Linear(9 * in_channels, out_channels)
    if kernel_generator:
        nn.init.normal_(layer.weight, std=0.001)
    else:
        nn.init.xavier_uniform_(layer.weight.view(out_channels, in_channels, 3, 3))
    nn.init.zeros_(layer.bias)
    return layer


class _OffsetBranch(nn.Module):
    def __init__(self, channels, groups, phases, dilation):
        super().__init__()
        self.dilation = dilation
        self.norm = _SceneNorm(channels)
        self.offset = _conv3(channels + 8, 2 * groups * phases)
        self.scope = _conv3(channels + 8, 2 * groups * phases)

    def forward(self, features, grid, neighbors):
        normalized = self.norm(features, grid)
        rows = grid.window(3, self.dilation)
        rows = torch.cat((rows[:, :4], rows[:, 5:]), 1)
        similarity = F.cosine_similarity(normalized[:, None], _gather(normalized, rows), dim=-1)
        patches = _gather(torch.cat((normalized, similarity), 1), neighbors).flatten(1)
        return self.offset(patches), self.scope(patches)


class FreqFusionBlock(nn.Module):
    """One 2x top-down fusion. Kernel generators are shared across both input levels."""
    def __init__(self, channels, cfg):
        super().__init__()
        self.groups = cfg.GROUPS
        self.low, self.high = cfg.LOWPASS_KERNEL, cfg.HIGHPASS_KERNEL
        if cfg.COMPRESS_RATIO <= 0:
            raise ValueError('D2 requires a positive compression ratio')
        compressed = 2 * channels // cfg.COMPRESS_RATIO
        if (compressed < 8 or compressed % 8 or self.groups < 1 or channels % self.groups
                or compressed % self.groups or cfg.SIM_DILATION < 1):
            raise ValueError('Invalid D2 compressed channels, groups or dilation')
        for name, size in (('low_window', self.low), ('high_window', self.high)):
            if size < 1 or size % 2 == 0:
                raise ValueError('D2 requires odd, positive filter sizes')
            window = torch.hamming_window(size, periodic=False)
            self.register_buffer(name, torch.outer(window, window).flatten())
        self.fine_proj = nn.Linear(channels, compressed)
        self.coarse_proj = nn.Linear(channels, compressed)
        for layer in (self.fine_proj, self.coarse_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.alpf = _conv3(compressed, self.low**2, True)
        self.ahpf = _conv3(compressed, self.high**2, True)
        self.fine_offset = _OffsetBranch(compressed, self.groups, 1, cfg.SIM_DILATION)
        self.coarse_offset = _OffsetBranch(compressed, self.groups, 4, cfg.SIM_DILATION)

    def forward(self, fine, coarse):
        out, fine_rows = _union(fine, coarse)
        fg = _Grid(fine.indices, fine.spatial_shape, fine.batch_size)
        cg = _Grid(coarse.indices, coarse.spatial_shape, coarse.batch_size)
        b, y, x = out.coords.unbind(1)
        parents = torch.stack((b, torch.div(y, 2, rounding_mode='floor'),
                               torch.div(x, 2, rounding_mode='floor')), 1)
        patch_f, patch_c = fg.window(3), cg.window(3)
        high_rows = patch_f if self.high == 3 else fg.window(self.high)
        low_rows = cg.window(self.low, queries=parents)

        def expand(v):
            return v.new_zeros((len(b), v.size(1))).index_copy(0, fine_rows, v)

        # Enhanced initial fusion: sharpen compressed fine features, then use
        # their ALPF to transfer coarse kernel predictions onto the union.
        hf = self.fine_proj(fine.features)
        lc = self.coarse_proj(coarse.features)
        high_logits = self.ahpf(_gather(hf, patch_f).flatten(1))
        initial = _weights(high_logits, high_rows, self.high_window)
        hf = 2 * hf - _reassemble(hf, high_rows, initial)
        low_logits = expand(self.alpf(_gather(hf, patch_f).flatten(1)))
        initial = _weights(low_logits, low_rows, self.low_window)
        coarse_patches = _gather(lc, patch_c).flatten(1)
        low_logits = low_logits + _reassemble(self.alpf(coarse_patches), low_rows, initial)
        low_mask = _weights(low_logits, low_rows, self.low_window)
        high_logits = high_logits + _reassemble(self.ahpf(coarse_patches), low_rows, low_mask)[fine_rows]
        high_mask = _weights(high_logits, high_rows, self.high_window)

        # Final fusion. A self-only high-pass neighborhood contributes zero detail.
        detail = fine.features - _reassemble(fine.features, high_rows, high_mask)
        smooth = _reassemble(coarse.features, low_rows, low_mask)
        fine_delta, fine_scope = self.fine_offset(hf, fg, patch_f)
        coarse_delta, coarse_scope = self.coarse_offset(lc, cg, patch_c)
        parent = low_rows[:, self.low**2 // 2]
        row = torch.arange(len(b), device=b.device)
        phase = (y % 2) * 2 + x % 2

        def combine(f, c):
            # Direct pixel-unshuffle phase selection, order [axis, group, sy, sx].
            phases = _gather(c, parent).reshape(len(b), 2 * self.groups, 4)
            return expand(f) + phases[row, :, phase]

        shift = combine(fine_delta, coarse_delta) * combine(fine_scope, coarse_scope).sigmoid()
        delta = shift.reshape(len(b), 2, self.groups).transpose(1, 2)
        aligned = _sample(out, smooth, delta, (low_rows >= 0).any(1))
        fused = expand(fine.features + detail) + aligned
        return spconv.SparseConvTensor(fused.to(fine.features.dtype), out.coords.int(), fine.spatial_shape, fine.batch_size)


class SparseFreqFusion(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.p5 = FreqFusionBlock(channels, cfg)
        self.p4 = FreqFusionBlock(channels, cfg)

    def forward(self, c4, c5, c6):
        return self.p4(c4, self.p5(c5, c6))
