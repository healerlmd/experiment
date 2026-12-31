"""PTv3 xCPE and pre-norm residual blocks adapted from Pointcept (see LICENSE)."""
import math
from contextlib import nullcontext

import torch
from torch import nn

from ....utils.spconv_utils import spconv
from .serialization import curve_table, serialized_patches


class SerializedAttention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        if heads < 1 or channels % heads:
            raise ValueError('PTv3 requires a positive head count dividing C5 channels')
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)

    def forward(self, features, rows, inverse, allowed):
        patches, size = rows.shape
        channels = features.shape[1]
        qkv = self.qkv(features)[rows].reshape(patches, size, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        with torch.cuda.amp.autocast(enabled=False) if features.is_cuda else nullcontext():
            logits = (q.float() * self.scale) @ k.float().transpose(-2, -1)
            weights = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
            mixed = weights @ v.float()
        restored = mixed.transpose(1, 2).reshape(-1, channels)[inverse]
        return self.proj(restored.to(features.dtype))


class PTv3Block(nn.Module):
    def __init__(self, channels, heads, mlp_ratio):
        super().__init__()
        self.cpe = spconv.SparseSequential(
            spconv.SubMConv3d(channels, channels, 3, padding=1, bias=True, indice_key='ptv3_c5'),
            nn.Linear(channels, channels), nn.LayerNorm(channels),
        )
        self.norm1 = nn.LayerNorm(channels)
        self.attn = SerializedAttention(channels, heads)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))

    def forward(self, tensor, rows, inverse, allowed):
        position = self.cpe(tensor)
        features = tensor.features + position.features
        features = features + self.attn(self.norm1(features), rows, inverse, allowed)
        return position.replace_feature(features + self.mlp(self.norm2(features)))


class SparsePTv3(spconv.SparseModule):
    def __init__(self, channels, cfg, shape_zyx, spacing_xyz):
        super().__init__()
        self.patch_size = cfg.PATCH_SIZE
        self.radius = float(cfg.MAX_DISTANCE_M)
        if self.patch_size < 1 or not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('PTv3 patch size and maximum distance must be positive')
        if not cfg.ORDERS or any(order not in ('hilbert', 'z') for order in cfg.ORDERS):
            raise ValueError('Provide one Hilbert or Z order per PTv3 block')
        if cfg.MLP_RATIO <= 0 or int(channels * cfg.MLP_RATIO) < 1:
            raise ValueError('PTv3 MLP requires a positive hidden width')
        table, self.batch_shift = curve_table(shape_zyx, cfg.ORDERS)
        self.register_buffer('table', table, persistent=False)
        self.register_buffer('spacing', torch.tensor(spacing_xyz[::-1], dtype=torch.float32), persistent=False)
        self.blocks = nn.ModuleList(PTv3Block(channels, cfg.NUM_HEADS, cfg.MLP_RATIO) for _ in cfg.ORDERS)

    @torch.no_grad()
    def distance_mask(self, coords, rows, valid):
        # Subtract integer grid sites before converting differences to metres.
        sites = coords[rows, 1:]
        delta = (sites[:, :, None] - sites[:, None, :]) * self.spacing
        return (delta.square().sum(-1) <= self.radius ** 2) & valid[:, None, :]

    def forward(self, tensor):
        if not len(tensor.indices):
            return tensor
        if tuple(tensor.spatial_shape) != self.table.shape[1:]:
            raise ValueError('PTv3 lookup grid does not match the C5 spatial shape')
        # The inherited backbone later scales the original indices in place for BEV.
        coords = tensor.indices.clone()
        rows, inverse, valid = serialized_patches(
            coords, tensor.batch_size, self.table, self.batch_shift, self.patch_size)
        for block, gather, restore in zip(self.blocks, rows, inverse):
            allowed = self.distance_mask(coords, gather, valid)
            tensor = block(tensor, gather, restore, allowed)
        return tensor
