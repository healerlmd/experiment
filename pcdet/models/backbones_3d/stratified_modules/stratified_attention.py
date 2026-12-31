"""Two C5 attention blocks with dense local and sampled distant keys.

Algorithm reference: Lai et al., Stratified Transformer, CVPR 2022.
https://github.com/JIA-Lab-research/Stratified-Transformer
Reference commit: 140783d3d8e93a27a8724c69fd952fac0645be4d
This implementation uses native PyTorch attention and deterministic grid-cell
representatives instead of the reference CUDA kernels and farthest sampling.
See THIRD_PARTY_LICENSE.md in this directory.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ....utils.spconv_utils import replace_feature, spconv
from .neighbor_search import build_stratified_neighbors, shape3


class ContextualRelativePosition(nn.Module):
    """Separate xyz lookup tables for query, key, and value.

One bin equals one C5 lattice step on its axis. Its metric width is the
corresponding input voxel size times the C5 stride, so anisotropic axes have
distinct quantization widths. Relative integer coordinates are exact.
Embedding leaves expose all parameters to the existing optimizer.
"""
    def __init__(self, channels, large_window_shape):
        super().__init__()
        self.radius = tuple(v - 1 for v in large_window_shape)
        self.tables = nn.ModuleList([nn.Embedding(2 * r + 1, 3 * channels) for r in self.radius])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.02)

    def forward(self, relative_xyz):
        result = None
        for axis, table in enumerate(self.tables):
            value = table(relative_xyz[..., axis] + self.radius[axis])
            result = value if result is None else result + value
        return result


class StratifiedBlock(nn.Module):
    def __init__(self, channels, cfg, voxel_size, shifted):
        super().__init__()
        self.window_shape = shape3(cfg.get('WINDOW_SHAPE', [4, 4, 2]), 'WINDOW_SHAPE')
        self.large_window_shape = shape3(cfg.get('LARGE_WINDOW_SHAPE', [8, 8, 4]), 'LARGE_WINDOW_SHAPE')
        self.sample_shape = shape3(cfg.get('SAMPLE_SHAPE', [2, 2, 2]), 'SAMPLE_SHAPE')
        if any(b < s or b % s for s, b in zip(self.window_shape, self.large_window_shape)):
            raise ValueError('Large windows must be integer multiples of local windows')
        if any(b % s for b, s in zip(self.large_window_shape, self.sample_shape)):
            raise ValueError('Sampling cells must divide large windows')
        if shifted and any(v % 2 for v in self.window_shape + self.large_window_shape):
            raise ValueError('Shifted windows require even dimensions')
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.shifted = shifted
        self.num_heads = int(cfg.get('NUM_HEADS', 4))
        if self.num_heads <= 0 or channels % self.num_heads:
            raise ValueError('C5 channels must be divisible by NUM_HEADS')
        self.head_dim = channels // self.num_heads
        self.query_chunk_size = int(cfg.get('QUERY_CHUNK_SIZE', 256))
        if self.query_chunk_size <= 0:
            raise ValueError('QUERY_CHUNK_SIZE must be positive')
        self.checkpoint_attention = bool(cfg.get('CHECKPOINT', True))
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.relative_position = ContextualRelativePosition(channels, self.large_window_shape)
        self.proj = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * cfg.get('MLP_RATIO', 2.))
        if hidden <= 0:
            raise ValueError('MLP_RATIO must produce a positive hidden dimension')
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))

    def _attention_chunk(self, query, key, value, xyz_query, xyz_all, neighbors):
        valid = neighbors >= 0
        safe = neighbors.clamp_min(0)
        relative = xyz_query[:, None, :] - xyz_all[safe]
        # Unused slots may point outside the query window. They do not index RPE.
        relative = relative.masked_fill(~valid[..., None], 0)
        pos = self.relative_position(relative).reshape(
            query.shape[0], neighbors.shape[1], 3, self.num_heads, self.head_dim)
        pos_q, pos_k, pos_v = pos.unbind(2)
        q = query[:, None].float() * (self.head_dim ** -0.5)
        k = key[safe].float()
        # FP32 logits and softmax remain stable under autocast.
        logits = (q * k).sum(-1) + (q * pos_q.float()).sum(-1) + (k * pos_k.float()).sum(-1)
        logits = logits.masked_fill(~valid[..., None], float('-inf'))
        weights = torch.softmax(logits, dim=1)
        result = (weights[..., None] * (value[safe].float() + pos_v.float())).sum(1)
        return result.reshape(query.shape[0], -1).to(query.dtype)

    def forward(self, features, indices, spatial_shape):
        if features.shape[0] == 0:
            return features
        neighbors = build_stratified_neighbors(
            indices, spatial_shape, self.window_shape, self.large_window_shape,
            self.sample_shape, self.shifted, self.voxel_size)
        # Cloning avoids aliasing the original backbone's later in-place scaling
        # of C5 coordinates, including during checkpoint recomputation.
        xyz = indices[:, [3, 2, 1]].long().clone()
        qkv = self.qkv(self.norm1(features)).reshape(
            features.shape[0], 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(1)
        chunks = []
        for start in range(0, features.shape[0], self.query_chunk_size):
            end = start + self.query_chunk_size
            args = (query[start:end], key, value, xyz[start:end], xyz, neighbors[start:end])
            if self.training and self.checkpoint_attention and query.requires_grad:
                chunks.append(checkpoint(self._attention_chunk, *args))
            else:
                chunks.append(self._attention_chunk(*args))
        update = self.proj(torch.cat(chunks, dim=0))
        out = features + update
        out = out + self.mlp(self.norm2(out))
        # A query with only itself has no context to recover.
        has_context = (neighbors >= 0).sum(1) > 1
        return torch.where(has_context[:, None], out, features)


class SparseStratifiedInteraction(spconv.SparseModule):
    def __init__(self, channels, cfg, voxel_size):
        super().__init__()
        depth = int(cfg.get('DEPTH', 2))
        if depth <= 0:
            raise ValueError('DEPTH must be positive')
        self.blocks = nn.ModuleList([
            StratifiedBlock(channels, cfg, voxel_size, shifted=(i % 2 == 1))
            for i in range(depth)
        ])

    def forward(self, tensor):
        features = tensor.features
        for block in self.blocks:
            features = block(features, tensor.indices, tensor.spatial_shape)
        return replace_feature(tensor, features)
