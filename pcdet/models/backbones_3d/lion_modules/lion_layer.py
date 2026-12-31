"""Window ordering and fixed-size groups following LION's v2 mapping.

Reference: happinesslz/LION, lion_backbone_one_stride.py (f7cbdf97).
Coordinates are [batch,z,y,x], window sizes are [x,y,z].
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .mamba import MambaMixer


def group_indices(batch, group_size):
    """Map sorted rows to groups and back, padding within each sample."""
    padded, restore = [], []
    start = offset = 0
    for n in torch.bincount(batch.long()).tolist():
        if not n:
            continue
        length = ((n + group_size - 1) // group_size) * group_size
        idx = torch.arange(length, device=batch.device)
        # Repeat a short sample or borrow the previous group's tail.
        local = idx % n if n < group_size else torch.where(idx < n, idx, idx - group_size)
        padded.append(start + local)
        restore.append(offset + idx[:n])
        start += n
        offset += length
    return torch.cat(padded), torch.cat(restore)


def window_order(indices, spatial_shape, window, direction, shift):
    batch, z, y, x = indices.long().unbind(1)
    dims = list(reversed(spatial_shape))
    xyz = [x, y, z]
    axes = (0, 1, 2) if direction == 'x' else (1, 0, 2)
    if shift:
        xyz = [v + w // 2 for v, w in zip(xyz, window)]
    key = batch
    for i in axes:
        count = (int(dims[i]) + window[i] - 1) // window[i] + 1
        key = key * count + torch.div(xyz[i], window[i], rounding_mode='floor')
    for i in axes:
        key = key * window[i] + xyz[i] % window[i]
    return key.argsort()


class LIONLayer(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.group_size = cfg.get('GROUP_SIZE', 2048)
        self.window = cfg.get('WINDOW_SHAPE', [13, 13, 5])
        self.directions = cfg.get('DIRECTION', ['x', 'y'])
        self.shift = cfg.get('SHIFT', False)
        self.use_checkpoint = cfg.get('CHECKPOINT', True)
        if len(self.window) != 3 or min(self.window) < 1 or self.group_size < 1:
            raise ValueError('Expected positive GROUP_SIZE and three positive window sizes')
        if not self.directions or any(d not in ('x', 'y') for d in self.directions):
            raise ValueError('DIRECTION must contain x and/or y')
        self.norm = nn.LayerNorm(channels)
        self.position = nn.Sequential(nn.Linear(3, channels), nn.ReLU(), nn.Linear(channels, channels))
        self.mixers = nn.ModuleList(MambaMixer(channels, cfg) for _ in self.directions)

    def forward(self, features, indices, spatial_shape):
        if not len(features):
            return features
        pad, keep = group_indices(indices[:, 0], self.group_size)
        size = features.new_tensor(list(spatial_shape), dtype=torch.float32)
        coords = 2 * (indices[:, 1:].float() + 0.5) / size - 1
        initial = self.norm(features) + self.position(coords.to(features.dtype))
        hidden = initial
        for direction, mixer in zip(self.directions, self.mixers):
            order = window_order(indices, spatial_shape, self.window, direction, self.shift)
            groups = hidden[order[pad]].view(-1, self.group_size, hidden.size(-1))
            if self.use_checkpoint and self.training and groups.requires_grad:
                update = checkpoint(mixer, groups)
            else:
                update = mixer(groups)
            # Restore the original sparse row order before the next direction.
            hidden = hidden.index_add(0, order, update.flatten(0, 1)[keep].to(hidden.dtype))
        return hidden - initial
