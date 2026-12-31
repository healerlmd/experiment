"""Deterministic, batch-isolated window indices without dense spatial tensors.

Shapes in the public API use xyz order. Sparse tensor indices use bzyx order.
Every occupied small-window voxel is retained. Large-window representatives
are selected by proximity to the metric center of occupied sampling cells.
This replaces the original paper's farthest-point sampling.

The input coordinates must be unique, valid sparse voxel coordinates.
"""
from math import prod

import torch


def shape3(value, name):
    if len(value) != 3 or any(int(v) != v or int(v) <= 0 for v in value):
        raise ValueError('{} must contain three positive integers in xyz order'.format(name))
    return tuple(int(v) for v in value)


def _grid_ids(indices, spatial_shape, cell_shape, shift):
    xyz = indices[:, [3, 2, 1]].long()
    step = xyz.new_tensor(cell_shape)
    offset = xyz.new_tensor(shift)
    cells = torch.div(xyz + offset, step, rounding_mode='floor')
    size = tuple(reversed(spatial_shape))
    nx, ny, nz = [(int(s) + t + c - 1) // c
                  for s, c, t in zip(size, cell_shape, shift)]
    keys = ((indices[:, 0].long() * nz + cells[:, 2]) * ny + cells[:, 1]) * nx + cells[:, 0]
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    return inverse, unique.numel()


def _padded_rows(group_ids, num_groups, capacity, values):
    """Build a bounded window-to-point table, retaining every supplied value."""
    counts = torch.bincount(group_ids, minlength=num_groups)
    if counts.numel() and bool((counts > capacity).any()):
        raise ValueError('Window capacity exceeded. Coordinates must be unique and valid.')
    table = values.new_full((num_groups, capacity), -1)
    if values.numel() == 0:
        return table
    order = torch.sort(group_ids, stable=True).indices
    starts = counts.cumsum(0) - counts
    slots = torch.arange(values.numel(), device=values.device) - torch.repeat_interleave(starts, counts)
    table[group_ids[order], slots] = values[order]
    return table


def _representatives(indices, spatial_shape, sample_shape, shift, voxel_size):
    groups, num_groups = _grid_ids(indices, spatial_shape, sample_shape, shift)
    xyz = indices[:, [3, 2, 1]].long()
    nx, ny, nz = tuple(reversed(spatial_shape))
    spatial_key = ((indices[:, 0].long() * nz + xyz[:, 2]) * ny + xyz[:, 1]) * nx + xyz[:, 0]
    lex_order = torch.argsort(spatial_key)
    step = xyz.new_tensor(sample_shape)
    # Integer doubled offsets avoid rounding at half-cell boundaries.
    within = torch.remainder(xyz + xyz.new_tensor(shift), step)
    delta = (2 * within + 1 - step).float() * xyz.new_tensor(voxel_size, dtype=torch.float32)
    distance = delta.square().sum(-1)
    distance_order = lex_order[torch.sort(distance[lex_order], stable=True).indices]
    order = distance_order[torch.sort(groups[distance_order], stable=True).indices]
    counts = torch.bincount(groups, minlength=num_groups)
    return order[counts.cumsum(0) - counts]


@torch.no_grad()
def build_stratified_neighbors(indices, spatial_shape, window_shape=(4, 4, 2),
                               large_window_shape=(8, 8, 4), sample_shape=(2, 2, 2),
                               shifted=False, voxel_size=(1., 1., 1.)):
    """Return [N, K] neighbor row indices, with -1 for unused entries.

K is at most prod(window_shape) + prod(large_window_shape / sample_shape).
The query itself is a valid local key, matching the original self-attention.
Far representatives already present in the local window are masked out.
No spatial cells or feature rows are created.
"""
    window_shape = shape3(window_shape, 'window_shape')
    large_window_shape = shape3(large_window_shape, 'large_window_shape')
    sample_shape = shape3(sample_shape, 'sample_shape')
    if indices.ndim != 2 or indices.shape[1] != 4:
        raise ValueError('indices must have shape [N, 4] in bzyx order')
    if len(voxel_size) != 3 or any(v <= 0 for v in voxel_size):
        raise ValueError('voxel_size must contain three positive xyz spacings')
    if any(big < small or big % small for small, big in zip(window_shape, large_window_shape)):
        raise ValueError('large_window_shape must be divisible by window_shape')
    if any(big % sample for big, sample in zip(large_window_shape, sample_shape)):
        raise ValueError('large_window_shape must be divisible by sample_shape')
    if shifted and any(v % 2 for v in window_shape + large_window_shape):
        raise ValueError('Shifted windows require even dimensions')
    local_capacity = prod(window_shape)
    far_capacity = prod(big // sample for big, sample in zip(large_window_shape, sample_shape))
    n = indices.shape[0]
    if n == 0:
        return indices.new_empty((0, local_capacity + far_capacity), dtype=torch.long)
    small_shift = tuple(v // 2 if shifted else 0 for v in window_shape)
    large_shift = tuple(v // 2 if shifted else 0 for v in large_window_shape)
    local_ids, num_local = _grid_ids(indices, spatial_shape, window_shape, small_shift)
    large_ids, num_large = _grid_ids(indices, spatial_shape, large_window_shape, large_shift)
    rows = torch.arange(n, device=indices.device)
    local_table = _padded_rows(local_ids, num_local, local_capacity, rows)
    reps = _representatives(indices, spatial_shape, sample_shape, large_shift, voxel_size)
    far_table = _padded_rows(large_ids[reps], num_large, far_capacity, reps)
    local = local_table[local_ids]
    far = far_table[large_ids]
    duplicated = local_ids[far.clamp_min(0)] == local_ids[:, None]
    far = far.masked_fill((far < 0) | duplicated, -1)
    return torch.cat((local, far), dim=1)
