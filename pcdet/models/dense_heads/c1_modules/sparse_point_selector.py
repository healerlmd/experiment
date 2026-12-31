"""Coordinate-only operations for PointRend on active VoxelNeXt rows."""
import math

import torch


@torch.no_grad()
def select_queries(bev, logits, fraction, importance, training):
    """Rank per scene, breaking ties by (y,x) independently of spconv row order."""
    p = logits.flatten().float().sigmoid()
    score = p + 4 * p * (1 - p)
    batch, y, x = bev.indices.long().unbind(1)
    key = y * bev.spatial_shape[1] + x
    selected = []
    for scene in range(bev.batch_size):
        rows = (batch == scene).nonzero(as_tuple=True)[0]
        if not rows.numel():
            continue
        rows = rows[key[rows].argsort()]
        ranked = rows[torch.sort(score[rows], descending=True, stable=True).indices]
        budget = math.ceil(fraction * len(rows))
        keep = int(importance * budget) if training else budget
        selected.append(ranked[:keep])
        if keep < budget:
            rest = ranked[keep:]
            random = torch.randperm(len(rest), device=rows.device)[:budget - keep]
            selected.append(rest[random])
    return torch.cat(selected) if selected else batch[:0]


@torch.no_grad()
def c3_neighbors(queries, c3, offsets, k):
    """Map [b,y,x] to up to k C3 rows, ordered by planar distance, y, x, z.

    Each column is a contiguous range in the sorted keys. Prefix counts map
    the first k slots back to columns without constructing a dense volume.
    Invalid slots are masked and never contribute to pooling.
    """
    depth, height, width = c3.spatial_shape
    b, z, y, x = c3.indices.long().unbind(1)
    col = (b * height + y) * width + x
    order = (col * depth + z).argsort()
    columns = col[order]
    batch, qy, qx = queries.long().unbind(1)
    ny = 2 * qy[:, None] + offsets[:, 0]
    nx = 2 * qx[:, None] + offsets[:, 1]
    inside = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
    keys = (batch[:, None] * height + ny) * width + nx
    start = torch.searchsorted(columns, keys)
    end = torch.searchsorted(columns, keys, right=True)
    counts = (end - start) * inside
    prefix = counts.cumsum(1)
    slots = torch.arange(k, device=queries.device).expand(len(queries), k).contiguous()
    valid = slots < prefix[:, -1:]
    which = torch.searchsorted(prefix, slots, right=True).clamp_max(len(offsets) - 1)
    pos = slots + (start + counts - prefix).gather(1, which)
    if not len(order):
        return torch.zeros_like(slots), valid
    return order[pos.masked_fill(~valid, 0)], valid
