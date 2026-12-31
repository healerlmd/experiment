"""Sparse BEV adaptation of Niklaus & Liu, CVPR 2020, Sec. 3.1, Eq. 13.

Independent implementation. Reference: https://arxiv.org/abs/2003.05534
sniklaus/softmax-splatting @ 1f3cdf3, run.py and softsplat_native.py (soft).
Coordinates are [batch,y,x], offsets and physical positions are in x,y order.
"""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


def _keys(indices, shape):
    h, w = shape
    b, y, x = indices.long().unbind(1)
    return (b * h + y) * w + x


def _lookup(table, keys):
    """Return original sparse rows, using -1 for misses. Table must be nonempty."""
    ordered, rows = table
    pos = torch.searchsorted(ordered, keys).clamp_max(len(ordered) - 1)
    return rows[pos].masked_fill(ordered[pos] != keys, -1)


def splat_edges(table, shape, source_indices, offsets):
    """Find up to four existing destinations per source, without wrapping at borders."""
    h, w = shape
    xy = source_indices[:, [2, 1]].float() + offsets.float()
    base = xy.floor()
    corners = base[:, None] + xy.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    bilinear = (1 - (xy[:, None] - corners).abs()).prod(-1)
    x, y = corners.long().unbind(-1)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (bilinear > 0)
    keys = (source_indices[:, :1].long() * h + y) * w + x
    rows = _lookup(table, keys)
    src, corner = torch.where(valid & (rows >= 0))
    return src, rows[src, corner], bilinear[src, corner]


def softmax_splat(features, logits, edges):
    """FP32 reduction over occupied destinations only. Return rows, values and edge groups."""
    # Already used by this project. Delay import for non-B1 configurations.
    from torch_scatter import scatter_max

    src, dst, b = edges
    rows, group = torch.unique(dst, return_inverse=True)
    score = logits.float()[src].clamp(-20, 20)
    peak = scatter_max(score.detach(), group, dim=0, dim_size=len(rows))[0]
    weights = b.float() * (score - peak[group]).exp()
    # Scale epsilon too, preserving the reference denominator sum(b*exp(s)) + 1e-7.
    norm = (1e-7 * (-peak).exp()).index_add(0, group, weights)
    values = features.new_zeros((len(rows), features.shape[1]), dtype=torch.float32)
    values.index_add_(0, group, features[src].float() * weights[:, None])
    return rows, values / norm[:, None], group


@torch.no_grad()
def voxel_owners(voxels, inverse, num_sites, gt_boxes, origin, voxel_size):
    """Assign each observed column to one box, background (-1) or ambiguous (-2).

    Multiple hits on the same box count once. Use physical voxel centers, including z,
    so ground returns alone do not give an expanded BEV site a foreground label.
    """
    owners = inverse.new_full((num_sites,), -1)
    xyz = (voxels[:, [3, 2, 1]].float() + .5) * voxel_size + origin
    for batch, boxes in enumerate(gt_boxes):
        ids = torch.where((boxes[:, -1] > 0) & (boxes[:, 3:6] > 0).all(1))[0]
        if not len(ids):
            continue
        select = voxels[:, 0] == batch
        points, sites = xyz[select], inverse[select]
        # Bound intermediate voxel-by-box tensors even with database augmentation.
        hits = []
        for chunk in ids.split(16):
            box = boxes[chunk]
            dx = points[:, 0:1] - box[:, 0]
            dy = points[:, 1:2] - box[:, 1]
            cos, sin = box[:, 6].cos(), box[:, 6].sin()
            inside = (dx * cos + dy * sin).abs() <= box[:, 3] * .5
            inside &= (dy * cos - dx * sin).abs() <= box[:, 4] * .5
            inside &= (points[:, 2:3] - box[:, 2]).abs() <= box[:, 5] * .5
            point, col = torch.where(inside)
            hits.append(sites[point] * len(boxes) + chunk[col])
        pairs = torch.unique(torch.cat(hits))
        sites, counts = torch.unique_consecutive(torch.div(pairs, len(boxes), rounding_mode='floor'), return_counts=True)
        first = pairs[counts.cumsum(0) - 1] % len(boxes)
        owners[sites] = first.masked_fill(counts > 1, -2)
    return owners


def source_losses(pred, coords, owners, gt_boxes, origin, cell_size, shape):
    positive = owners >= 0
    fg = positive.float()
    n = fg.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(pred[:, 0], fg, reduction='none')
    # Binary focal loss, alpha=0.25 and gamma=2, excluding ambiguous columns.
    focal = (.75 - .5 * fg) * (pred[:, 0].sigmoid() - fg).square() * bce
    cls = focal[owners != -2].sum() / n
    pos = coords[positive].long()
    centers = gt_boxes[pos[:, 0], owners[positive], :2]
    centers = ((centers - origin[:2]) / cell_size).clamp_min(0)
    centers = torch.minimum(centers, centers.new_tensor([shape[1] - .5, shape[0] - .5]))
    target = centers - pos[:, [2, 1]]
    delta = pred[positive, 1:3]
    offset = F.smooth_l1_loss(delta, target, reduction='sum') / (2 * n)
    confidence = (-(delta.detach() - target).norm(dim=1)).exp()
    quality = F.binary_cross_entropy_with_logits(pred[positive, 3], confidence, reduction='sum') / n
    return cls, offset, quality


class SparseSoftSplat(nn.Module):
    def __init__(self, channels, cfg, stride, point_cloud_range, voxel_size):
        super().__init__()
        self.stride = stride
        self.topk = cfg.TOPK
        self.loss_weights = cfg.LOSS_WEIGHTS
        if self.topk <= 0 or stride <= 0 or len(self.loss_weights) != 3:
            raise ValueError('B1 expects positive TOPK and stride and three loss weights')
        self.register_buffer('origin', torch.as_tensor(point_cloud_range[:3], dtype=torch.float32), persistent=False)
        self.register_buffer('voxel_size', torch.as_tensor(voxel_size, dtype=torch.float32), persistent=False)
        self.predict = nn.Sequential(nn.Linear(channels, cfg.HIDDEN), nn.ReLU(), nn.Linear(cfg.HIDDEN, 4))
        self.project = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.project.weight)
        # Low initial foreground prior for sparse labels. Keep offsets continuous.
        nn.init.constant_(self.predict[-1].bias[0], -2.19)

    def select(self, batch, fg, batch_size):
        selected = []
        for i in range(batch_size):
            ids = torch.where(batch == i)[0]
            selected.append(ids[fg[ids].topk(min(self.topk, len(ids)), sorted=False).indices])
        return torch.cat(selected)

    def forward(self, bev, voxel_coords, gt_boxes=None):
        with torch.cuda.amp.autocast(enabled=False) if bev.features.is_cuda else nullcontext():
            return self._forward_fp32(bev, voxel_coords, gt_boxes)

    def _forward_fp32(self, bev, voxel_coords, gt_boxes):
        features, indices, shape = bev.features, bev.indices, bev.spatial_shape
        if not len(indices):
            return bev, features.sum() * 0, {}
        table = _keys(indices, shape).sort()
        voxels = voxel_coords.long()
        columns = voxels[:, [0, 2, 3]]
        columns[:, 1:].div_(self.stride, rounding_mode='floor')
        keys, inverse = torch.unique(_keys(columns, shape), return_inverse=True)
        observed = _lookup(table, keys)
        valid = observed >= 0
        observed = observed[valid]
        coords = indices[observed]
        pred = self.predict(features[observed].float())
        chosen = self.select(coords[:, 0], pred[:, 0], bev.batch_size)
        votes = pred[chosen]
        fg, score = votes[:, 0], votes[:, 3]
        edges = splat_edges(table, shape, coords[chosen], votes[:, 1:3])
        rows, values, groups = softmax_splat(features[observed[chosen]], score, edges)
        src, _, b = edges
        # A single source would otherwise have unit influence even at a weak landing.
        support = b.new_zeros(len(rows)).index_add_(0, groups, b * (fg.sigmoid() * score.sigmoid())[src])
        gate = -torch.expm1(-support)
        residual = self.project(values) * gate[:, None]
        out = bev.replace_feature(features.index_add(0, rows, residual.to(features.dtype)))
        if not self.training:
            return out, None, {}
        if gt_boxes is None:
            raise ValueError('B1 needs gt_boxes for training')
        owners = voxel_owners(voxels, inverse, len(keys), gt_boxes, self.origin, self.voxel_size)[valid]
        losses = source_losses(pred, coords, owners, gt_boxes, self.origin, self.voxel_size[:2] * self.stride, shape)
        aux = sum(w * loss for w, loss in zip(self.loss_weights, losses))
        with torch.no_grad():
            counts = torch.bincount(groups, minlength=len(rows))
            owner = owners[chosen[src]]
            known = owner >= 0
            pairs = torch.unique(groups[known] * gt_boxes.shape[1] + owner[known])
            # Each group belongs to one batch. Ignore background and ambiguous votes.
            distinct = torch.bincount(torch.div(pairs, max(1, gt_boxes.shape[1]), rounding_mode='floor'), minlength=len(rows))
            stats = dict(b1_fg=losses[0].detach(), b1_offset=losses[1].detach(), b1_quality=losses[2].detach(),
                         b1_sources=len(chosen), b1_destinations=len(rows), b1_positive=(owners >= 0).sum(),
                         b1_collision=(counts > 1).sum() / max(1, len(rows)),
                         b1_mixed=(distinct > 1).sum() / max(1, len(rows)))
        return out, aux, stats
