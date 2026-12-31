"""Join observed input voxels to active C3 sites, preserving sparse row order."""
import torch


def keys(indices, shape):
    z_size, y_size, x_size = map(int, shape)
    batch, z, y, x = indices.long().unbind(1)
    return ((batch * z_size + z) * y_size + y) * x_size + x


def mean_by_id(values, ids, count):
    sums = values.new_zeros((count, values.shape[1])).index_add_(0, ids, values)
    sizes = torch.bincount(ids, minlength=count).clamp_min(1)
    return sums / sizes[:, None]


@torch.no_grad()
def observations(x, voxels, origin, voxel_size):
    """Use metric means of observed fine voxel centers, independent of labels."""
    voxels = voxels.long()
    coarse = voxels.clone()
    coarse[:, 1:].div_(4, rounding_mode='floor')
    observed, inverse = torch.unique(keys(coarse, x.spatial_shape), return_inverse=True)
    ordered, order = keys(x.indices, x.spatial_shape).sort()
    pos = torch.searchsorted(ordered, observed).clamp_max(len(order) - 1)
    valid = ordered[pos] == observed
    rows = order[pos[valid]]
    xyz = (voxels[:, [3, 2, 1]].float() + .5) * voxel_size + origin
    points = mean_by_id(xyz, inverse, len(observed))[valid]
    return rows, points, xyz, inverse, valid


@torch.no_grad()
def weak_labels(xyz, batch, inverse, valid, gt):
    """Compute weak instance membership using oriented 3D boxes on fine voxels.

    A C3 site may contain ground returns. Only in-box fine observations contribute
    to the target centroid. A site touching two different instances is ignored.
    """
    nbox = gt.shape[1]
    owner = inverse.new_full((len(valid),), -1)
    delta_center = xyz.new_zeros((len(valid), 3))
    hits = []
    for b, boxes in enumerate(gt):
        ids = torch.where((boxes[:, -1] > 0) & (boxes[:, 3:6] > 0).all(1))[0]
        if not len(ids):
            continue
        rows = torch.where(batch == b)[0]
        points = xyz[rows]
        for chunk in ids.split(16):
            box = boxes[chunk]
            dx = points[:, 0:1] - box[:, 0]
            dy = points[:, 1:2] - box[:, 1]
            cos, sin = box[:, 6].cos(), box[:, 6].sin()
            inside = (dx * cos + dy * sin).abs() <= box[:, 3] / 2
            inside &= (dy * cos - dx * sin).abs() <= box[:, 4] / 2
            inside &= (points[:, 2:3] - box[:, 2]).abs() <= box[:, 5] / 2
            i, j = torch.where(inside)
            hits.append(torch.stack((rows[i], b * nbox + chunk[j]), 1))
    if hits:
        fine, instances = torch.cat(hits).unbind(1)
        total = len(gt) * nbox
        sites = inverse[fine]
        pairs = torch.unique(sites * total + instances)
        unique, counts = torch.unique_consecutive(torch.div(pairs, total, rounding_mode='floor'), return_counts=True)
        first = pairs[counts.cumsum(0) - 1] % total
        owner[unique] = first.masked_fill(counts > 1, -2)
        keep = (owner[sites] >= 0) & valid[sites]
        centers = mean_by_id(xyz[fine[keep]], instances[keep], total)
        delta_center[unique] = centers[first]
    owner = owner[valid]
    semantic = torch.zeros_like(owner)
    semantic[owner == -2] = -1
    if nbox:
        positive = owner >= 0
        semantic[positive] = gt.flatten(0, 1)[owner[positive], -1].long()
    return owner, semantic, delta_center[valid]
