"""Independent implementation of PointGroup §3.3 (Jiang et al., CVPR 2020).

Reference: JIA-Lab-research/PointGroup a41c2cd, model/pointgroup/pointgroup.py
and lib/pointgroup_ops/src/bfs_cluster (Apache-2.0). No custom CUDA extension.
"""
from collections import deque

import numpy as np
from scipy.spatial import cKDTree


def components(xyz, batch, semantic, radius, minimum):
    """Same-scene, same-class radius BFS. Background and small groups get -1."""
    result = np.full(len(xyz), -1, dtype=np.int64)
    foreground = np.flatnonzero(semantic > 0)
    if len(foreground) < minimum:
        return result
    keys = np.stack([batch[foreground], semantic[foreground]], axis=1)
    _, part = np.unique(keys, axis=0, return_inverse=True)
    group_id = 0
    for k in range(part.max() + 1):
        rows = foreground[part == k]
        if len(rows) < minimum:
            continue
        points = xyz[rows]
        tree = cKDTree(points)
        # Query sparse neighborhoods together, avoiding a tree call for every isolated site.
        # If shifted coordinates collapse into a dense cloud, keep the frontier bounded.
        cache = None
        if len(rows) <= 256 or tree.count_neighbors(tree, radius) <= 65536:
            cache = tree.query_ball_point(points, radius, return_sorted=False)
        seen = np.zeros(len(rows), dtype=bool)
        for seed in range(len(rows)):
            if seen[seed]:
                continue
            seen[seed] = True
            queue = deque([seed])
            members = [seed]
            while queue and len(members) < len(rows):
                if cache is not None:
                    for i in cache[queue.popleft()]:
                        if not seen[i]:
                            seen[i] = True
                            queue.append(i)
                            members.append(i)
                    continue
                frontier = [queue.popleft() for _ in range(min(64, len(queue)))]
                neighbors = tree.query_ball_point(points[frontier], radius, return_sorted=False)
                ids = np.unique(np.concatenate(neighbors)).astype(np.int64, copy=False)
                new = ids[~seen[ids]]
                seen[new] = True
                queue.extend(new)
                members.extend(new)
            if len(members) >= minimum:
                result[rows[members]] = group_id
                group_id += 1
    return result


def group_targets(groups, owners):
    """Max IoU over observed instances, excluding ambiguous sites from both sets.

    owners are batch-global instance ids, -1 background, -2 ambiguous. Split rate
    counts instances touched by more than one group among those touched at all.
    """
    n = int(groups.max(initial=-1)) + 1
    valid = (groups >= 0) & (owners != -2)
    sizes = np.bincount(groups[valid], minlength=n)
    positive = owners >= 0
    instances = np.bincount(owners[positive])
    hit = valid & positive
    pairs, intersection = np.unique(np.stack((groups[hit], owners[hit]), axis=1),
                                    axis=0, return_counts=True)
    g, obj = pairs.T
    best = np.zeros(n, dtype=np.float32)
    purity = np.zeros(n, dtype=np.float32)
    np.maximum.at(best, g, intersection / (sizes[g] + instances[obj] - intersection))
    np.maximum.at(purity, g, intersection / sizes[g])
    per_group = np.bincount(g, minlength=n)
    per_obj = np.bincount(obj)
    stats = dict(purity=purity.sum() / max(1, (sizes > 0).sum()),
                 mixed=(per_group > 1).sum() / max(1, (sizes > 0).sum()),
                 split=(per_obj > 1).sum() / max(1, (per_obj > 0).sum()),
                 iou=best.sum() / max(1, (sizes > 0).sum()))
    # Piecewise linear ScoreNet label from PointGroup's ScanNet configuration.
    target = np.clip((best - .25) / .5, 0, 1)
    target[sizes == 0] = -1
    return target, stats
