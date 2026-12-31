"""B2: dual-set PointGroup adaptation at VoxelNeXt Conv3, before Conv4.

Jiang et al. CVPR 2020, https://arxiv.org/abs/2004.01658, sections 3.2–3.4.
Independent implementation. Grouping is discrete, with direct offset supervision.
"""
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import mean_by_id, observations, weak_labels
from .grouping import components, group_targets


def point_losses(logits, offset, labels, target, class_weights):
    known = labels >= 0
    cls = F.cross_entropy(logits, labels, weight=class_weights, ignore_index=-1, reduction='sum')
    cls = cls / class_weights[labels[known]].sum().clamp_min(1e-6)
    pos = labels > 0
    diff = offset[pos] - target[pos]
    l1 = diff.abs().sum() / pos.sum().clamp_min(1)
    # A singleton with zero target displacement has no well-defined direction.
    directed = pos & (target.norm(dim=1) > 1e-5)
    cosine = F.cosine_similarity(offset[directed], target[directed], dim=1)
    direction = (1 - cosine).sum() / directed.sum().clamp_min(1)
    return cls, l1, direction


class DualGroup(nn.Module):
    def __init__(self, channels, cfg, origin, voxel_size):
        super().__init__()
        self.cfg = cfg
        if cfg.MODE not in ('both', 'original', 'shifted', 'disabled'):
            raise ValueError('Unknown B2 inference mode')
        if min(cfg.RADII) <= 0 or len(cfg.RADII) != 2 or cfg.MIN_GROUP < 2 or len(cfg.LOSS_WEIGHTS) != 4:
            raise ValueError('Invalid B2 radii, minimum group size or loss weights')
        self.register_buffer('origin', torch.tensor(origin[:3], dtype=torch.float32), persistent=False)
        self.register_buffer('voxel_size', torch.tensor(voxel_size, dtype=torch.float32), persistent=False)
        self.register_buffer('class_weights', torch.tensor(cfg.CLASS_WEIGHTS, dtype=torch.float32), persistent=False)
        self.semantic = nn.Linear(channels, len(cfg.CLASS_WEIGHTS))
        self.offset_fc = nn.Linear(channels, cfg.HIDDEN)
        self.offset_bn = nn.BatchNorm1d(cfg.HIDDEN, eps=1e-4, momentum=.1)
        self.offset_out = nn.Linear(cfg.HIDDEN, 3)
        # Mean/max C3 feature, xyz standard deviations in P and Q, confidence and count.
        self.score = nn.Sequential(nn.Linear(2 * channels + 8, cfg.HIDDEN), nn.ReLU(), nn.Linear(cfg.HIDDEN, 1))
        self.project = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, x, data):
        mode = 'both' if self.training else self.cfg.MODE
        if mode == 'disabled':
            return x
        with torch.cuda.amp.autocast(enabled=False) if x.features.is_cuda else nullcontext():
            out, loss, stats = self._forward(x, data, mode)
        if self.training:
            data['b2_aux'] = loss
            data['b2_stats'] = stats
        return out

    def _forward(self, x, data, mode):
        zero = x.features.float().sum() * 0
        voxels = data['voxel_coords']
        if not len(x.indices) or not len(voxels):
            return x, zero, {}
        rows, p, xyz, inverse, valid = observations(x, voxels, self.origin, self.voxel_size)
        if not len(rows):
            return x, zero, {}
        f = x.features[rows].float()
        logits = self.semantic(f)
        h = self.offset_fc(f)
        if self.training and len(h) == 1:
            bn = self.offset_bn
            h = F.batch_norm(h, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, eps=bn.eps)
        else:
            h = self.offset_bn(h)
        offset = self.offset_out(F.relu(h))
        owners = None
        stats = {'b2_sites': len(rows)}
        loss = zero
        if self.training:
            owners, labels, centers = weak_labels(xyz, voxels[:, 0], inverse, valid, data['gt_boxes'])
            losses = point_losses(logits, offset, labels, centers - p, self.class_weights)
            loss = sum(w * v for w, v in zip(self.cfg.LOSS_WEIGHTS[:3], losses))
            stats.update(b2_sem=losses[0].detach(), b2_l1=losses[1].detach(), b2_dir=losses[2].detach(),
                         b2_positive=(labels > 0).sum(), b2_ambiguous=(labels < 0).sum())
            if data['cur_epoch'] < self.cfg.PREPARE_EPOCHS:
                return x, loss, stats

        confidence, semantic = logits.softmax(1).max(1)
        candidate = torch.where(semantic > 0)[0]
        stats['b2_foreground'] = len(candidate)
        if self.training:
            for prefix in ('b2_p_', 'b2_q_'):
                stats[prefix + 'groups'] = 0
                stats[prefix + 'coverage'] = 0.
            stats['b2_residual_ratio'] = 0.
        if not len(candidate):
            return x, loss, stats
        q = p + offset
        batch = x.indices[rows[candidate], 0]
        # One transfer of the compact foreground set. No CPU feature pooling.
        coords = torch.cat((p[candidate], q[candidate], batch[:, None].float(),
                            semantic[candidate, None].float()), 1).detach().cpu().numpy()
        owner_ids = owners.cpu().numpy() if self.training else None
        ids = candidate.cpu().numpy() if self.training else None
        selections, targets, branches = [], [], []
        count = 0
        for axis, name in enumerate(('original', 'shifted')):
            if mode not in ('both', name):
                continue
            groups = components(coords[:, axis*3:axis*3+3], coords[:, 6], coords[:, 7],
                                self.cfg.RADII[axis], self.cfg.MIN_GROUP)
            size = int(groups.max(initial=-1)) + 1
            prefix = 'b2_p_' if axis == 0 else 'b2_q_'
            stats[prefix + 'groups'] = size
            if not size:
                continue
            members = np.flatnonzero(groups >= 0)
            stats[prefix + 'coverage'] = len(members) / len(candidate)
            selections.append(np.stack([members, groups[members] + count], axis=1))
            if self.training:
                # IoU denominator includes missed foreground sites, even below the semantic gate.
                full = np.full(len(rows), -1, dtype=np.int64)
                full[ids] = groups
                target, metrics = group_targets(full, owner_ids)
                targets.append(target)
                stats.update({prefix + k: float(v) for k, v in metrics.items()})
            branches.append((prefix, slice(count, count + size), len(members)))
            count += size
        if not selections:
            return x, loss, stats
        local, group = torch.as_tensor(np.concatenate(selections), device=f.device).unbind(1)
        src = candidate[local]
        values, scores = self._pool(f[src], p[src], q[src], confidence[src], group, count)
        quality = scores.sigmoid()
        # Low quality attenuates even a lone proposal. Keep the total residual weight <= 1.
        norm = f.new_zeros(len(candidate)).index_add_(0, local, quality[group]).clamp_min(1)
        weights = quality[group] / norm[local]
        pooled = f.new_zeros((len(candidate), f.shape[1])).index_add_(0, local, values[group] * weights[:, None])
        residual = self.project(pooled)
        out = x.replace_feature(x.features.index_add(0, rows[candidate], residual.to(x.features.dtype)))
        if self.training:
            target = torch.as_tensor(np.concatenate(targets), device=f.device)
            known = target >= 0
            score_loss = F.binary_cross_entropy_with_logits(scores[known], target[known], reduction='sum')
            score_loss = score_loss / known.sum().clamp_min(1)
            loss = loss + self.cfg.LOSS_WEIGHTS[3] * score_loss
            stats['b2_score_loss'] = score_loss.detach()
            start = 0
            for prefix, subset, length in branches:
                stats[prefix + 'score'] = quality[subset].detach().mean()
                stats[prefix + 'weight'] = weights[start:start+length].detach().mean()
                start += length
            stats['b2_residual_ratio'] = residual.detach().norm() / f[candidate].detach().norm().clamp_min(1e-6)
        return out, loss, stats

    def _pool(self, features, p, q, confidence, group, count):
        from torch_scatter import scatter_max
        mean = mean_by_id(features, group, count)
        peak = scatter_max(features, group, dim=0, dim_size=count)[0]
        coords = torch.cat([p, q], 1)
        diff = coords - mean_by_id(coords, group, count)[group]
        std = (mean_by_id(diff.square(), group, count) + 1e-6).sqrt()
        prob = mean_by_id(confidence[:, None], group, count)
        size = torch.bincount(group, minlength=count).float().log1p()[:, None]
        score = self.score(torch.cat([mean, peak, std, prob, size], 1)).squeeze(1)
        return mean, score
