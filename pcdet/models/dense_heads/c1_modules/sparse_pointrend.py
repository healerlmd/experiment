"""Sparse detection adaptation of Kirillov et al., PointRend (CVPR 2020)."""
import torch
from torch import nn

from .sparse_point_selector import c3_neighbors, select_queries


class SparsePointRend(nn.Module):
    def __init__(self, channels, cfg, z_min, voxel_height):
        super().__init__()
        self.fraction = cfg.QUERY_FRACTION
        self.importance = cfg.IMPORTANCE_RATIO
        self.k = cfg.K
        if not (0 < self.fraction <= 1 and 0 <= self.importance <= 1 and self.k > 0):
            raise ValueError('Invalid C1 query budget, importance ratio or neighbor count')
        self.z_origin = z_min + 0.5 * voxel_height
        self.z_step = 4 * voxel_height
        offsets = sorted(((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)),
                         key=lambda pair: pair[0] ** 2 + pair[1] ** 2)
        self.register_buffer('offsets', torch.tensor(offsets), persistent=False)
        self.coarse = nn.Linear(channels, 1)
        nn.init.constant_(self.coarse.bias, -2.19)  # same prior as the detection heatmap
        fine, hidden = cfg.C3_CHANNELS, cfg.HIDDEN
        self.encode = nn.Linear(fine + 3, fine)
        # Context includes the normalized number of valid neighbors and coarse logit.
        context = channels + fine + 2
        self.layers = nn.ModuleList([nn.Linear(context, hidden), nn.Linear(hidden + 1, hidden),
                                     nn.Linear(hidden + 1, hidden)])
        self.project = nn.Linear(hidden + 1, channels)
        self.gate = nn.Linear(context, 1)
        for layer in (self.encode, *self.layers):
            nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.project.weight, std=0.001)
        nn.init.zeros_(self.project.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, bev, c3):
        features = bev.features
        logits = self.coarse(features)
        rows = select_queries(bev, logits, self.fraction, self.importance, self.training)
        if not len(rows) or not len(c3.indices):
            return bev, logits, rows[:0]
        queries = bev.indices[rows]
        ids, valid = c3_neighbors(queries, c3, self.offsets, self.k)
        # Both downsamplers use symmetric padding. The C3 center is at 2q.
        coords = c3.indices[ids].float()
        xy = coords[:, :, [3, 2]] - 2 * queries[:, None, [2, 1]].float()
        z = self.z_origin + coords[:, :, 1:2] * self.z_step
        fine = c3.features[ids]
        geometry = torch.cat((xy, z), dim=-1).to(fine.dtype)
        encoded = self.encode(torch.cat((fine, geometry), dim=-1)).relu()
        local = encoded.masked_fill(~valid.unsqueeze(-1), -torch.inf).max(1).values
        supported = valid.any(1)
        local = local.masked_fill(~supported[:, None], 0)
        count = valid.sum(1, keepdim=True).float() / self.k
        # Only the discrete selector stops gradients. Reuse the raw logit after each ReLU.
        coarse = logits[rows]
        context = torch.cat((features[rows], local, count.to(local.dtype), coarse), dim=1)
        h = context
        for layer in self.layers:
            h = torch.cat((layer(h).relu(), coarse), dim=1)
        delta = self.gate(context).sigmoid() * self.project(h)
        rows = rows[supported]
        updated = features.index_add(0, rows, delta[supported].to(features.dtype))
        return bev.replace_feature(updated), logits, rows
