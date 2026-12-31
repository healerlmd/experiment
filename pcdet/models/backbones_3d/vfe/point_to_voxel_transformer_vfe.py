import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .vfe_template import VFETemplate


class PointSelfAttentionBlock(nn.Module):
    """Transformer block over the points belonging to each voxel."""

    def __init__(self, channels, num_heads, ffn_expansion=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(channels)
        hidden_channels = channels * ffn_expansion
        self.ffn = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
        )

    def forward(self, points, padding_mask):
        normalized = self.norm1(points)
        attended, _ = self.attn(
            normalized,
            normalized,
            normalized,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        points = points + attended
        points = points + self.ffn(self.norm2(points))
        return points.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class PointToVoxelTransformerVFE(VFETemplate):
    """Encode each fixed-size voxel point set with point and cross attention."""

    def __init__(self, model_cfg, num_point_features, point_cloud_range=None, voxel_size=None, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.num_point_features = num_point_features
        self.out_channels = model_cfg.get('OUT_CHANNELS', 128)
        self.num_heads = model_cfg.get('NUM_HEADS', 8)
        self.ffn_expansion = model_cfg.get('FFN_EXPANSION', 4)
        self.dropout = model_cfg.get('DROPOUT', 0.0)
        self.voxel_chunk_size = model_cfg.get('VOXEL_CHUNK_SIZE', 8192)
        self.use_local_coords = model_cfg.get('USE_LOCAL_COORDS', False)
        self.checkpoint_chunks = model_cfg.get('CHECKPOINT_CHUNKS', False)

        if self.use_local_coords:
            if point_cloud_range is None or voxel_size is None:
                raise ValueError('point_cloud_range and voxel_size are required with USE_LOCAL_COORDS')
            self.point_cloud_range_min = tuple(float(v) for v in point_cloud_range[:3])
            self.voxel_size_xyz = tuple(float(v) for v in voxel_size[:3])
        else:
            self.point_cloud_range_min = None
            self.voxel_size_xyz = None

        if self.out_channels % self.num_heads != 0:
            raise ValueError(
                'OUT_CHANNELS must be divisible by NUM_HEADS, got '
                f'{self.out_channels} and {self.num_heads}'
            )

        # The paper first maps each point to the Transformer feature dimension.
        projection_channels = num_point_features + (3 if self.use_local_coords else 0)
        self.point_projection = nn.Linear(projection_channels, self.out_channels)
        self.point_projection_norm = nn.LayerNorm(self.out_channels)
        self.point_projection_act = nn.GELU()

        self.point_self_attention = PointSelfAttentionBlock(
            channels=self.out_channels,
            num_heads=self.num_heads,
            ffn_expansion=self.ffn_expansion,
            dropout=self.dropout,
        )

        # The paper's residual query is maxpool(L) + a learned latent query.
        self.latent_query = nn.Parameter(torch.zeros(1, 1, self.out_channels))
        nn.init.normal_(self.latent_query, mean=0.0, std=0.02)

        self.query_norm = nn.LayerNorm(self.out_channels)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.out_channels,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.cross_output_norm = nn.LayerNorm(self.out_channels)
        self.cross_ffn_norm = nn.LayerNorm(self.out_channels)
        hidden_channels = self.out_channels * self.ffn_expansion
        self.cross_ffn = nn.Sequential(
            nn.Linear(self.out_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, self.out_channels),
        )

    def get_output_feature_dim(self):
        return self.out_channels

    def _encode_voxel_chunk(self, voxel_points, voxel_num_points, voxel_centers=None):
        num_voxels, max_points, _ = voxel_points.shape
        valid_counts = voxel_num_points.to(torch.long).clamp(min=1, max=max_points)
        point_indices = torch.arange(max_points, device=voxel_points.device)
        padding_mask = point_indices.unsqueeze(0) >= valid_counts.unsqueeze(1)

        if self.use_local_coords:
            relative_xyz = (voxel_points[:, :, :3] - voxel_centers.unsqueeze(1))
            relative_xyz = relative_xyz / voxel_points.new_tensor(self.voxel_size_xyz).view(1, 1, 3)
            point_features = torch.cat((voxel_points, relative_xyz), dim=-1)
        else:
            point_features = voxel_points

        points = self.point_projection(point_features)
        points = self.point_projection_act(self.point_projection_norm(points))
        points = points.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        points = self.point_self_attention(points, padding_mask)

        # Max pooling supplies the prior in the paper's residual query. Masking
        # is needed because the data processor pads short voxel point sets.
        maxpool_input = points.masked_fill(padding_mask.unsqueeze(-1), float('-inf'))
        max_features = maxpool_input.max(dim=1, keepdim=True).values
        max_features = torch.where(
            torch.isfinite(max_features), max_features, torch.zeros_like(max_features)
        )
        query = max_features + self.latent_query.expand(num_voxels, -1, -1)

        attended, _ = self.cross_attention(
            self.query_norm(query),
            points,
            points,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        voxel_features = self.cross_output_norm(query + attended)
        voxel_features = voxel_features + self.cross_ffn(self.cross_ffn_norm(voxel_features))
        return voxel_features.squeeze(1)

    def forward(self, batch_dict, **kwargs):
        """Replace raw per-voxel point sets with one learned feature per voxel."""
        voxels = batch_dict['voxels']
        voxel_num_points = batch_dict['voxel_num_points']

        if self.use_local_coords:
            # spconv coordinates use [batch, z, y, x]. Convert to xyz and
            # calculate the geometric center of each voxel in point units.
            voxel_indices_xyz = batch_dict['voxel_coords'][:, [3, 2, 1]].to(dtype=voxels.dtype)
            range_min = voxels.new_tensor(self.point_cloud_range_min)
            voxel_size = voxels.new_tensor(self.voxel_size_xyz)
            voxel_centers = range_min + (voxel_indices_xyz + 0.5) * voxel_size
        else:
            voxel_centers = None

        chunk_size = max(1, int(self.voxel_chunk_size))
        encoded_chunks = []
        for start in range(0, voxels.shape[0], chunk_size):
            end = min(start + chunk_size, voxels.shape[0])
            chunk_voxels = voxels[start:end]
            chunk_counts = voxel_num_points[start:end]
            chunk_centers = None if voxel_centers is None else voxel_centers[start:end]

            if self.training and self.checkpoint_chunks:
                # Recompute point-attention intermediates during backward. A
                # projection parameter is passed as a zero-cost grad anchor so
                # this also works when raw voxel tensors do not require grad.
                grad_anchor = self.point_projection.weight.reshape(-1)[:1]
                encoded = checkpoint(
                    lambda v, n, c, _anchor: self._encode_voxel_chunk(v, n, c),
                    chunk_voxels, chunk_counts, chunk_centers, grad_anchor
                )
            else:
                encoded = self._encode_voxel_chunk(chunk_voxels, chunk_counts, chunk_centers)
            encoded_chunks.append(encoded)

        if encoded_chunks:
            batch_dict['voxel_features'] = torch.cat(encoded_chunks, dim=0).contiguous()
        else:
            batch_dict['voxel_features'] = voxels.new_zeros((0, self.out_channels))

        return batch_dict
