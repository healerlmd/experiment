import torch
from torch import nn

from ....utils.spconv_utils import replace_feature, spconv
from . import LayerScale
from .lion_layer import LIONLayer


class LocalGlobalFusionBlock(spconv.SparseModule):
    def __init__(self, local, channels, cfg):
        super().__init__()
        if cfg.get('STAGE', 4) != 4 or cfg.get('FUSION_TYPE', 'gated') != 'gated':
            raise ValueError('Only gated Conv4 fusion is supported')
        # Retain the original conv4.2.* checkpoint keys and indice keys.
        self.conv1, self.bn1, self.relu = local.conv1, local.bn1, local.relu
        self.conv2, self.bn2 = local.conv2, local.bn2
        self.lion = LIONLayer(channels, cfg)
        self.gate = nn.Sequential(nn.Linear(2 * channels, channels), nn.ReLU(),
                                  nn.Linear(channels, channels), nn.Sigmoid())
        self.scale = LayerScale(cfg.get('LAYER_SCALE_INIT', 0.01))

    def forward(self, x):
        local = self.conv1(x)
        local = self.conv2(replace_feature(local, self.relu(self.bn1(local.features))))
        detail = self.bn2(local.features)
        context = self.lion(x.features, x.indices, x.spatial_shape).to(detail.dtype)
        gate = self.gate(torch.cat((detail, context), dim=1))
        return replace_feature(local, self.relu(detail + x.features + self.scale(gate * context)))
