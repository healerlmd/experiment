"""Optional Conv4 sequence mixing and sparse BEV fusion for VoxelNeXt."""

import torch
from torch import nn


class LayerScale(nn.Module):
    """Keep the scalar in a leaf module for this project's adam_onecycle."""
    def __init__(self, initial):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(initial)))

    def forward(self, features):
        return self.weight * features
