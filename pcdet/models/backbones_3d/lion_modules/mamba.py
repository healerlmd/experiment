"""Bidirectional Mamba built from the upstream mamba_ssm implementation."""
from torch import nn

from mamba_ssm import Mamba


class MambaMixer(nn.Module):
    """Independent forward/reverse Mamba operators for one LION window order."""
    def __init__(self, channels, cfg):
        super().__init__()
        args = dict(
            d_model=channels,
            d_state=cfg.get('D_STATE', 16),
            d_conv=cfg.get('D_CONV', 4),
            expand=cfg.get('EXPAND', 2),
        )
        self.forward_mamba = Mamba(**args)
        self.reverse_mamba = Mamba(**args) if cfg.get('BIDIRECTIONAL', True) else None
        # Device transfers can replace Parameter objects before optimizer creation.
        for module in (self.forward_mamba, self.reverse_mamba):
            if module is not None:
                module.no_decay_state_names = tuple(
                    name for name, p in module.named_parameters(recurse=False)
                    if getattr(p, '_no_weight_decay', False)
                )
        self.norm = nn.LayerNorm(channels)

    def forward(self, features):
        output = self.forward_mamba(features)
        if self.reverse_mamba is not None:
            output = output + self.reverse_mamba(features.flip(1)).flip(1)
        return self.norm(output)
