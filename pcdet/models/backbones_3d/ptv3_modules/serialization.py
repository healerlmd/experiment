"""Fixed-grid Hilbert and Morton ordering for active C5 sites only."""
import numpy as np
import torch


def _interleave(xyz, bits):
    code = np.zeros(xyz.shape[1], dtype=np.int64)
    for bit in reversed(range(bits)):
        for axis in xyz:
            code = (code << 1) | ((axis >> bit) & 1)
    return code


def _hilbert(xyz, bits):
    # Skilling's axes-to-transpose transform, with x as the most significant axis.
    axes = xyz.copy()
    for bit in reversed(range(1, bits)):
        lower = (1 << bit) - 1
        for axis in axes:
            invert = (axis & (1 << bit)) != 0
            swap = np.where(invert, 0, (axes[0] ^ axis) & lower)
            axes[0] ^= np.where(invert, lower, swap)
            axis ^= swap
    gray = _interleave(axes, bits)
    shift = 1
    while shift < 3 * bits:
        gray ^= gray >> shift
        shift *= 2
    return gray


def curve_table(shape_zyx, orders):
    # OSDaR23 C5 is 3x48x72. Precompute integer keys once, never dense features.
    bits = max(1, (int(max(shape_zyx)) - 1).bit_length())
    xyz = np.indices(shape_zyx, dtype=np.int64)[::-1].reshape(3, -1)
    curves = {'hilbert': _hilbert, 'z': _interleave}
    codes = np.stack([curves[order](xyz, bits) for order in orders])
    return torch.from_numpy(codes.reshape(len(orders), *shape_zyx)), 3 * bits


@torch.no_grad()
def serialized_patches(indices, batch_size, table, batch_shift, patch_size):
    """Return padded gather indices per curve, inverse rows and valid key masks.

    A short last patch borrows the suffix of the preceding patch, as in PTv3.
    A scene shorter than K has no preceding patch, so exclude its filler keys.
    """
    batch, z, y, x = indices.long().unbind(1)
    keys = (batch << batch_shift) | table[:, z, y, x]
    order = keys.argsort(dim=1)
    scenes = torch.arange(batch_size, device=indices.device)
    counts = torch.zeros_like(scenes).scatter_add_(0, batch, torch.ones_like(batch))
    sizes = torch.div(counts + patch_size - 1, patch_size, rounding_mode='floor')
    starts = counts.cumsum(0) - counts
    padded_starts = (sizes.cumsum(0) - sizes) * patch_size
    owner = torch.repeat_interleave(scenes, sizes)
    positions = torch.arange(len(owner) * patch_size, device=batch.device).view(-1, patch_size)
    local = positions - padded_starts[owner, None]
    real = local < counts[owner, None]
    source = torch.where(real, local, (local - patch_size).clamp_min(0))
    valid = real | (counts[owner, None] >= patch_size)
    gather = order[:, starts[owner, None] + source]

    # Invert only the original rows. Borrowed rows must never overwrite outputs.
    sorted_batch = batch[order[0]]
    unpad = torch.arange(len(batch), device=batch.device) + (padded_starts - starts)[sorted_batch]
    inverse = torch.empty_like(order).scatter_(1, order, unpad.expand_as(order))
    return gather, inverse, valid
