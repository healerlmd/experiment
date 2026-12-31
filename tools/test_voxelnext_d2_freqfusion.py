"""Run from tools with python -m unittest -v test_voxelnext_d2_freqfusion.
D2_REAL_CPU=1 checks real frames and local weights. D2_REAL_GPU=1 exercises
an isolated training step and GT-free inference on a disposable CUDA model.
"""
import logging
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo
from torch.nn import functional as F

from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu, backbones_3d
from pcdet.models.backbones_3d.d2_modules.sparse_freqfusion import (
    FreqFusionBlock, SparseFreqFusion, _Grid, _sample, _weights, _reassemble,
)
from pcdet.ops.iou3d_nms import iou3d_nms_utils
from pcdet.utils import common_utils
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler


def config(name='d2_freqfusion'):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


def sparse(coords, features, shape=(4, 4), batch_size=2):
    indices = torch.as_tensor(coords, dtype=torch.int32).reshape(-1, len(shape)+1)
    return spconv.SparseConvTensor(features, indices, list(shape), batch_size)


def native_cpu(model):
    # Keep BN in eval mode. Native CPU requires unfused bias addition in spconv 2.3.
    for layer in model.modules():
        if isinstance(layer, spconv.conv.SparseConvolution):
            layer.algo = ConvAlgo.Native
            layer.training = True


def dataset_loader(cfg, train=False):
    return build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 4, False, workers=0,
                            logger=logging.getLogger('d2'), training=train, seed=666)


def aligned_iou_cpu(a, b):
    # Reconstruct the BEV intersection from the project's CPU rotated IoU.
    iou = iou3d_nms_utils.boxes_bev_iou_cpu(a, b).diagonal()
    area = iou * (a[:, 3:5].prod(1) + b[:, 3:5].prod(1)) / (1 + iou)
    top = torch.minimum(a[:, 2] + a[:, 5]/2, b[:, 2] + b[:, 5]/2)
    bottom = torch.maximum(a[:, 2] - a[:, 5]/2, b[:, 2] - b[:, 5]/2)
    overlap = area * (top - bottom).clamp_min(0)
    return (overlap / (a[:, 3:6].prod(1) + b[:, 3:6].prod(1) - overlap).clamp_min(1e-6))[:, None]


class RealData(unittest.TestCase):
    @unittest.skipUnless(os.getenv('D2_REAL_CPU') == '1', 'optional augmented CPU training frame')
    def test_cpu_detector_loss(self):
        common_utils.set_random_seed(666)
        cfg = config()
        data, _, _ = dataset_loader(cfg, train=True)
        raw = data.collate_batch([data[0]])
        batch = {k: torch.from_numpy(raw[k]).float()
                 for k in ('voxels', 'voxel_num_points', 'voxel_coords', 'gt_boxes')}
        batch['batch_size'] = 1
        with patch.object(torch.Tensor, 'cuda', lambda t: t):
            model = build_network(cfg.MODEL, 4, data).train()
        native_cpu(model)
        with patch.object(iou3d_nms_utils, 'boxes_aligned_iou3d_gpu', aligned_iou_cpu):
            result, metrics, _ = model(batch)
        self.assertTrue(torch.isfinite(result['loss']))
        self.assertAlmostEqual(result['loss'].item(), metrics['rpn_loss'])
        result['loss'].backward()
        for name, p in model.backbone_3d.d2.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name)
        print(raw['frame_id'], 'train voxels', len(raw['voxels']), 'loss', result['loss'].item())

    @unittest.skipUnless(os.getenv('D2_REAL_CPU') == '1', 'optional CPU data and checkpoint')
    def test_cpu_frame(self):
        common_utils.set_random_seed(666)
        cfg = config()
        data, _, _ = dataset_loader(cfg)
        with patch.object(torch.Tensor, 'cuda', lambda t: t):
            model = build_network(cfg.MODEL, 4, data).eval()
        native_cpu(model)
        path = Path('../output/osdar23_models/voxelnext_maxpool_classwise_x1536/'
                    'iou_maxpool_160ep/ckpt/checkpoint_epoch_160.pth')
        old = torch.load(path, map_location='cpu')
        self.assertTrue(old['optimizer_state']['state'])
        missing, extra = model.load_state_dict(old['model_state'], strict=False)
        self.assertEqual(set(missing), {'backbone_3d.d2.' + k for k in model.backbone_3d.d2.state_dict()})
        self.assertFalse(extra)
        print('baseline tensors', len(old['model_state']), 'D2 tensors', len(missing),
              'total params', sum(p.numel() for p in model.parameters()))
        del old
        raw = data.collate_batch([data[0]])
        batch = {k: torch.from_numpy(raw[k]).float() for k in ('voxels', 'voxel_num_points', 'voxel_coords')}
        batch['batch_size'] = 1
        levels = []
        handle = model.backbone_3d.d2.register_forward_hook(lambda _, inputs, out: levels.extend([*inputs, out]))
        with torch.no_grad():
            model.backbone_3d(model.vfe(batch))
        handle.remove()
        c4, c5, c6, fused = levels
        keys = []
        for bev, s in zip((c4, c5, c6), (1, 2, 4)):
            keys.append(bev.indices[:, 1:] * s)
        self.assertEqual(set(map(tuple, torch.cat(keys).tolist())), set(map(tuple, fused.indices[:, 1:].tolist())))
        self.assertEqual(len(fused.indices), len(torch.unique(fused.indices, dim=0)))
        out = batch['encoded_spconv_tensor']
        self.assertTrue(torch.isfinite(out.features).all())
        self.assertEqual(batch['encoded_spconv_tensor_stride'], 8)
        self.assertEqual(list(out.spatial_shape), [96, 144])
        print(raw['frame_id'], 'voxels', len(raw['voxels']), 'C4 C5 C6 union head',
              [len(t.features) for t in [*levels, out]], 'median norms',
              [round(t.features.norm(dim=1).median().item(), 3) for t in levels])
        with torch.no_grad(), patch.object(torch.Tensor, 'cuda', lambda t: t):
            preds = model.dense_head(batch)['final_box_dicts'][0]
        self.assertTrue(torch.isfinite(preds['pred_boxes']).all())
        self.assertTrue(torch.isfinite(preds['pred_scores']).all())
        print('GT-free decoded boxes', len(preds['pred_boxes']))

    @unittest.skipUnless(os.getenv('D2_REAL_CPU') == '1', 'optional real four-scene BEV check')
    @torch.no_grad()
    def test_cpu_four_scene_fusion(self):
        # Extract the levels one scene at a time to bound CPU spconv workspace.
        common_utils.set_random_seed(666)
        cfg = config()
        data, _, _ = dataset_loader(cfg)
        net = backbone(cfg).eval()
        native_cpu(net)
        scenes = []
        handle = net.d2.register_forward_hook(lambda _, inputs, out: scenes.append((*inputs, out)))
        for i in (0, 60, 204, 261):
            raw = data.collate_batch([data[i]])
            voxels = torch.from_numpy(raw['voxels']).float()
            counts = torch.from_numpy(raw['voxel_num_points']).float()
            net(dict(voxel_coords=torch.from_numpy(raw['voxel_coords']), batch_size=1,
                     voxel_features=voxels.sum(1) / counts[:, None].clamp_min(1)))
        handle.remove()

        def stack(tensors):
            indices = [t.indices + t.indices.new_tensor([i, 0, 0]) for i, t in enumerate(tensors)]
            return sparse(torch.cat(indices), torch.cat([t.features for t in tensors]),
                          tensors[0].spatial_shape, len(tensors))

        c4, c5, c6, expected = map(stack, zip(*scenes))
        actual = net.d2(c4, c5, c6)
        self.assertTrue(torch.equal(actual.indices, expected.indices))
        torch.testing.assert_close(actual.features, expected.features, atol=2e-5, rtol=2e-5)
        print('Four-scene C4 C5 C6 union', [len(t.indices) for t in [c4, c5, c6, actual]])

    @unittest.skipUnless(os.getenv('D2_REAL_GPU') == '1' and torch.cuda.is_available(), 'optional batch-4 CUDA')
    def test_gpu_step(self):
        common_utils.set_random_seed(666)
        cfg = config()
        data, loader, _ = dataset_loader(cfg, train=True)
        model = build_network(cfg.MODEL, 4, data).cuda().train()
        opt = build_optimizer(model, cfg.OPTIMIZATION)
        sched, _ = build_scheduler(opt, len(loader), 160, -1, cfg.OPTIMIZATION)
        batch = next(iter(loader))
        load_data_to_gpu(batch)
        torch.cuda.reset_peak_memory_stats()
        sched.step(0)
        loss = model(batch)[0]['loss'].mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        params = list(model.backbone_3d.d2.parameters())
        before = [p.detach().clone() for p in params]
        for p in params:
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
        opt.step()
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before, params)))
        print('loss', loss.item(), 'peak MiB', torch.cuda.max_memory_allocated()/2**20)
        del batch, loss
        model.eval()
        val, _, _ = dataset_loader(cfg)
        batch = val.collate_batch([val[i] for i in (0, 60, 204, 261)])
        batch.pop('gt_boxes')
        load_data_to_gpu(batch)
        with torch.no_grad():
            preds, _ = model(batch)
        self.assertEqual(len(preds), 4)
        for p in preds:
            self.assertTrue(torch.isfinite(p['pred_boxes']).all() and torch.isfinite(p['pred_scores']).all())


def backbone(cfg):
    spec = cfg.MODEL.BACKBONE_3D
    return backbones_3d.__all__[spec.NAME](spec, 4, np.array([1152, 768, 32]))


class Integration(unittest.TestCase):
    def test_config_rng_and_baseline_recovery(self):
        original = config('maxpool_classwise_x1536')
        cfg = config()
        self.assertEqual(cfg.CLASS_NAMES, original.CLASS_NAMES)
        self.assertEqual(cfg.DATA_CONFIG, original.DATA_CONFIG)
        self.assertEqual(cfg.MODEL.DENSE_HEAD, original.MODEL.DENSE_HEAD)
        self.assertEqual(cfg.MODEL.VFE, original.MODEL.VFE)
        self.assertEqual(cfg.OPTIMIZATION, dict(original.OPTIMIZATION, NUM_EPOCHS=160))
        torch.manual_seed(666)
        baseline = backbone(original)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(666)
        net = backbone(cfg)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        self.assertIsNone(net.b2)
        cfg.MODEL.BACKBONE_3D.D2.ENABLED = False
        disabled = backbone(cfg)
        disabled.load_state_dict(baseline.state_dict(), strict=True)

        def levels():
            # Two heights and two scenes. All scales overlap at [0, 4, 4].
            return [sparse(idx, torch.arange(1., len(idx)+1)[:, None].repeat(1, 128), (3, size, size))
                    for idx, size in [([[1, 0, 0, 0], [0, 1, 4, 4], [0, 0, 4, 4], [0, 0, 3, 3]], 8),
                                      ([[0, 0, 2, 2], [0, 1, 2, 2], [1, 1, 1, 0]], 4),
                                      ([[0, 0, 1, 1], [0, 0, 0, 0]], 2)]]
        expected, merged = baseline.fuse_multiscale(*levels())
        self.assertEqual(expected.features[expected.indices[:, 2] == 4, 0].item(), 9.)
        off, old = disabled.fuse_multiscale(*levels())
        self.assertTrue(torch.equal(merged.indices, old.indices))
        inputs = levels()
        before = [t.indices.clone() for t in inputs]
        active, c4 = net.fuse_multiscale(*inputs)
        self.assertIs(c4, inputs[0])
        self.assertTrue(all(torch.equal(t.indices, idx) for t, idx in zip(inputs, before)))
        self.assertTrue(torch.equal(off.indices, expected.indices))
        self.assertTrue(torch.equal(off.features, expected.features))
        self.assertTrue(torch.equal(active.indices, expected.indices))
        self.assertFalse(torch.equal(active.features, expected.features))

    def test_backbone_backward_and_optimizer(self):
        torch.manual_seed(666)
        cfg = config()
        net = backbone(cfg).train()
        native_cpu(net)
        opt = build_optimizer(net, cfg.OPTIMIZATION)
        sched, _ = build_scheduler(opt, 100, 160, -1, cfg.OPTIMIZATION)
        sched.step(0)
        params = dict(net.d2.named_parameters())
        self.assertEqual(len(params), 40)
        self.assertEqual(sum(p.numel() for p in params.values()), 94180)
        optimized = [id(p) for group in opt.param_groups for p in group['params']]
        for p in params.values():
            self.assertEqual(optimized.count(id(p)), 1)
        coords = torch.tensor([[b, 16, y, x] for b in range(2)
                               for y in range(8, 96, 7) for x in range(8, 96, 7)])
        values = torch.randn(len(coords), 4, requires_grad=True)
        batch = net(dict(voxel_coords=coords, voxel_features=values, batch_size=2))
        encoded = batch['encoded_spconv_tensor']
        self.assertEqual(list(encoded.spatial_shape), [96, 144])
        self.assertEqual(encoded.features.size(1), 128)
        (encoded.features * torch.randn_like(encoded.features)).mean().backward()
        self.assertTrue(torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0)
        for name, p in params.items():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name)
        before = {name: p.detach().clone() for name, p in params.items()}
        opt.step()
        for name, p in params.items():
            self.assertFalse(torch.equal(before[name], p), name)


def dense_reference(block, fine, coarse):
    """Independent dense computation on complete grids, with D2 border handling."""
    def conv(x, layer, k=3):
        weights = layer.weight.reshape(layer.out_features, k, k, -1).permute(0, 3, 1, 2)
        return F.conv2d(x, weights, layer.bias, padding=k//2)

    def filter_map(x, logits, k):
        patches = F.unfold(x, k, padding=k//2).view(1, x.size(1)*k*k, *x.shape[-2:])
        support = F.unfold(torch.ones_like(x[:, :1]), k, padding=k//2).view(1, k*k, *x.shape[-2:])
        support = F.interpolate(support, size=logits.shape[-2:])
        patches = F.interpolate(patches, size=logits.shape[-2:])
        win = torch.tensor(np.outer(np.hamming(k), np.hamming(k)), dtype=x.dtype)
        weights = logits.softmax(1) * win.reshape(1, k*k, 1, 1) * support
        weights = weights / weights.sum(1, keepdim=True)
        return (patches.reshape(1, -1, k*k, *weights.shape[-2:]) * weights[:, None]).sum(2)

    def predict(x, branch):
        x = F.group_norm(x, x.size(1)//8, branch.norm.weight, branch.norm.bias)
        neighborhood = F.unfold(x, 3, dilation=2, padding=2).reshape(1, x.size(1), 9, *x.shape[-2:])
        sim = F.cosine_similarity(x[:, :, None], neighborhood, dim=1)
        z = torch.cat((x, sim[:, :4], sim[:, 5:]), 1)
        return conv(z, branch.offset), conv(z, branch.scope)

    h, w = fine.shape[-2:]
    hr = conv(fine, block.fine_proj, 1)
    lr = conv(coarse, block.coarse_proj, 1)
    hi = conv(hr, block.ahpf)
    hr = 2 * hr - filter_map(hr, hi, 3)
    lo = conv(hr, block.alpf)
    lo = lo + filter_map(conv(lr, block.alpf), lo, 5)
    hi = hi + filter_map(conv(lr, block.ahpf), lo, 5)
    enhanced = 2 * fine - filter_map(fine, hi, 3)
    smooth = filter_map(coarse, lo, 5).reshape(block.groups, -1, h, w)
    fd, fs = predict(hr, block.fine_offset)
    cd, cs = predict(lr, block.coarse_offset)
    shift = (fd + F.pixel_shuffle(cd, 2)) * (fs + F.pixel_shuffle(cs, 2)).sigmoid()
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    xy = torch.stack((x, y), -1) + 2 * shift.reshape(2, block.groups, h, w).permute(1, 2, 3, 0)
    grid = (xy + .5) * 2 / torch.tensor([w, h]) - 1
    mass = F.grid_sample(torch.ones_like(smooth[:, :1]), grid, align_corners=False)
    sampled = F.grid_sample(smooth, grid, align_corners=False) / mass.clamp_min(1e-6)
    return enhanced + torch.where(mass >= 1e-6, sampled, smooth).reshape_as(fine)


class Fusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        self.spec = config().MODEL.BACKBONE_3D.D2

    def test_dense_forward_and_gradients(self):
        module = FreqFusionBlock(32, self.spec)
        # Steer away from integer interpolation knots and keep samples in range.
        with torch.no_grad():
            for branch in (module.fine_offset, module.coarse_offset):
                branch.offset.weight.mul_(.08)
                branch.offset.bias.fill_(.16)

        def make_input(h, w):
            coords = [[0, i, j] for i in range(h) for j in range(w)]
            data = torch.randn(h*w, 32, requires_grad=True)
            perm = torch.randperm(len(coords))
            return sparse(torch.tensor(coords)[perm], data[perm], (h, w), 1), data
        fine, a = make_input(8, 10)
        coarse, b = make_input(4, 5)
        expected = dense_reference(module, a.T.reshape(1, 32, 8, 10), b.T.reshape(1, 32, 4, 5))
        actual = module(fine, coarse).features.T.reshape_as(expected)
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=2e-5)
        grad = torch.randn_like(actual)
        inputs = (a, b, *module.parameters())
        for x, y in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
            torch.testing.assert_close(x, y, atol=5e-5, rtol=2e-4)

    def test_holes_and_fallback(self):
        # Missing logits cannot overwhelm a valid row. Empty windows are zero.
        rows = torch.tensor([[0, -1, 1], [-1, -1, -1]])
        logits = torch.tensor([[0., 10000., 0.], [3., 5., 4.]], requires_grad=True)
        weights = _weights(logits, rows, torch.tensor([.25, 1., .75]))
        val = _reassemble(torch.tensor([[2.], [6.]]), rows, weights)
        torch.testing.assert_close(val.flatten(), torch.tensor([5., 0.]))
        val.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        grid = _Grid(torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 1]]), (2, 2), 2)
        delta = torch.tensor([[[.25, .25]], [[10., 0.]], [[0., 0.]], [[-.25, -.25]]])
        actual = _sample(grid, torch.tensor([[2.], [8.], [0.], [10.]]), delta,
                         torch.tensor([True, True, False, True]))
        torch.testing.assert_close(actual.flatten(), torch.tensor([5., 8., 0., 10.]))

    def test_empty_and_isolated(self):
        fusion = SparseFreqFusion(32, self.spec)
        def empty(size):
            return sparse([], torch.empty(0, 32), (size, size))
        out = fusion(empty(32), empty(16), empty(8))
        self.assertEqual(out.features.shape, (0, 32))
        self.assertEqual(out.indices.shape, (0, 3))
        a = sparse([[0, 0, 0]], torch.randn(1, 32), (32, 32))
        b = sparse([[1, 7, 7]], torch.randn(1, 32), (8, 8))
        out = fusion(a, empty(16), b)
        self.assertEqual(out.indices.tolist(), [[0, 0, 0], [1, 28, 28]])
        torch.testing.assert_close(out.features, torch.cat((a.features, b.features)))

    def test_scene_isolation_and_permutation(self):
        fusion = SparseFreqFusion(32, self.spec)
        mixed, single = [], []
        for size in (16, 8, 4):
            coords = torch.tensor([[b, y, x] for b in range(2) for y in range(size)
                                   for x in range(size) if (x + 3*y + b) % 5 < 3])
            data = torch.randn(len(coords), 32) + coords[:, :1] * 100
            take = coords[:, 0] == 0
            single.append(sparse(coords[take], data[take], (size, size), 1))
            order = torch.randperm(len(coords))
            mixed.append(sparse(coords[order], data[order], (size, size)))
        combined, alone = fusion(*mixed), fusion(*single)
        scene = combined.indices[:, 0] == 0
        self.assertTrue(torch.equal(combined.indices[scene], alone.indices))
        torch.testing.assert_close(combined.features[scene], alone.features, atol=1e-5, rtol=2e-5)

    def test_cpu_autocast(self):
        module = FreqFusionBlock(32, self.spec)

        def make(n):
            return sparse([[0, i, j] for i in range(n) for j in range(n)],
                          torch.randn(n*n, 32).bfloat16().requires_grad_(), (n, n))
        fine, coarse = make(8), make(4)
        with torch.cpu.amp.autocast():
            out = module(fine, coarse)
        self.assertEqual(out.features.dtype, torch.bfloat16)
        out.features.float().square().mean().backward()
        for p in [fine.features, coarse.features, *module.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == '__main__':
    unittest.main()
