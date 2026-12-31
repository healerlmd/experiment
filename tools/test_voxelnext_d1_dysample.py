"""Run from tools with python -m unittest -v test_voxelnext_d1_dysample.
D1_REAL_CPU=1 checks a real frame and local weights. D1_REAL_GPU=1 exercises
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
from pcdet.models.backbones_3d.d1_modules.sparse_dysample import SparseDySample, SparseDySampleFusion
from pcdet.ops.iou3d_nms import iou3d_nms_utils
from pcdet.utils import common_utils
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler


def config(name='d1_dysample'):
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
                            logger=logging.getLogger('d1'), training=train, seed=666)


def aligned_iou_cpu(a, b):
    # Reconstruct the BEV intersection from the project's CPU rotated IoU.
    iou = iou3d_nms_utils.boxes_bev_iou_cpu(a, b).diagonal()
    area = iou * (a[:, 3:5].prod(1) + b[:, 3:5].prod(1)) / (1 + iou)
    top = torch.minimum(a[:, 2] + a[:, 5]/2, b[:, 2] + b[:, 5]/2)
    bottom = torch.maximum(a[:, 2] - a[:, 5]/2, b[:, 2] - b[:, 5]/2)
    overlap = area * (top - bottom).clamp_min(0)
    return (overlap / (a[:, 3:6].prod(1) + b[:, 3:6].prod(1) - overlap).clamp_min(1e-6))[:, None]


class RealData(unittest.TestCase):
    @unittest.skipUnless(os.getenv('D1_REAL_CPU') == '1', 'optional augmented CPU training frame')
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
        for name, p in model.backbone_3d.d1.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name)
        print(raw['frame_id'], 'train voxels', len(raw['voxels']), 'loss', result['loss'].item())

    @unittest.skipUnless(os.getenv('D1_REAL_CPU') == '1', 'optional CPU data and checkpoint')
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
        self.assertEqual(set(missing), {'backbone_3d.d1.' + k for k in model.backbone_3d.d1.state_dict()})
        self.assertFalse(extra)
        print('baseline tensors', len(old['model_state']), 'D1 tensors', len(missing),
              'total params', sum(p.numel() for p in model.parameters()))
        del old
        raw = data.collate_batch([data[0]])
        batch = {k: torch.from_numpy(raw[k]).float() for k in ('voxels', 'voxel_num_points', 'voxel_coords')}
        batch['batch_size'] = 1
        levels = []
        handle = model.backbone_3d.d1.register_forward_hook(lambda _, inputs, out: levels.extend([*inputs, out]))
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

    @unittest.skipUnless(os.getenv('D1_REAL_GPU') == '1' and torch.cuda.is_available(), 'optional batch-4 CUDA')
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
        params = list(model.backbone_3d.d1.parameters())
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


class Sampling(unittest.TestCase):
    def test_dense_lp_reference_and_gradients(self):
        # Independent dense reference for the interior, using our strided grid origin.
        torch.manual_seed(42)
        h, w, g, c = 5, 6, 4, 8
        for s in (2, 4):
            layer = SparseDySample(c, s, g, 1., .25)
            with torch.no_grad():
                layer.offset.weight.normal_(std=.06)
                layer.scope.weight.normal_(std=.1)
            values = torch.randn(h*w, c, requires_grad=True)
            coords = torch.tensor([[0, y, x] for y in range(h) for x in range(w)])
            perm = torch.randperm(len(coords))
            source = sparse(coords[perm], values[perm], (h, w))
            q = torch.tensor([[0, y, x] for y in range(s, (h-1)*s) for x in range(s, (w-1)*s)])
            actual = layer(source, q)
            dense = values.T.reshape(1, c, h, w)
            offset = F.conv2d(dense, layer.offset.weight[:, :, None, None], layer.offset.bias)
            scope = F.conv2d(dense, layer.scope.weight[:, :, None, None])
            shift = F.pixel_shuffle(offset * scope.sigmoid() * .5, s).reshape(2, g, h*s, w*s)
            grid = q[:, [2, 1]].float()/s + shift[:, :, q[:, 1], q[:, 2]].permute(1, 2, 0)
            grid = (grid + .5) * 2 / torch.tensor([w, h]) - 1
            expected = F.grid_sample(dense.reshape(g, c//g, h, w), grid[:, :, None], align_corners=False)
            expected = expected.reshape(c, -1).T
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            grad = torch.randn_like(actual)
            inputs = (values, layer.offset.weight, layer.offset.bias, layer.scope.weight)
            for a, b in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
                torch.testing.assert_close(a, b, atol=5e-6, rtol=2e-5)

    def test_sparse_support_and_scene_boundaries(self):
        layer = SparseDySample(1, 2, 1, .2, .25)
        with torch.no_grad():
            layer.offset.weight.zero_()
        src = sparse([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 3, 3]],
                     torch.tensor([[60.], [2.], [6.], [8.]]))
        # Missing parent, single corner, opposite edges, no support, separate scene.
        query = torch.tensor([[0, 1, 1], [0, 0, 1], [0, 7, 7], [0, 0, 7], [0, 7, 0], [1, 0, 0], [1, 1, 1]])
        expected = torch.tensor([.8, .3, .4, 0., 0., 60., 3.])
        torch.testing.assert_close(layer(src, query).flatten(), expected)
        self.assertEqual(layer(src, query[:0]).shape, (0, 1))
        self.assertFalse(layer(sparse([], torch.empty(0, 1)), query).any())
        with torch.no_grad():
            layer.offset.bias.fill_(100.)
        # The missing parent cannot borrow an offset from an arbitrary insertion row.
        torch.testing.assert_close(layer(src, query).flatten(), expected)

    def test_anchor_replaced_once_and_restored_if_lost(self):
        layer = SparseDySample(1, 2, 1, .1, .25)
        src = sparse([[0, 1, 1], [0, 1, 2]], torch.tensor([[2.], [10.]]))
        query = torch.tensor([[0, 2, 2]])
        with torch.no_grad():
            layer.offset.weight.zero_()
        layer(src, query).sum().backward()
        self.assertAlmostEqual(layer.offset.bias.grad[0].item(), 2.)
        for dx, expected in ((.5, 6.), (1., 2.), (-8., 2.)):
            with torch.no_grad():
                layer.offset.bias[0] = dx * 4
            self.assertAlmostEqual(layer(src, query).item(), expected)

    def test_empty_union(self):
        fusion = SparseDySampleFusion(8, config().MODEL.BACKBONE_3D.D1)
        out = fusion(*(sparse([], torch.empty(0, 8), (s, s)) for s in (8, 4, 2)))
        self.assertEqual(out.features.shape, (0, 8))
        self.assertEqual(out.indices.shape, (0, 3))

    def test_cpu_autocast(self):
        torch.manual_seed(666)
        layer = SparseDySample(8, 2, 4, .1, .25)
        values = torch.randn(4, 8).bfloat16().requires_grad_()
        source = sparse([[0, 1, 1], [0, 1, 2], [0, 2, 1], [0, 2, 2]], values)
        with torch.cpu.amp.autocast():
            out = layer(source, torch.tensor([[0, 3, 3], [0, 2, 2]]))
        self.assertEqual(out.dtype, values.dtype)
        out.float().sum().backward()
        for p in [values, *layer.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())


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
        cfg.MODEL.BACKBONE_3D.D1.ENABLED = False
        disabled = backbone(cfg)
        disabled.load_state_dict(baseline.state_dict(), strict=True)
        for branch in (net.d1.c5, net.d1.c6):
            with torch.no_grad():
                branch.offset.weight.zero_()
                branch.gain.weight.zero_()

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
        neutral, c4 = net.fuse_multiscale(*inputs)
        self.assertIs(c4, inputs[0])
        self.assertTrue(all(torch.equal(t.indices, idx) for t, idx in zip(inputs, before)))
        for result in (off, neutral):
            self.assertTrue(torch.equal(result.indices, expected.indices))
            self.assertTrue(torch.equal(result.features, expected.features))

    def test_backbone_backward_and_optimizer(self):
        torch.manual_seed(666)
        cfg = config()
        net = backbone(cfg).train()
        native_cpu(net)
        opt = build_optimizer(net, cfg.OPTIMIZATION)
        sched, _ = build_scheduler(opt, 100, 160, -1, cfg.OPTIMIZATION)
        sched.step(0)
        params = dict(net.d1.named_parameters())
        self.assertEqual(len(params), 8)
        self.assertEqual(sum(p.numel() for p in params.values()), 41376)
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


if __name__ == '__main__':
    unittest.main()
