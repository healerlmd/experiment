"""From tools/: python -m unittest -v test_voxelnext_b1_softsplat"""
import math
import unittest
from unittest.mock import patch

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo

from pcdet.config import cfg_from_yaml_file
from pcdet.models import dense_heads
from pcdet.models.dense_heads.softsplat_modules.sparse_softsplat import (
    SparseSoftSplat, _keys, softmax_splat, source_losses, splat_edges, voxel_owners,
)
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler


def config(name='b1_softsplat'):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


def branch():
    return SparseSoftSplat(8, config().MODEL.DENSE_HEAD.B1, 2, [0., 0., 0.], [.5, .5, .5])


def sample(device='cpu'):
    coords = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [2, 0, 0]],
                          dtype=torch.int32, device=device)
    feat = torch.randn(len(coords), 8, device=device, requires_grad=True)
    # One expanded column, duplicate returns in the first column, missing batch 1.
    vox = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 2, 0], [2, 0, 0, 0]],
                       device=device, dtype=torch.float32)
    gt = torch.zeros(3, 2, 8, device=device)
    gt[0, 0] = gt.new_tensor([.6, .3, .25, 1., .9, .5, 0, 1])
    return spconv.SparseConvTensor(feat, coords, [2, 2], 3), vox, gt


class OperatorTests(unittest.TestCase):
    def test_reference_and_gradients(self):
        torch.manual_seed(42)
        coords = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 0, 0], [1, 1, 1]])
        target = coords[[4, 0, 2, 3, 1]]
        flow = torch.tensor([[.7, .2], [-.3, .4], [-.4, -.1], [.4, -.6], [.2, .2], [.1, -.3]], requires_grad=True)
        features = torch.randn(6, 3, requires_grad=True)
        score = torch.tensor([1., -2., .4, .1, .3, 2.], requires_grad=True)
        edges = splat_edges(_keys(target, (2, 2)).sort(), (2, 2), coords, flow)
        rows, values, _ = softmax_splat(features, score, edges)
        actual = features.new_zeros(5, 3).index_add(0, rows, values)
        # Independent all-pairs reference on a small unsorted grid with holes.
        delta = coords[:, [2, 1]] + flow - target[:, None, [2, 1]]
        weights = (1 - delta.abs()).relu().prod(-1) * score.exp()
        weights = weights * (target[:, :1] == coords[:, 0])
        expected = (weights @ features) / (weights.sum(1, keepdim=True) + 1e-7)
        torch.testing.assert_close(actual, expected)
        probe = torch.randn_like(actual)
        inputs = (features, flow, score)
        for a, b in zip(torch.autograd.grad(actual, inputs, probe), torch.autograd.grad(expected, inputs, probe)):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)

    def test_isolated_boundary_empty_and_extreme(self):
        coords = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        table = _keys(coords, (2, 2)).sort()
        # x=2 would alias row 1, y=2 would alias batch 1 without bounds checks.
        edges = splat_edges(table, (2, 2), coords, torch.tensor([[.5, 0.], [0., 1.], [-3., 0.]]))
        self.assertEqual(edges[0].tolist(), [0])
        self.assertEqual(edges[1].tolist(), [0])
        self.assertEqual(edges[2].tolist(), [.5])
        for s in (-1e4, 1e4):
            rows, val, _ = softmax_splat(torch.ones(3, 1), torch.full((3,), s), edges)
            self.assertTrue(torch.isfinite(val).all())
        edges = splat_edges(table, (2, 2), coords, torch.full((3, 2), -100.))
        self.assertEqual(len(softmax_splat(torch.ones(3, 1), torch.ones(3), edges)[0]), 0)

    def test_owners_overlap_rotation_height_and_empty_gt(self):
        vox = torch.tensor([[0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 0, 1], [0, 3, 1, 0], [1, 0, 1, 0]])
        gt = torch.zeros(2, 18, 8)
        gt[0, 0] = torch.tensor([.5, 1.5, .5, 3., .8, 1., math.pi / 2, 1.])
        gt[0, 1:17] = torch.tensor([5., 5., 5., 1., 1., 1., 0., 1.])
        gt[0, 17] = torch.tensor([.5, 2.5, .5, 1., 1., 1., 0., 2.])
        result = voxel_owners(vox, torch.arange(5), 5, gt, torch.zeros(3), torch.ones(3))
        self.assertEqual(result.tolist(), [0, -2, -1, -1, -1])
        combined = voxel_owners(vox, torch.tensor([0, 0, 1, 2, 3]), 4, gt, torch.zeros(3), torch.ones(3))
        self.assertEqual(combined.tolist(), [-2, -1, -1, -1])

    def test_metric_xy_offset_and_stopped_reliability_target(self):
        gt = torch.tensor([[[3., -1., 0., 1., 1., 1., 0., 1.]]])
        pred = torch.tensor([[0., 1.5, 0., .2], [1., 5., 5., 2.]], requires_grad=True)
        losses = source_losses(pred, torch.tensor([[0, 1, 2], [0, 1, 3]]), torch.tensor([0, -2]), gt,
                               torch.tensor([-4., -3., 0.]), torch.tensor([2., 2.]), (4, 4))
        self.assertEqual(losses[1].item(), 0.)
        grad = torch.autograd.grad(losses[2], pred)[0]
        self.assertEqual(grad[:, :3].abs().sum().item(), 0.)
        self.assertEqual(grad[1].abs().sum().item(), 0.)
        self.assertLess(grad[0, 3].item(), 0.)


class BranchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(666)

    def test_optimizer_neutral_init_and_updates(self):
        m = branch()
        x, vox, gt = sample()
        cfg = config().OPTIMIZATION
        opt = build_optimizer(m, cfg)
        schedule, _ = build_scheduler(opt, 10, 160, -1, cfg)
        schedule.step(0)
        before = [p.detach().clone() for p in m.parameters()]
        self.assertCountEqual([id(p) for p in m.parameters()], [id(p) for g in opt.param_groups for p in g['params']])
        out, aux, stats = m(x, vox, gt)
        self.assertTrue(torch.equal(out.features, x.features))
        self.assertEqual(stats['b1_sources'], 4)
        self.assertEqual(stats['b1_positive'], 1)
        (out.features.square().sum() + aux).backward()
        for p in [x.features, *m.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.)
        opt.step()
        for p, old in zip(m.parameters(), before):
            self.assertFalse(torch.equal(p, old))
        out, _, _ = m.eval()(x, vox)
        self.assertFalse(torch.equal(out.features, x.features))
        self.assertTrue(torch.equal(out.indices, x.indices))

    def test_topk_permutation_isolation_and_gt_independence(self):
        m = branch()
        m.topk = 1
        torch.nn.init.eye_(m.project.weight)
        x, vox, gt = sample()
        out, _, stats = m(x, vox, gt)
        self.assertEqual(stats['b1_sources'], 2)
        expected = out.features
        m.eval()
        perm = torch.tensor([4, 3, 2, 0, 1])
        shuffled = spconv.SparseConvTensor(x.features[perm], x.indices[perm], [2, 2], 3)
        out, aux, _ = m(shuffled, vox.flip(0))
        self.assertIsNone(aux)
        torch.testing.assert_close(out.features, expected[perm])
        self.assertTrue(torch.equal(out.indices, x.indices[perm]))
        single = spconv.SparseConvTensor(x.features[:4], x.indices[:4], [2, 2], 1)
        torch.testing.assert_close(m(single, vox[:4])[0].features, expected[:4])

    def test_empty_gt_no_observations_no_landings(self):
        m = branch()
        x, vox, gt = sample()
        empty = spconv.SparseConvTensor(x.features[:0], x.indices[:0], [2, 2], 3)
        self.assertIs(m(empty, vox[:0], gt)[0], empty)
        with torch.no_grad():
            m.predict[-1].bias[1:3].fill_(80.)
        for coords in (vox, vox[:0]):
            out, aux, stats = m(x, coords, gt[:, :0])
            self.assertTrue(torch.isfinite(aux))
            self.assertEqual(stats['b1_destinations'], 0)
            self.assertTrue(torch.equal(out.features, x.features))
            aux.backward()

    def test_support_gate_and_mixed_destinations(self):
        m = branch()
        with torch.no_grad():
            m.predict[-1].weight.zero_()
            m.predict[-1].bias.copy_(torch.tensor([0., .5, 0., 0.]))
            torch.nn.init.eye_(m.project.weight)
        x, vox, gt = sample()
        gt[0, 1] = torch.tensor([1.25, .25, .25, .4, .4, .4, 0., 2.])
        y, _, stats = m(x, vox, gt)
        self.assertEqual(stats['b1_destinations'], 5)
        self.assertAlmostEqual(stats['b1_mixed'].item(), 1 / 5)
        torch.testing.assert_close(y.features[0], x.features[0] * (2 - math.exp(-.125)))
        expected = x.features[1] + (1 - math.exp(-.25)) * x.features[:2].mean(0)
        torch.testing.assert_close(y.features[1], expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_and_amp(self):
        for enabled in (False, True):
            m = branch().cuda()
            x, vox, gt = sample('cuda')
            if enabled:
                x = x.replace_feature(x.features.half())
            with torch.cuda.amp.autocast(enabled=enabled):
                out, aux, _ = m(x, vox, gt)
                loss = out.features.float().square().sum() + aux
            self.assertEqual(out.features.dtype, x.features.dtype)
            loss.backward()
            for p in m.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())


class HeadTests(unittest.TestCase):
    def test_baseline_config_and_training_path(self):
        torch.manual_seed(17)
        base = config('maxpool_classwise_x1536')
        cfg = config()
        self.assertEqual(base.DATA_CONFIG, cfg.DATA_CONFIG)
        self.assertEqual(base.CLASS_NAMES, cfg.CLASS_NAMES)
        base.OPTIMIZATION.NUM_EPOCHS = 160
        self.assertEqual(base.OPTIMIZATION, cfg.OPTIMIZATION)
        for key in ('NAME', 'VFE', 'BACKBONE_3D', 'POST_PROCESSING'):
            self.assertEqual(cfg.MODEL[key], base.MODEL[key])
        head_cfg = cfg.MODEL.DENSE_HEAD
        self.assertEqual({k: v for k, v in head_cfg.items() if k not in ('B1', 'NAME')},
                         {k: v for k, v in base.MODEL.DENSE_HEAD.items() if k != 'NAME'})

        def build(settings):
            # The original head allocates coordinate constants with .cuda() in __init__.
            with patch.object(torch.Tensor, 'cuda', lambda self: self):
                model = dense_heads.__all__[settings.NAME](model_cfg=settings, input_channels=128, num_class=4,
                    class_names=cfg.CLASS_NAMES, grid_size=np.array([1152, 768, 32]),
                    point_cloud_range=cfg.DATA_CONFIG.POINT_CLOUD_RANGE, voxel_size=[.2, .2, .3])
            for layer in model.modules():
                if isinstance(layer, spconv.conv.SparseConvolution):
                    layer.algo = ConvAlgo.Native
            return model

        baseline = build(base.MODEL.DENSE_HEAD)
        model = build(head_cfg)
        self.assertEqual(sum(p.numel() for p in model.b1.parameters()), 24900)
        missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertEqual(set(missing), {'b1.' + k for k in model.b1.state_dict()})
        head_cfg.B1.ENABLED = False
        disabled = build(head_cfg)
        disabled.load_state_dict(baseline.state_dict())
        coords = torch.tensor([[0, y, x] for y in range(46, 50) for x in range(70, 74)], dtype=torch.int32)
        feat = torch.randn(len(coords), 128, requires_grad=True)
        vox = torch.tensor([[0, 16, 384, 576], [0, 15, 385, 576], [0, 16, 384, 585]])
        gt = torch.tensor([[[.2, .2, 0., 1., 1., 1., 0., 2.]]])
        for head in (baseline, disabled, model):
            x = spconv.SparseConvTensor(feat, coords, [96, 144], 1)
            head(dict(encoded_spconv_tensor=x, voxel_coords=vox, gt_boxes=gt.clone(), batch_size=1))
            for key, val in head.forward_ret_dict['pred_dicts'][0].items():
                torch.testing.assert_close(val, baseline.forward_ret_dict['pred_dicts'][0][key])
            self.assertTrue(torch.equal(head.forward_ret_dict['voxel_indices'], coords))
        # Only the original aligned IoU target kernel requires CUDA here.
        with patch('pcdet.ops.iou3d_nms.iou3d_nms_utils.boxes_aligned_iou3d_gpu',
                   return_value=torch.ones(1, 1)):
            expected, _ = baseline.get_loss()
            actual, metrics = model.get_loss()
        torch.testing.assert_close(actual, expected + metrics['b1_loss'])
        actual.backward()
        for p in [feat, *model.b1.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == '__main__':
    unittest.main()
