"""Run from tools with python -m unittest -v test_voxelnext_c1_pointrend."""
import unittest
from unittest.mock import patch

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo

from pcdet.config import cfg_from_yaml_file
from pcdet.models import dense_heads
from pcdet.models.dense_heads.c1_modules import SparsePointRend
from pcdet.models.dense_heads.c1_modules.sparse_point_selector import c3_neighbors, select_queries
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer


def config(name='c1_pointrend'):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


def branch():
    cfg = config().MODEL.DENSE_HEAD.C1
    cfg.QUERY_FRACTION = 1.
    return SparsePointRend(128, cfg, -4.8, .3)


def sparse(coords, shape, channels, device='cpu', dtype=torch.float32):
    features = torch.randn(len(coords), channels, device=device, dtype=dtype, requires_grad=True)
    indices = torch.tensor(coords, device=device, dtype=torch.int32).reshape(-1, len(shape) + 1)
    return spconv.SparseConvTensor(features, indices, shape, 3)


def sample(device='cpu', dtype=torch.float32):
    bev = sparse([[2, 0, 0], [0, 0, 0], [0, 1, 1], [2, 3, 3]], [4, 4], 128, device, dtype)
    c3 = sparse([[0, 1, 0, 0], [0, 0, 1, 1], [2, 1, 0, 0], [0, 3, 3, 2], [0, 2, 0, 7]],
                [9, 8, 8], 64, device, dtype)
    return bev, c3


class SparseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(666)

    def test_selection_budget_and_ties(self):
        bev = sparse([[b, 0, x] for x in reversed(range(40)) for b in (0, 2)], [1, 40], 128)
        prob = torch.tensor([.625, .5, .8, .99] + [.1] * 36).repeat_interleave(2)
        logits = torch.logit(prob).reshape(-1, 1).requires_grad_()
        fixed = select_queries(bev, logits, .1, .75, False)
        self.assertEqual(fixed.tolist(), [0, 2, 4, 6, 1, 3, 5, 7])
        train = select_queries(bev, logits, .1, .75, True)
        self.assertEqual(train.unique().numel(), 8)
        self.assertEqual(train.reshape(2, 4)[:, :3].tolist(), [[0, 2, 4], [1, 3, 5]])
        self.assertTrue(torch.equal(bev.indices[train, 0], bev.indices[fixed, 0]))
        ties = select_queries(bev, logits * 0, .1, .75, False)
        self.assertEqual(bev.indices[ties, 2].tolist(), list(range(4)) * 2)

    def test_neighbors_against_brute_force(self):
        bev, _ = sample()
        coords = [[b, z, y, x] for b in (0, 2) for z in range(9) for y in range(8)
                  for x in range(8) if (5 * y + z + x) % 3 != 0]
        coords = [coords[j] for j in torch.randperm(len(coords)).tolist()]
        c3 = sparse(coords, [9, 8, 8], 64)
        ids, valid = c3_neighbors(bev.indices, c3, branch().offsets, 16)
        for i, (batch, y, x) in enumerate(bev.indices.tolist()):
            expected = sorted(((cy - 2*y)**2 + (cx - 2*x)**2, cy, cx, z, j)
                              for j, (b, z, cy, cx) in enumerate(coords) if b == batch
                              and abs(cy - 2*y) <= 1 and abs(cx - 2*x) <= 1)
            self.assertEqual(ids[i, valid[i]].tolist(), [item[-1] for item in expected[:16]])

    def test_point_head_reference_and_gradient(self):
        m = branch().eval()
        bev, c3 = sample()
        out, logits, rows = m(bev, c3)
        self.assertEqual(sorted(rows.tolist()), [0, 1, 2])
        self.assertTrue(torch.equal(out.indices, bev.indices))
        self.assertTrue(torch.equal(out.features[3], bev.features[3]))
        # For query (batch=0,y=1,x=1) there are exactly two observed voxels.
        geom = torch.tensor([[-1., -1., -4.65], [0., 1., -1.05]])
        local = m.encode(torch.cat([c3.features[[1, 3]], geom], 1)).relu().max(0).values
        ctx = torch.cat([bev.features[2], local, torch.tensor([2./16]), logits[2]])
        h = ctx
        for layer in m.layers:
            h = torch.cat([layer(h).relu(), logits[2]])
        expected = bev.features[2] + m.gate(ctx).sigmoid() * m.project(h)
        torch.testing.assert_close(out.features[2], expected)
        variables = [bev.features, c3.features, *m.parameters()]
        grads = torch.autograd.grad(out.features[2].sum(), variables, retain_graph=True)
        ref = torch.autograd.grad(expected.sum(), variables)
        for a, b in zip(grads, ref):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        self.assertEqual(grads[1][[0, 2, 4]].abs().sum(), 0)

    def test_empty_and_permuted(self):
        m = branch().eval()
        bev, c3 = sample()
        empty = sparse([], [4, 4], 128)
        self.assertIs(m(empty, c3)[0], empty)
        self.assertIs(m(bev, sparse([], [9, 8, 8], 64))[0], bev)
        other = sparse([[1, 1, 0, 0]], [9, 8, 8], 64)
        self.assertTrue(torch.equal(m(bev, other)[0].features, bev.features))
        out = m(bev, c3)[0]

        def permute(x):
            return spconv.SparseConvTensor(x.features.flip(0), x.indices.flip(0), x.spatial_shape, x.batch_size)

        reordered = m(permute(bev), permute(c3))[0]
        torch.testing.assert_close(reordered.features.flip(0), out.features)

    def test_only_selected_rows_change(self):
        m = branch().eval()
        m.fraction = .5
        bev, c3 = sample()
        with torch.no_grad():
            m.coarse.weight.zero_()
            m.project.weight.zero_()
            m.project.bias.fill_(2.)
        out, _, rows = m(bev, c3)
        self.assertEqual(rows.tolist(), [1, 0])
        expected = bev.features.clone()
        expected[:2] += 1.
        torch.testing.assert_close(out.features, expected)

    def test_optimizer_update(self):
        m = branch().train()
        optimizer = build_optimizer(m, config().OPTIMIZATION)
        before = [p.detach().clone() for p in m.parameters()]
        out, logits, rows = m(*sample())
        (out.features.square().mean() + logits.square().mean()).backward()
        optimizer.step()
        for old, p in zip(before, m.parameters()):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)
            self.assertFalse(torch.equal(old, p))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_amp(self):
        m = branch().cuda()
        bev, c3 = sample('cuda', torch.float16)
        with torch.cuda.amp.autocast():
            out, logits, _ = m(bev, c3)
            loss = out.features.float().square().mean() + logits.float().square().mean()
        self.assertEqual(out.features.dtype, bev.features.dtype)
        loss.backward()
        for p in (bev.features, c3.features, *m.parameters()):
            self.assertTrue(torch.isfinite(p.grad).all())


class HeadTests(unittest.TestCase):
    def test_config_neutral_head_and_loss(self):
        base = config('maxpool_classwise_x1536')
        cfg = config()
        base.OPTIMIZATION.NUM_EPOCHS = 160
        self.assertEqual(base.OPTIMIZATION, cfg.OPTIMIZATION)
        self.assertEqual(base.DATA_CONFIG, cfg.DATA_CONFIG)
        self.assertEqual(base.CLASS_NAMES, cfg.CLASS_NAMES)
        expected = base.MODEL
        expected.DENSE_HEAD.NAME = 'VoxelNeXtHeadC1PointRend'
        expected.DENSE_HEAD.C1 = cfg.MODEL.DENSE_HEAD.C1
        self.assertEqual(cfg.MODEL, expected)

        def build(settings):
            with patch.object(torch.Tensor, 'cuda', lambda self: self):
                head = dense_heads.__all__[settings.NAME](model_cfg=settings, input_channels=128,
                    num_class=4, class_names=cfg.CLASS_NAMES, grid_size=np.array([1152, 768, 32]),
                    point_cloud_range=cfg.DATA_CONFIG.POINT_CLOUD_RANGE, voxel_size=[.2, .2, .3])
            for module in head.modules():
                if isinstance(module, spconv.conv.SparseConvolution):
                    module.algo = ConvAlgo.Native
            return head

        original = build(config('maxpool_classwise_x1536').MODEL.DENSE_HEAD)
        head = build(cfg.MODEL.DENSE_HEAD)
        self.assertEqual(sum(p.numel() for p in head.c1.parameters()), 219716)
        missing, extra = head.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(set(missing), {'c1.' + k for k in head.c1.state_dict()})
        self.assertFalse(extra)
        cfg.MODEL.DENSE_HEAD.C1.ENABLED = False
        off = build(cfg.MODEL.DENSE_HEAD)
        off.load_state_dict(original.state_dict())
        torch.nn.init.zeros_(head.c1.project.weight)
        bev = sparse([[0, y, x] for y in range(46, 50) for x in range(70, 74)], [96, 144], 128)
        c3 = sparse([[0, 4, 2*y, 2*x] for _, y, x in bev.indices.tolist()], [9, 192, 288], 64)
        gt = torch.tensor([[[.2, .2, 0., 1., 1., 1., 0., 2.]]])
        for model in (original, off, head):
            model(dict(encoded_spconv_tensor=bev, encoded_spconv_tensor_stride=8, gt_boxes=gt.clone(),
                       multi_scale_3d_features={'x_conv3': c3}, multi_scale_3d_strides={'x_conv3': 4}))
            for key, value in model.forward_ret_dict['pred_dicts'][0].items():
                torch.testing.assert_close(value, original.forward_ret_dict['pred_dicts'][0][key])
        with patch('pcdet.ops.iou3d_nms.iou3d_nms_utils.boxes_aligned_iou3d_gpu',
                   return_value=torch.ones(1, 1)):
            baseline_loss, _ = original.get_loss()
            loss, metrics = head.get_loss()
        target = original.forward_ret_dict['target_dicts']['heatmaps'][0].max(1, keepdim=True).values
        aux = original.hm_loss_func(original.sigmoid(head.c1.coarse(bev.features)), target)
        torch.testing.assert_close(metrics['c1_loss'], aux)
        torch.testing.assert_close(loss, baseline_loss + aux)
        loss.backward()
        self.assertTrue(torch.isfinite(head.c1.coarse.weight.grad).all())


if __name__ == '__main__':
    unittest.main()
