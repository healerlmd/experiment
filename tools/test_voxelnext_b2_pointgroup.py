"""Run from tools with python -m unittest -v test_voxelnext_b2_pointgroup."""
import unittest
from unittest.mock import patch

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo

from pcdet.config import cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.models.backbones_3d.b2_modules import DualGroup
from pcdet.models.backbones_3d.b2_modules.geometry import observations, weak_labels
from pcdet.models.backbones_3d.b2_modules.grouping import components, group_targets
from pcdet.models.backbones_3d.b2_modules.dual_group import point_losses
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler


def config(name='b2_pointgroup'):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


def native(model):
    # spconv's CPU backend lacks fused bias. Use the same bias as an explicit addition.
    def with_bias(layer, inputs, out):
        return out.replace_feature(out.features + layer.cpu_bias)
    for layer in model.modules():
        if isinstance(layer, spconv.conv.SparseConvolution):
            layer.algo = ConvAlgo.Native
            if layer.bias is not None:
                layer.cpu_bias = layer.bias
                layer.bias = None
                layer.register_forward_hook(with_bias)


def sample(device='cpu'):
    # Rows 0..2 form a chain. Row 3 is an expanded C3 site without observations.
    idx = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 4],
                        [2, 0, 0, 0], [2, 0, 0, 1]], dtype=torch.int32, device=device)
    v = idx[[0, 1, 2, 4, 5]].float()
    v[:, 1:] *= 4
    f = torch.rand(6, 8, device=device, requires_grad=True)
    x = spconv.SparseConvTensor(f, idx, [3, 5, 6], 3)
    gt = f.new_zeros((3, 2, 8))
    gt[[0, 2], 0] = f.new_tensor([.5, .1, .15, 1., .4, .6, 0., 2.])
    gt[0, 1] = f.new_tensor([1.7, .1, .15, .5, .4, .6, 0., 2.])
    return x, dict(voxel_coords=v, gt_boxes=gt, cur_epoch=20)


def branch(device='cpu'):
    m = DualGroup(8, config().MODEL.BACKBONE_3D.B2, [0]*3, [.2, .2, .3]).to(device)
    with torch.no_grad():
        m.semantic.bias[2] += 8
    return m


class Operators(unittest.TestCase):
    def test_independent_groups_and_transitive_chain(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [2., 0., 1.1],
                           [1., 0., 0.], [0., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        batch = np.array([0]*6 + [2, 2])
        sem = np.array([1, 1, 1, 1, 2, 0, 1, 1])
        p = components(points, batch, sem, 1.01, 2)
        self.assertEqual(p.tolist(), [0, 0, 0, -1, -1, -1, 1, 1])
        points[1] = points[0]
        points[3] = points[2]
        points[7] = points[6]
        q = components(points, batch, sem, .6, 2)
        self.assertEqual(q.tolist(), [0, 0, 1, 1, -1, -1, 2, 2])
        self.assertEqual(len(components(points[:0], batch[:0], sem[:0], .6, 2)), 0)

    def test_dense_and_boundary(self):
        xyz = np.zeros((601, 3))
        xyz[300:600, 2] = 4.
        xyz[600, 2] = 5.5
        groups = components(xyz, np.zeros(len(xyz)), np.ones(len(xyz)), 1.5, 2)
        self.assertEqual(groups.tolist(), [0]*300 + [1]*301)

    def test_group_iou_ignores_ambiguous_but_counts_misses(self):
        g = np.array([0, 0, 0, 0, 1, 1, 2, 2, -1])
        o = np.array([5, 5, -1, -2, 5, 8, -2, -2, 8])
        target, stats = group_targets(g, o)
        np.testing.assert_allclose(target, [.5, 1/6, -1], atol=1e-6)
        self.assertAlmostEqual(stats['mixed'], .5)
        self.assertAlmostEqual(stats['split'], .5)
        self.assertAlmostEqual(stats['purity'], (2/3 + 1/2)/2, places=6)
        self.assertEqual(group_targets(np.array([0, 0]), np.array([-1, -1]))[0].tolist(), [0])

    def test_geometry_class_overlap_and_offsets(self):
        x, data = sample()
        m = branch()
        v = data['voxel_coords']
        rows, p, xyz, inv, valid = observations(x, v, m.origin, m.voxel_size)
        self.assertEqual(rows.tolist(), [0, 1, 2, 4, 5])
        torch.testing.assert_close(p[1], torch.tensor([.9, .1, .15]))
        gt = data['gt_boxes']
        owner, labels, centers = weak_labels(xyz, v[:, 0], inv, valid, gt)
        self.assertEqual(owner.tolist(), [0, 0, 1, 4, 4])
        self.assertEqual(labels.tolist(), [2]*5)
        torch.testing.assert_close(centers[0], torch.tensor([.5, .1, .15]))
        losses = point_losses(torch.zeros(5, 5), centers-p, labels, centers-p, m.class_weights)
        self.assertAlmostEqual(losses[1].item(), 0.)
        self.assertAlmostEqual(losses[2].item(), 0., places=5)
        gt[0, 1] = torch.tensor([.1, .1, .15, .4, 1.9, .6, np.pi/2, 1])
        owner, labels, _ = weak_labels(xyz, v[:, 0], inv, valid, gt)
        self.assertEqual(owner.tolist(), [-2, -2, -1, 4, 4])
        self.assertEqual(labels.tolist(), [-1, -1, 0, 2, 2])


class ModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(666)

    def test_warmup_optimizer_and_step(self):
        x, data = sample()
        m = branch()
        opt = build_optimizer(m, config().OPTIMIZATION)
        schedule, _ = build_scheduler(opt, 307, 160, -1, config().OPTIMIZATION)
        schedule.step(6140)
        self.assertCountEqual([id(p) for p in m.parameters()],
                              [id(p) for g in opt.param_groups for p in g['params']])
        data['cur_epoch'] = 19
        self.assertIs(m(x, data), x)
        self.assertNotIn('b2_score_loss', data['b2_stats'])
        data['b2_aux'].backward()
        self.assertIsNone(m.project.weight.grad)
        opt.zero_grad()
        data['cur_epoch'] = 20
        before = {k: p.detach().clone() for k, p in m.named_parameters()}
        y = m(x, data)
        self.assertTrue(torch.equal(y.features, x.features))
        self.assertGreater(data['b2_stats']['b2_p_groups'], 0)
        self.assertEqual(data['b2_stats']['b2_p_coverage'], 1.)
        self.assertIn('b2_score_loss', data['b2_stats'])
        (y.features.square().mean() + data['b2_aux']).backward()
        opt.step()
        for k, p in m.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), k)
            self.assertFalse(torch.equal(before[k], p), k)
        self.assertTrue(torch.isfinite(x.features.grad).all())
        self.assertFalse(torch.equal(m.eval()(x, data).features, x.features))

    def test_modes_permutation_isolation_and_no_gt(self):
        x, data = sample()
        m = branch().eval()
        with torch.no_grad():
            torch.nn.init.eye_(m.project.weight)
            m.offset_out.weight.zero_()
            m.offset_out.bias.zero_()
            for param in m.score.parameters():
                param.zero_()
        # P groups the 0.8 m chain. Q with zero offset and 0.6 m radius is empty.
        data.pop('gt_boxes')
        expected = x.features.clone()
        expected[:3] += .5 * x.features[:3].mean(0)
        expected[4:] += .5 * x.features[4:].mean(0)
        for mode in ('both', 'original', 'shifted', 'disabled'):
            m.cfg.MODE = mode
            out = m(x, data)
            torch.testing.assert_close(out.features, expected if mode in ('both', 'original') else x.features)
            self.assertTrue(torch.equal(out.indices, x.indices))
        m.cfg.MODE = 'both'
        perm = torch.tensor([5, 2, 0, 3, 4, 1])
        shuffled = spconv.SparseConvTensor(x.features[perm], x.indices[perm], x.spatial_shape, 3)
        torch.testing.assert_close(m(shuffled, dict(voxel_coords=data['voxel_coords'].flip(0))).features,
                                   expected[perm])

    def test_shifted_writeback_and_normalization(self):
        x, data = sample()
        m = branch().eval()
        # Only the first two sites in each scene coincide after applying the offset.
        offsets = torch.zeros(5, 3)
        offsets[[1, 4], 0] = -.8
        with torch.no_grad():
            torch.nn.init.eye_(m.project.weight)
            for param in m.score.parameters():
                param.zero_()
            m.score[-1].bias.fill_(np.log(3.))  # score 0.75
        with patch.object(m.offset_out, 'forward', return_value=offsets):
            m.cfg.MODE = 'shifted'
            expected = x.features.clone()
            for start in (0, 4):
                expected[start:start+2] += .75 * x.features[start:start+2].mean(0)
            torch.testing.assert_close(m(x, data).features, expected)
            m.cfg.MODE = 'both'
            expected = x.features.clone()
            expected[:2] += .5 * (x.features[:3].mean(0) + x.features[:2].mean(0))
            expected[2] += .75 * x.features[:3].mean(0)
            expected[4:] += x.features[4:].mean(0)
            torch.testing.assert_close(m(x, data).features, expected)

    def test_all_ambiguous(self):
        x, data = sample()
        m = branch()
        data['gt_boxes'][:] = torch.tensor([1., 0., 0., 6., 2., 2., 0., 1.])
        m(x, data)
        self.assertEqual(data['b2_stats']['b2_ambiguous'], 5)
        self.assertEqual(data['b2_aux'].item(), 0.)
        data['b2_aux'].backward()
        self.assertTrue(torch.isfinite(x.features.grad).all())

    def test_empty_singleton_and_background(self):
        x, data = sample()
        m = branch()
        data['gt_boxes'] = data['gt_boxes'][:, :0]
        for n in (0, 1, 6):
            s = spconv.SparseConvTensor(x.features[:n], x.indices[:n], x.spatial_shape, 3)
            out = m(s, data)
            self.assertTrue(torch.equal(out.features, s.features))
            self.assertTrue(torch.isfinite(data['b2_aux']))
            data['b2_aux'].backward()
        with torch.no_grad():
            m.semantic.bias[0] += 30
        self.assertIs(m(x, data), x)
        self.assertEqual(data['b2_stats']['b2_foreground'], 0)
        self.assertEqual(data['b2_stats']['b2_q_coverage'], 0.)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_and_amp(self):
        for amp in (True, False):
            m = branch('cuda')
            x, data = sample('cuda')
            if amp:
                x = x.replace_feature(x.features.half())
            with torch.cuda.amp.autocast(enabled=amp):
                y = m(x, data)
                loss = y.features.float().sum() + data['b2_aux']
            loss.backward()
            self.assertEqual(y.features.dtype, x.features.dtype)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))


class IntegrationTests(unittest.TestCase):
    def test_baseline_and_detector_step(self):
        base = config('maxpool_classwise_x1536')
        cfg = config()
        self.assertEqual(base.DATA_CONFIG, cfg.DATA_CONFIG)
        self.assertEqual(base.CLASS_NAMES, cfg.CLASS_NAMES)
        base.OPTIMIZATION.update(NUM_EPOCHS=160, PASS_EPOCH_TO_MODEL=True)
        self.assertEqual(base.OPTIMIZATION, cfg.OPTIMIZATION)
        for name in ('NAME', 'DENSE_HEAD', 'VFE', 'POST_PROCESSING'):
            self.assertEqual(base.MODEL[name], cfg.MODEL[name])
        self.assertEqual(base.MODEL.BACKBONE_3D, {k: v for k, v in cfg.MODEL.BACKBONE_3D.items() if k != 'B2'})
        dataset = EasyDict(class_names=cfg.CLASS_NAMES, point_feature_encoder=EasyDict(num_point_features=4),
                           grid_size=np.array([1152, 768, 32]), point_cloud_range=cfg.DATA_CONFIG.POINT_CLOUD_RANGE,
                           voxel_size=[.2, .2, .3], depth_downsample_factor=None)
        with patch.object(torch.Tensor, 'cuda', lambda self: self):
            torch.manual_seed(666)
            baseline = build_network(base.MODEL, 4, dataset)
            torch.manual_seed(666)
            model = build_network(cfg.MODEL, 4, dataset)
        b2 = model.backbone_3d.b2
        self.assertEqual(sum(p.numel() for p in b2.parameters()), 17737)
        state = model.state_dict()
        for key, tensor in baseline.state_dict().items():
            self.assertTrue(torch.equal(tensor, state[key]), key)
        missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
        self.assertFalse(unexpected)
        expected = {'backbone_3d.b2.' + k for k in b2.state_dict() if not k.endswith('num_batches_tracked')}
        self.assertEqual(set(missing), expected)
        del baseline, state
        native(model)
        coords = torch.tensor([[0, z, y, x] for x in range(560, 620, 4)
                               for y in range(372, 392, 4) for z in (14, 18)])
        batch = dict(voxels=torch.randn(len(coords), 1, 4), voxel_coords=coords,
                     voxel_num_points=torch.ones(len(coords)), batch_size=1, cur_epoch=20,
                     gt_boxes=torch.tensor([[[0., 0., 0., 2., 2., 2., 0., 2.]]]))
        with torch.no_grad():
            b2.semantic.bias[2] += 20
        with patch('pcdet.ops.iou3d_nms.iou3d_nms_utils.boxes_aligned_iou3d_gpu',
                   return_value=torch.ones(1, 1)):
            ret, metrics, _ = model(batch)
        self.assertGreater(metrics['b2_p_groups'], 0)
        self.assertGreater(metrics['b2_positive'], 0)
        torch.testing.assert_close(ret['loss'], metrics['rpn_loss'] + metrics['b2_loss'])
        ret['loss'].backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertGreater(b2.project.weight.grad.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
