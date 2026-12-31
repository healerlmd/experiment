"""Run from tools with python -m unittest -v test_voxelnext_ptv3."""
import copy
import unittest

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo

from pcdet.config import cfg_from_yaml_file
from pcdet.models import backbones_3d
from pcdet.models.backbones_3d.ptv3_modules import SparsePTv3
from pcdet.models.backbones_3d.ptv3_modules.serialization import curve_table, serialized_patches
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler


def config(name='ptv3'):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


def native_cpu(model):
    for layer in model.modules():
        if isinstance(layer, spconv.conv.SparseConvolution):
            layer.algo = ConvAlgo.Native
    return model


def module(channels=8):
    settings = config().MODEL.BACKBONE_3D.PTV3
    settings.NUM_HEADS = 2
    return native_cpu(SparsePTv3(channels, settings, (3, 8, 24), [3.2, 3.2, 4.8]))


def sites():
    # Includes a missing batch, a short scene, a singleton and a full patch.
    return torch.tensor([(b, i % 3, i // 12, i % 12) for b, n in enumerate([37, 0, 4, 1, 16])
                         for i in range(n)], dtype=torch.int32)


def sparse(features, coords):
    return spconv.SparseConvTensor(features, coords, [3, 8, 24], 5)


class SerializationTests(unittest.TestCase):
    def test_curve_keys(self):
        table, shift = curve_table((2, 2, 2), ['hilbert', 'z'])
        self.assertEqual(shift, 3)
        self.assertEqual(table[0].flatten().tolist(), [0, 7, 3, 4, 1, 6, 2, 5])
        self.assertEqual(table[1].flatten().tolist(), [0, 4, 2, 6, 1, 5, 3, 7])
        table, shift = curve_table((3, 48, 72), ['hilbert', 'z'])
        self.assertEqual(shift, 21)
        for codes in table:
            self.assertEqual(codes.unique().numel(), codes.numel())
        self.assertFalse(torch.equal(table[0].flatten().argsort(), table[1].flatten().argsort()))

    def test_tail_and_inverse_per_scene(self):
        coords = sites()
        coords = coords[torch.randperm(len(coords))]
        table, shift = curve_table((3, 8, 24), ['hilbert', 'z'])
        rows, inverse, valid = serialized_patches(coords, 5, table, shift, 16)
        self.assertEqual(valid.sum(1).tolist(), [16, 16, 16, 4, 1, 16])
        for lut, order, inv in zip(table, rows, inverse):
            self.assertTrue(torch.equal(order.flatten()[inv], torch.arange(len(coords))))
            self.assertTrue((coords[order, 0] == coords[order[:, :1], 0]).all())
            for b, n in enumerate([37, 0, 4, 1, 16]):
                ids = [i for i, p in enumerate(coords) if p[0] == b]
                ids.sort(key=lambda i: int(lut[tuple(coords[i, 1:].long())]))
                expected = ids + ids[-16:-(n % 16)] if n > 16 and n % 16 else ids
                mask = valid & (coords[order, 0] == b)
                self.assertEqual(order[mask].tolist(), expected)

    def test_invalid_settings(self):
        for field, value in [('NUM_HEADS', 3), ('ORDERS', []), ('PATCH_SIZE', 0), ('MAX_DISTANCE_M', 0)]:
            cfg = config().MODEL.BACKBONE_3D.PTV3
            cfg[field] = value
            with self.assertRaises(ValueError):
                SparsePTv3(8, cfg, (3, 8, 24), [3.2, 3.2, 4.8])


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)

    def test_metric_boundary_output_and_gradients(self):
        m = module()
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 10], [0, 0, 0, 11], [0, 1, 0, 10]],
                              dtype=torch.int32)
        rows, inv, valid = serialized_patches(coords, 1, m.table, m.batch_shift, 16)
        allowed = m.distance_mask(coords, rows[0], valid)
        self.assertEqual(set(rows[0, 0, allowed[0, inv[0, 0]]].tolist()), {0, 1})
        attn = m.blocks[0].attn
        feat = torch.randn(4, 8, requires_grad=True)
        out = attn(feat, rows[0], inv[0], allowed)
        q, k, v = attn.qkv(feat).view(4, 3, 2, 4).unbind(1)
        expected = []
        for i, keys in enumerate([[0, 1], [0, 1, 2, 3], [1, 2, 3], [1, 2, 3]]):
            score = (q[i] * k[keys]).sum(-1) / 2
            expected.append((score.softmax(0).unsqueeze(-1) * v[keys]).sum(0))
        expected = attn.proj(torch.stack(expected).reshape(4, 8))
        torch.testing.assert_close(out, expected)
        inputs = [feat, *attn.parameters()]
        a = torch.autograd.grad(out[0].sum(), inputs)
        b = torch.autograd.grad(expected[0].sum(), inputs)
        for actual, ref in zip(a, b):
            torch.testing.assert_close(actual, ref)
        self.assertGreater(a[0][1].abs().sum().item(), 0.)
        self.assertEqual(a[0][2:].abs().sum().item(), 0.)

    def test_empty_permutation_and_batch_isolation(self):
        model = module().eval()
        # spconv 2.3.6 only supports unfused bias on CPU. Keep LN/attention in eval.
        for block in model.blocks:
            block.cpe[0].train()
        coords = sites()
        feat = torch.randn(len(coords), 8)
        empty = sparse(feat[:0], coords[:0])
        self.assertIs(model(empty), empty)
        baseline = model(sparse(feat, coords))
        self.assertTrue(torch.isfinite(baseline.features).all())
        perm = torch.randperm(len(coords))
        result = model(sparse(feat[perm], coords[perm]))
        self.assertTrue(torch.equal(result.indices, coords[perm]))
        torch.testing.assert_close(result.features, baseline.features[perm], atol=3e-6, rtol=1e-5)
        for b in (0, 2, 3, 4):
            select = coords[:, 0] == b
            alone = model(sparse(feat[select], coords[select]))
            torch.testing.assert_close(alone.features, baseline.features[select], atol=3e-6, rtol=1e-5)

    def test_optimizer_and_coordinate_mutation(self):
        m = module().train()
        cfg = config().OPTIMIZATION
        opt = build_optimizer(m, cfg)
        scheduler, _ = build_scheduler(opt, 10, cfg.NUM_EPOCHS, -1, cfg)
        scheduler.step(0)
        params = list(m.parameters())
        self.assertCountEqual([id(p) for g in opt.param_groups for p in g['params']], list(map(id, params)))
        before = [p.detach().clone() for p in params]
        coords = sites()
        features = torch.randn(len(coords), 8, requires_grad=True)
        result = m(sparse(features, coords))
        coords[:, 1:] *= 2
        result.features.square().mean().backward()
        for p in [features] + params:
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        opt.step()
        for old, new in zip(before, params):
            self.assertFalse(torch.equal(old, new))

    @unittest.skipUnless(torch.cuda.is_available(), 'No CUDA device')
    def test_cuda_fp32_and_amp(self):
        for amp in (False, True):
            m = SparsePTv3(128, config().MODEL.BACKBONE_3D.PTV3, (3, 8, 24), [3.2, 3.2, 4.8]).cuda()
            coords = sites().cuda()
            features = torch.randn(len(coords), 128, device='cuda', requires_grad=True)
            with torch.cuda.amp.autocast(enabled=amp):
                out = m(sparse(features, coords))
                loss = out.features.float().square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for p in [features, *m.parameters()]:
                self.assertTrue(torch.isfinite(p.grad).all())


class BackboneTests(unittest.TestCase):
    def build(self, enabled):
        cfg = config().MODEL.BACKBONE_3D
        cfg.PTV3.ENABLED = enabled
        cfg.CHANNELS = [4, 8, 8, 16, 16]
        cfg.OUT_CHANNEL = 16
        return native_cpu(backbones_3d.__all__[cfg.NAME](cfg, 4, np.array([64, 64, 32]),
                                                        voxel_size=[.2, .2, .3]))

    def test_preserve_baseline_and_config(self):
        cfg = config()
        baseline = config('maxpool_classwise_x1536')
        self.assertEqual(cfg.DATA_CONFIG, baseline.DATA_CONFIG)
        self.assertEqual(cfg.CLASS_NAMES, baseline.CLASS_NAMES)
        for name in ('VFE', 'DENSE_HEAD', 'POST_PROCESSING'):
            self.assertEqual(cfg.MODEL[name], baseline.MODEL[name])
        baseline.OPTIMIZATION.NUM_EPOCHS = 160
        self.assertEqual(cfg.OPTIMIZATION, baseline.OPTIMIZATION)
        model = backbones_3d.__all__[cfg.MODEL.BACKBONE_3D.NAME](
            cfg.MODEL.BACKBONE_3D, 4, np.array([1152, 768, 32]), voxel_size=[.2, .2, .3])
        self.assertIs(type(model).forward, backbones_3d.VoxelResBackBone8xVoxelNeXt.forward)
        attention = model.conv5.ptv3
        self.assertEqual(sum(p.numel() for p in attention.parameters()), 1315072)
        self.assertEqual(tuple(attention.table.shape), (2, 3, 48, 72))
        self.assertEqual(attention.patch_size, 16)
        self.assertEqual(attention.radius, 32.)
        self.assertEqual(attention.blocks[0].attn.heads, 8)
        self.assertEqual(cfg.MODEL.BACKBONE_3D.PTV3.ORDERS, ['hilbert', 'z'])

    def test_baseline_identity_and_backbone_backward(self):
        torch.manual_seed(666)
        base = self.build(False)
        model = self.build(True)
        self.assertFalse(hasattr(base.conv5, 'ptv3'))
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertEqual(len(missing), 36)
        self.assertTrue(all(k.startswith('conv5.ptv3.') for k in missing))
        coords = torch.randint(0, 32, (320, 4), dtype=torch.int32)
        coords[:, 0] = torch.arange(len(coords)) % 2
        coords = coords.unique(dim=0)
        sample = dict(voxel_features=torch.randn(len(coords), 4), voxel_coords=coords, batch_size=2)
        m = model.conv5.ptv3
        original = copy.deepcopy(m.state_dict())
        with torch.no_grad():
            for block in m.blocks:
                for layer in [block.cpe[-1], block.attn.proj, block.mlp[-1]]:
                    layer.weight.zero_()
                    layer.bias.zero_()
            expected = base(copy.deepcopy(sample))['encoded_spconv_tensor']
            result = model(copy.deepcopy(sample))['encoded_spconv_tensor']
            self.assertTrue(torch.equal(result.indices, expected.indices))
            torch.testing.assert_close(result.features, expected.features)
        m.load_state_dict(original)
        output = model(sample)
        self.assertEqual(output['encoded_spconv_tensor_stride'], 8)
        bev = output['encoded_spconv_tensor']
        self.assertTrue(torch.equal(bev.indices, expected.indices))
        self.assertFalse(torch.equal(bev.features, expected.features))
        bev.features.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)


if __name__ == '__main__':
    unittest.main()
