"""Run in tools/ with python -m unittest test_voxelnext_lion -v."""
import unittest

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo

from pcdet.config import cfg_from_yaml_file
from pcdet.models import backbones_3d
from pcdet.models.backbones_3d.lion_modules.lion_layer import LIONLayer, group_indices
from pcdet.models.backbones_3d.lion_modules.mamba import MambaMixer
from mamba_ssm import Mamba
from pcdet.models.backbones_3d.lion_modules.sparse_adaptive_fusion import SparseAdaptiveFusion, interpolate
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler


def config(name):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


def bev(coords, values, size):
    return spconv.SparseConvTensor(torch.tensor(values, dtype=torch.float32),
                                   torch.tensor(coords, dtype=torch.int32), [size, size], 2)


class ModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_mamba_mixer_uses_installed_mamba_modules(self):
        mixer = MambaMixer(8, dict(D_STATE=4, D_CONV=3, EXPAND=2, BIDIRECTIONAL=True))
        self.assertIsInstance(mixer.forward_mamba, Mamba)
        self.assertIsInstance(mixer.reverse_mamba, Mamba)
        self.assertIsNot(mixer.forward_mamba, mixer.reverse_mamba)

    def test_mamba_state_optimizer(self):
        cfg = config('lion').OPTIMIZATION
        mixer = MambaMixer(8, {})
        # Simulate a device conversion that replaces the Parameter objects.
        for module in (mixer.forward_mamba, mixer.reverse_mamba):
            for name in ('A_log', 'D'):
                setattr(module, name, torch.nn.Parameter(getattr(module, name).detach().clone()))
        optimizer = build_optimizer(mixer, cfg)
        scheduler, _ = build_scheduler(optimizer, 10, 10, -1, cfg)
        scheduler.step(1)
        state = [p for name, p in mixer.named_parameters() if name.endswith(('.A_log', '.D'))]
        self.assertEqual(len(state), 4)
        before = [p.detach().clone() for p in state]
        for p in state:
            p.grad = torch.zeros_like(p)
        optimizer.step()
        for p, initial in zip(state, before):
            self.assertTrue(torch.equal(p, initial))
            p.grad = torch.ones_like(p)
        optimizer.step()
        for p, initial in zip(state, before):
            self.assertFalse(torch.equal(p, initial))

    @unittest.skipUnless(torch.cuda.is_available(), 'Mamba selective scan requires CUDA')
    def test_mamba_training_group(self):
        cfg = config('lion').MODEL.BACKBONE_3D.LOCAL_GLOBAL_FUSION
        mixer = MambaMixer(cfg.CHANNELS, cfg).cuda()
        for amp in (False, True):
            with self.subTest(amp=amp):
                mixer.zero_grad()
                x = torch.randn(1, cfg.GROUP_SIZE, cfg.CHANNELS, device='cuda', requires_grad=True)
                with torch.cuda.amp.autocast(enabled=amp):
                    y = mixer(x)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(y.isfinite().all())
                y.float().abs().mean().backward()
                for p in [x, *mixer.parameters()]:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(p.grad.isfinite().all())

    def test_group_padding_and_restore_indices(self):
        batch = torch.tensor([0, 0] + [2] * 6 + [3] * 4)
        pad, keep = group_indices(batch, 4)
        self.assertEqual(pad.tolist(), [0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 8, 9, 10, 11])
        self.assertTrue(torch.equal(pad[keep], torch.arange(12)))

    def test_lion_layer_batch_isolation(self):
        if not torch.cuda.is_available():
            self.skipTest('Mamba selective scan requires CUDA')
        batch = torch.tensor([0, 0] + [2] * 6 + [3] * 4)
        layer = LIONLayer(8, dict(GROUP_SIZE=4, SHIFT=True, WINDOW_SHAPE=[3, 4, 2])).eval()
        layer = layer.cuda()
        coords = torch.stack((batch, batch * 0, torch.arange(12) % 3, torch.arange(12)), dim=1)
        coords = coords.cuda()
        batch = batch.cuda()
        features = torch.randn(12, 8, device='cuda')
        order = torch.randperm(12, device='cuda')
        out = layer(features[order], coords[order], [3, 8, 12])[order.argsort()]
        for i in (0, 2, 3):
            single = coords[batch == i].clone()
            single[:, 0] = 0
            torch.testing.assert_close(out[batch == i], layer(features[batch == i], single, [3, 8, 12]))

    def test_sparse_interpolation_and_boundaries(self):
        level = bev([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]], [[70], [6], [1], [2]], 2)
        queries = torch.tensor([[0, 1, 1], [0, 0, 1], [0, 2, 2], [0, 3, 3], [1, 1, 1], [0, 0, 3]])
        feat, valid = interpolate(level, level.features, queries, 2)
        self.assertEqual(valid.tolist(), [True, True, False, False, True, True])
        torch.testing.assert_close(feat[:, 0], torch.tensor([3., 1.5, 0., 0., 70., 2.]))

    def test_union_residual_and_input_preservation(self):
        levels = [bev([[0, 0, 0], [1, 3, 3]], [[1, 2], [3, 4]], 8),
                  bev([[0, 0, 0], [1, 2, 2]], [[5, 6], [7, 8]], 4),
                  bev([[0, 1, 1]], [[9, 10]], 2)]
        saved = [b.indices.clone() for b in levels]
        out = SparseAdaptiveFusion(2, dict(LAYER_SCALE_INIT=0))(*levels)
        self.assertEqual(out.indices.tolist(), [[0, 0, 0], [0, 4, 4], [1, 3, 3], [1, 4, 4]])
        self.assertEqual(out.features.tolist(), [[6, 8], [9, 10], [3, 4], [7, 8]])
        self.assertTrue(all(torch.equal(b.indices, i) for b, i in zip(levels, saved)))


class BackboneTests(unittest.TestCase):
    @staticmethod
    def build(cfg):
        b = cfg.MODEL.BACKBONE_3D
        model = backbones_3d.__all__[b.NAME](b, 128, np.array([64, 64, 32]))
        # CPU spconv needs Native and training-mode bias handling.
        for module in model.modules():
            if isinstance(module, spconv.conv.SparseConvolution):
                module.algo = ConvAlgo.Native
        return model.train()

    @staticmethod
    def sample():
        torch.manual_seed(23)
        coords = torch.randint(0, 32, (128, 4), dtype=torch.int32)
        coords[:, 0] = torch.arange(128) % 2
        coords = torch.unique(coords, dim=0)
        return dict(voxel_features=torch.randn(len(coords), 128, requires_grad=True),
                    batch_size=2, voxel_coords=coords)

    def test_switches_off_and_zero_scales_reproduce_baseline(self):
        if not torch.cuda.is_available():
            self.skipTest('Mamba selective scan requires CUDA')
        base = self.build(config('pvtransformer_classwise_x1536')).cuda()
        sample = self.sample()
        sample['voxel_features'] = sample['voxel_features'].cuda()
        sample['voxel_coords'] = sample['voxel_coords'].cuda()
        with torch.no_grad():
            raw = base(sample)['encoded_spconv_tensor']
            for enabled in (False, True):
                cfg = config('lion_fusion')
                b = cfg.MODEL.BACKBONE_3D
                b.LOCAL_GLOBAL_FUSION.GROUP_SIZE = 32
                for branch in (b.LOCAL_GLOBAL_FUSION, b.MULTI_SCALE_FUSION):
                    branch.ENABLED = enabled
                    branch.LAYER_SCALE_INIT = 0.
                model = self.build(cfg).cuda()
                missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
                self.assertFalse(unexpected)
                self.assertEqual(bool(missing), enabled)
                out = model(sample)['encoded_spconv_tensor']
                self.assertTrue(torch.equal(out.indices, raw.indices))
                torch.testing.assert_close(out.features, raw.features, rtol=2e-4, atol=2e-4)

    def test_ablation_configs_and_optimizer(self):
        baseline = config('pvtransformer_classwise_x1536')
        for name, local, multi, gate in [('lion', True, False, True), ('aligned_fusion', False, True, False),
                                         ('adaptive_fusion', False, True, True), ('lion_fusion', True, True, True)]:
            with self.subTest(name=name):
                cfg = config(name)
                for key in ('VFE', 'DENSE_HEAD', 'POST_PROCESSING'):
                    self.assertEqual(cfg.MODEL[key], baseline.MODEL[key])
                self.assertEqual(cfg.DATA_CONFIG, baseline.DATA_CONFIG)
                self.assertEqual(cfg.OPTIMIZATION, baseline.OPTIMIZATION)
                b = cfg.MODEL.BACKBONE_3D
                self.assertEqual(b.LOCAL_GLOBAL_FUSION.GROUP_SIZE, 2048)
                b.LOCAL_GLOBAL_FUSION.GROUP_SIZE = 32
                model = self.build(cfg)
                self.assertEqual(hasattr(model.conv4[2], 'lion'), local)
                self.assertEqual(model.multi_scale_fusion is not None, multi)
                if multi:
                    self.assertEqual(model.multi_scale_fusion.gate is not None, gate)
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = model.to(device)
                optimizer = build_optimizer(model, cfg.OPTIMIZATION)
                params = [id(p) for group in optimizer.opt.param_groups for p in group['params']]
                self.assertCountEqual(params, [id(p) for p in model.parameters()])
                self.assertEqual(len(optimizer.opt.param_groups), 4 if local else 2)
                if local:
                    state = [p for key, p in model.named_parameters() if key.endswith(('.A_log', '.D'))]
                    self.assertEqual(len(state), 8)
                    self.assertCountEqual([id(p) for p in optimizer.opt.param_groups[2]['params']],
                                          [id(p) for p in state])
                if local and not torch.cuda.is_available():
                    self.assertTrue(any(isinstance(m, Mamba) for m in model.modules()))
                    continue
                batch = self.sample()
                batch['voxel_features'] = batch['voxel_features'].to(device).detach().requires_grad_()
                batch['voxel_coords'] = batch['voxel_coords'].to(device)
                out = model(batch)
                self.assertEqual(out['encoded_spconv_tensor_stride'], 8)
                features = out['encoded_spconv_tensor'].features
                self.assertEqual(features.size(1), 128)
                self.assertTrue(features.isfinite().all())
                features.square().mean().backward()
                self.assertTrue(batch['voxel_features'].grad.isfinite().all())
                for key, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(p.grad.isfinite().all(), key)
                scales = [p for k, p in model.named_parameters() if k.endswith('.scale.weight')]
                before = [s.detach().clone() for s in scales]
                optimizer.step()
                self.assertEqual(len(scales), int(local) + int(multi))
                for prev, current in zip(before, scales):
                    self.assertFalse(torch.equal(prev, current))
                del model, optimizer, out, features, batch, scales


if __name__ == '__main__':
    unittest.main()
