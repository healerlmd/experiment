"""Run from tools with python -m unittest test_voxelnext_stratified -v."""
import copy
import itertools
import unittest
from unittest import mock

import _init_path
import numpy as np
import torch
from easydict import EasyDict
from spconv.core import ConvAlgo

from pcdet.config import cfg_from_yaml_file
from pcdet.models.backbones_3d.spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt
from pcdet.models.backbones_3d.spconv_backbone_voxelnext_stratified import VoxelResBackBone8xVoxelNeXtStratified
from pcdet.models.backbones_3d.stratified_modules.neighbor_search import build_stratified_neighbors
from pcdet.models.backbones_3d.stratified_modules.stratified_attention import StratifiedBlock, SparseStratifiedInteraction
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler
import train_voxelnext_stratified as launcher


def configuration():
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_stratified.yaml', EasyDict())


def settings(**kwargs):
    cfg = dict(DEPTH=2, NUM_HEADS=2, QUERY_CHUNK_SIZE=17, CHECKPOINT=False)
    cfg.update(kwargs)
    return cfg


def zero_residual_projections(module):
    """Disable branch outputs only for the baseline identity tests."""
    with torch.no_grad():
        for block in module.blocks:
            block.proj.weight.zero_()
            block.proj.bias.zero_()
            block.mlp[-1].weight.zero_()
            block.mlp[-1].bias.zero_()


def points():
    coords = torch.tensor(list(itertools.product([0, 2], range(3), range(7), range(10))), dtype=torch.int32)
    generator = torch.Generator().manual_seed(29)
    keep = torch.rand(len(coords), generator=generator) > 0.45
    return coords[keep]


def oracle(indices, shifted):
    """Slow independent Python implementation used only on small test inputs."""
    coordinates = indices.tolist()
    small = (4, 4, 2)
    large = (8, 8, 4)
    sample = (2, 2, 2)
    metric = (3.2, 3.2, 4.8)
    small_shift = tuple(v // 2 if shifted else 0 for v in small)
    large_shift = tuple(v // 2 if shifted else 0 for v in large)
    def cell(p, size, shift):
        b, z, y, x = p
        return (b,) + tuple((v + s) // k for v, s, k in zip((x, y, z), shift, size))
    groups = {}
    for i, p in enumerate(coordinates):
        groups.setdefault(cell(p, sample, large_shift), []).append(i)
    def priority(i):
        p = coordinates[i]
        xyz = p[3], p[2], p[1]
        score = sum(((2 * ((v + sh) % k) + 1 - k) * m) ** 2
                    for v, sh, k, m in zip(xyz, large_shift, sample, metric))
        return score, tuple(p)
    representatives = [min(rows, key=priority) for rows in groups.values()]
    result = []
    for p in coordinates:
        local = {i for i, q in enumerate(coordinates) if cell(p, small, small_shift) == cell(q, small, small_shift)}
        far = {i for i in representatives if cell(p, large, large_shift) == cell(coordinates[i], large, large_shift)}
        result.append(local | far)
    return result


class NeighborTests(unittest.TestCase):
    def test_against_independent_oracle_and_batch_isolation(self):
        coords = points()
        for shifted in (False, True):
            with self.subTest(shifted=shifted):
                actual = build_stratified_neighbors(coords, [3, 7, 10], shifted=shifted, voxel_size=(3.2, 3.2, 4.8))
                self.assertEqual(actual.shape, (len(coords), 64))
                expected = oracle(coords, shifted)
                for i, row in enumerate(actual):
                    valid = row[row >= 0].tolist()
                    self.assertEqual(set(valid), expected[i])
                    self.assertEqual(len(valid), len(set(valid)))
                    self.assertIn(i, valid)
                    self.assertTrue(all(coords[j, 0] == coords[i, 0] for j in valid))

    def test_permutation_invariance(self):
        coords = points()
        order = torch.randperm(len(coords))
        for shift in (False, True):
            original = build_stratified_neighbors(coords, [3, 7, 10], shifted=shift)
            permuted = build_stratified_neighbors(coords[order], [3, 7, 10], shifted=shift)
            for row, original_row in enumerate(order):
                actual = order[permuted[row][permuted[row] >= 0]].tolist()
                expected = original[original_row][original[original_row] >= 0].tolist()
                self.assertEqual(set(actual), set(expected))

    def test_shift_changes_local_window_membership(self):
        coords = torch.tensor([[0, 0, 0, 3], [0, 0, 0, 4]], dtype=torch.int32)
        normal = build_stratified_neighbors(coords, [4, 8, 8])
        shifted = build_stratified_neighbors(coords, [4, 8, 8], shifted=True)
        self.assertEqual(set(normal[0, :32][normal[0, :32] >= 0].tolist()), {0})
        self.assertEqual(set(shifted[0, :32][shifted[0, :32] >= 0].tolist()), {0, 1})

    def test_full_local_window_retained(self):
        coords = torch.tensor([[0, z, y, x] for z, y, x in itertools.product(range(2), range(4), range(4))])
        actual = build_stratified_neighbors(coords, [4, 8, 8])
        self.assertTrue(torch.equal((actual[:, :32] >= 0).sum(1), torch.full((32,), 32)))
        self.assertTrue((actual[:, 32:] == -1).all())

    def test_empty_singleton_and_invalid_settings(self):
        self.assertEqual(build_stratified_neighbors(torch.empty(0, 4, dtype=torch.int32), [4, 8, 8]).shape, (0, 64))
        coords = torch.tensor([[2, 0, 0, 0]], dtype=torch.int32)
        actual = build_stratified_neighbors(coords, [4, 8, 8])
        self.assertEqual(actual[actual >= 0].tolist(), [0])
        with self.assertRaises(ValueError):
            build_stratified_neighbors(coords, [4, 8, 8], sample_shape=(3, 2, 2))
        with self.assertRaises(ValueError):
            build_stratified_neighbors(coords, [4, 8, 8], window_shape=(0, 4, 2))


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_direct_attention_formula(self):
        block = StratifiedBlock(8, settings(NUM_HEADS=2), (3.2, 3.2, 4.8), False)
        query, key, value = [torch.randn(3, 2, 4) for _ in range(3)]
        xyz = torch.tensor([[0, 0, 0], [1, 0, 0], [5, 0, 0]])
        neighbors = torch.tensor([[0, 1, 2, -1], [1, 0, -1, -1], [2, 0, 1, -1]])
        actual = block._attention_chunk(query, key, value, xyz, xyz, neighbors)
        expected = []
        for i in range(3):
            js = neighbors[i][neighbors[i] >= 0]
            relative = xyz[i] - xyz[js]
            p = block.relative_position(relative).reshape(len(js), 3, 2, 4)
            pq, pk, pv = p.unbind(1)
            q = query[i] / 2
            logit = (q * key[js]).sum(-1) + (q * pq).sum(-1) + (key[js] * pk).sum(-1)
            expected.append((logit.softmax(0)[..., None] * (value[js] + pv)).sum(0).reshape(8))
        torch.testing.assert_close(actual, torch.stack(expected))

    def test_sparse_interface_and_zero_residual(self):
        coords = points()[:80]
        features = torch.randn(len(coords), 8, requires_grad=True)
        tensor = spconv.SparseConvTensor(features, coords, [3, 7, 10], 3)
        original = coords.clone()
        module = SparseStratifiedInteraction(8, settings(), (3.2, 3.2, 4.8))
        zero_residual_projections(module)
        out = module(tensor)
        self.assertTrue(torch.equal(out.features, features))
        self.assertTrue(torch.equal(out.indices, original))
        self.assertTrue(torch.equal(tensor.indices, original))
        self.assertEqual(out.spatial_shape, tensor.spatial_shape)
        self.assertEqual(out.batch_size, tensor.batch_size)

    def test_full_block_uses_unscaled_attention_and_ffn_residuals(self):
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 5]], dtype=torch.int32)
        features = torch.randn(3, 8)
        block = StratifiedBlock(8, settings(), (3.2, 3.2, 4.8), False)
        neighbors = build_stratified_neighbors(coords, [4, 8, 8], voxel_size=block.voxel_size)
        self.assertTrue(((neighbors >= 0).sum(1) > 1).all())
        xyz = coords[:, [3, 2, 1]].long()
        qkv = block.qkv(block.norm1(features)).reshape(3, 3, block.num_heads, block.head_dim)
        query, key, value = qkv.unbind(1)
        attention_update = block.proj(block._attention_chunk(query, key, value, xyz, xyz, neighbors))
        after_attention = features + attention_update
        ffn_update = block.mlp(block.norm2(after_attention))
        expected = after_attention + ffn_update
        torch.testing.assert_close(block(features, coords, [4, 8, 8]), expected)
        self.assertGreater(attention_update.abs().sum().item(), 0.)
        self.assertGreater(ffn_update.abs().sum().item(), 0.)
        self.assertFalse(hasattr(block, 'scale1'))
        self.assertFalse(hasattr(block, 'scale2'))

    def test_empty_and_singleton_keep_features(self):
        module = SparseStratifiedInteraction(8, settings(), (3.2, 3.2, 4.8))
        for count in (0, 1):
            feat = torch.randn(count, 8)
            coords = torch.zeros(count, 4, dtype=torch.int32)
            result = module(spconv.SparseConvTensor(feat, coords, [3, 8, 8], 1))
            self.assertTrue(torch.equal(result.features, feat))

    def test_far_neighbor_has_gradient_path(self):
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 5]], dtype=torch.int32)
        features = torch.randn(2, 8, requires_grad=True)
        module = StratifiedBlock(8, settings(), (3.2, 3.2, 4.8), False)
        result = module(features, coords, [4, 8, 8])
        result[0].square().sum().backward()
        self.assertGreater(features.grad[1].abs().sum().item(), 0.)

    def test_batches_and_permutations_do_not_change_output(self):
        coords = points()[:180]
        features = torch.randn(len(coords), 8)
        module = StratifiedBlock(8, settings(), (3.2, 3.2, 4.8), True).eval()
        out = module(features, coords, [3, 7, 10])
        order = torch.randperm(len(coords))
        shuffled = module(features[order], coords[order], [3, 7, 10])
        torch.testing.assert_close(out[order], shuffled, rtol=1e-5, atol=1e-6)
        for batch in coords[:, 0].unique():
            mask = coords[:, 0] == batch
            single = coords[mask].clone()
            single[:, 0] = 0
            torch.testing.assert_close(out[mask], module(features[mask], single, [3, 7, 10]))

    def test_checkpoint_gradient_parity_and_coordinate_mutation(self):
        coords = points()[:95]
        plain = SparseStratifiedInteraction(8, settings(), (3.2, 3.2, 4.8)).train()
        checked = SparseStratifiedInteraction(8, settings(CHECKPOINT=True), (3.2, 3.2, 4.8)).train()
        checked.load_state_dict(plain.state_dict())
        a = torch.randn(len(coords), 8, requires_grad=True)
        b = a.detach().clone().requires_grad_()
        x = plain(spconv.SparseConvTensor(a, coords.clone(), [3, 7, 10], 3))
        changed = coords.clone()
        y = checked(spconv.SparseConvTensor(b, changed, [3, 7, 10], 3))
        changed[:, 1:] *= 2  # Match original backbone fusion after attention.
        torch.testing.assert_close(x.features, y.features)
        x.features.square().mean().backward()
        y.features.square().mean().backward()
        torch.testing.assert_close(a.grad, b.grad)
        for (name, p), (_, q) in zip(plain.named_parameters(), checked.named_parameters()):
            self.assertIsNotNone(p.grad, name)
            self.assertIsNotNone(q.grad, name)
            self.assertTrue(torch.isfinite(q.grad).all(), name)
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=1e-7, msg=name)

    def test_optimizer_contains_and_updates_every_parameter(self):
        module = SparseStratifiedInteraction(8, settings(CHECKPOINT=True), (3.2, 3.2, 4.8)).train()
        cfg = configuration().OPTIMIZATION
        optimizer = build_optimizer(module, cfg)
        scheduler, _ = build_scheduler(optimizer, 10, cfg.NUM_EPOCHS, -1, cfg)
        scheduler.step(0)
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertCountEqual(ids, [id(p) for p in module.parameters()])
        before = {k: p.detach().clone() for k, p in module.named_parameters()}
        coords = points()[:100]
        result = module(spconv.SparseConvTensor(torch.randn(len(coords), 8), coords, [3, 7, 10], 3))
        result.features.square().mean().backward()
        for name, p in module.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        optimizer.step()
        for name, p in module.named_parameters():
            self.assertFalse(torch.equal(p, before[name]), name)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware is unavailable')
    def test_cuda_fp32_and_amp(self):
        coords = points().cuda()
        for amp in (False, True):
            module = SparseStratifiedInteraction(128, settings(NUM_HEADS=4, CHECKPOINT=True), (3.2, 3.2, 4.8)).cuda().train()
            features = torch.randn(len(coords), 128, device='cuda', requires_grad=True)
            with torch.cuda.amp.autocast(enabled=amp):
                result = module(spconv.SparseConvTensor(features, coords, [3, 7, 10], 3))
                loss = result.features.float().square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(result.features).all())
            self.assertTrue(torch.isfinite(features.grad).all())
            for name, p in module.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)


class BackboneTests(unittest.TestCase):
    @staticmethod
    def build(enabled):
        cfg = EasyDict(CHANNELS=[4, 8, 8, 16, 16], OUT_CHANNEL=16,
                       STRATIFIED_ATTENTION=settings(ENABLED=enabled, CHECKPOINT=True))
        model = VoxelResBackBone8xVoxelNeXtStratified(cfg, 4, np.array([64, 64, 32]), voxel_size=[0.2, 0.2, 0.3])
        for module in model.modules():
            if isinstance(module, spconv.conv.SparseConvolution):
                module.algo = ConvAlgo.Native
        return model

    @staticmethod
    def sample():
        generator = torch.Generator().manual_seed(72)
        coords = torch.randint(0, 32, (256, 4), dtype=torch.int32, generator=generator)
        coords[:, 0] = torch.arange(len(coords)) % 2
        coords = torch.unique(coords, dim=0)
        return dict(voxel_features=torch.randn(len(coords), 4, generator=generator, requires_grad=True),
                    voxel_coords=coords, batch_size=2)

    def test_forward_is_inherited_and_disabled_parameters_are_identical(self):
        self.assertIs(VoxelResBackBone8xVoxelNeXtStratified.forward, VoxelResBackBone8xVoxelNeXt.forward)
        original = VoxelResBackBone8xVoxelNeXt(EasyDict(CHANNELS=[4, 8, 8, 16, 16], OUT_CHANNEL=16), 4, np.array([64, 64, 32]))
        disabled = self.build(False)
        self.assertEqual(list(original.state_dict()), list(disabled.state_dict()))

    def test_configuration_preserves_baseline_and_only_changes_backbone_and_schedule(self):
        baseline = cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_maxpool_classwise_x1536.yaml', EasyDict())
        cfg = configuration()
        for key in ('VFE', 'DENSE_HEAD', 'POST_PROCESSING'):
            self.assertEqual(cfg.MODEL[key], baseline.MODEL[key])
        self.assertEqual(cfg.DATA_CONFIG, baseline.DATA_CONFIG)
        self.assertEqual(cfg.CLASS_NAMES, baseline.CLASS_NAMES)
        self.assertEqual(cfg.OPTIMIZATION.NUM_EPOCHS, 160)
        self.assertEqual(cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU, 4)
        self.assertEqual(cfg.OPTIMIZATION.LR, 0.0006)
        self.assertNotIn('LAYER_SCALE_INIT', cfg.MODEL.BACKBONE_3D.STRATIFIED_ATTENTION)

    def test_cpu_backbone_identity_and_backward(self):
        base = self.build(False).train()
        model = self.build(True).train()
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(missing)
        self.assertTrue(all(k.startswith('conv5.stratified_attention.') for k in missing))
        attention = model.conv5.stratified_attention
        attention_state = copy.deepcopy(attention.state_dict())
        zero_residual_projections(attention)
        sample = self.sample()
        other = copy.deepcopy(sample)
        with torch.no_grad():
            expected = base(sample)['encoded_spconv_tensor']
            actual = model(other)['encoded_spconv_tensor']
        self.assertTrue(torch.equal(expected.indices, actual.indices))
        torch.testing.assert_close(expected.features, actual.features)
        attention.load_state_dict(attention_state)
        result = model(self.sample())
        self.assertEqual(result['encoded_spconv_tensor_stride'], 8)
        self.assertEqual(result['encoded_spconv_tensor'].features.shape[1], 16)
        result['encoded_spconv_tensor'].features.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)


class LauncherTests(unittest.TestCase):
    def test_defaults_forward_schedule_batch_size_and_retention(self):
        with mock.patch.object(launcher.sys, 'argv', ['train_voxelnext_stratified.py']), \
                mock.patch.object(launcher, 'validate_checkpoint'), \
                mock.patch.object(launcher.os, 'chdir'), \
                mock.patch.object(launcher.torch.cuda, 'is_available', return_value=True), \
                mock.patch.object(launcher.runpy, 'run_path') as run, \
                mock.patch('builtins.print'):
            launcher.main()
            args = launcher.sys.argv
            for flag, expected in (('--epochs', '160'), ('--batch_size', '4'),
                                   ('--ckpt_save_interval', '1'), ('--max_ckpt_save_num', '10'),
                                   ('--extra_tag', 'c5_stratified_finetune160_bs4')):
                self.assertEqual(args[args.index(flag) + 1], expected)
            run.assert_called_once_with(str(launcher.ROOT / 'tools/train.py'), run_name='__main__')

    def test_check_only_never_launches_training(self):
        with mock.patch.object(launcher.sys, 'argv', ['train_voxelnext_stratified.py', '--check-only']), \
                mock.patch.object(launcher, 'validate_checkpoint') as validate, \
                mock.patch.object(launcher.os, 'chdir'), \
                mock.patch.object(launcher.runpy, 'run_path') as run, \
                mock.patch('builtins.print'):
            launcher.main()
            validate.assert_called_once()
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
