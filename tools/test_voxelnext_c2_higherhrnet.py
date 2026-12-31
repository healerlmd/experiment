"""From tools run python -m unittest -v test_voxelnext_c2_higherhrnet.
Set C2_REAL_BATCH=1 to include a disposable full-network CUDA smoke test.
"""
import io
import logging
import os
import unittest
from unittest.mock import patch

import _init_path
import torch
from torch import nn
from torch.nn import functional as F
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu, dense_heads
from pcdet.models.dense_heads.voxelnext_head_c2_higherhrnet import (
    HigherResolution, fuse_heatmaps, joint_maxpool, merge_c3,
)
from pcdet.utils import common_utils
from pcdet.utils.spconv_utils import spconv
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_utils import checkpoint_state


def config(name='c2_higherhrnet'):
    return cfg_from_yaml_file('cfgs/osdar23_models/voxelnext_' + name + '.yaml', EasyDict())


@unittest.skipUnless(os.getenv('C2_REAL_BATCH') == '1' and torch.cuda.is_available(), 'optional real CUDA batch')
class RealBatch(unittest.TestCase):
    def test_train_and_eval(self):
        common_utils.set_random_seed(666)
        cfg = config()
        dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 4, False,
                                               workers=0, logger=logging.getLogger('c2'), seed=666)
        model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset).cuda().train()
        opt = build_optimizer(model, cfg.OPTIMIZATION)
        scheduler, _ = build_scheduler(opt, len(loader), 160, -1, cfg.OPTIMIZATION)
        new = {k: v for k, v in model.named_parameters() if k.startswith(('dense_head.higher.', 'dense_head.fine.'))}
        self.assertEqual(sum(p.numel() for p in new.values()), 2349453)
        self.assertTrue(set(new.values()) <= {p for g in opt.param_groups for p in g['params']})
        print('model parameters', sum(p.numel() for p in model.parameters()), 'new tensors', len(new))
        iterator = iter(loader)
        torch.cuda.reset_peak_memory_stats()
        for step in range(2):
            batch = next(iterator)
            load_data_to_gpu(batch)
            print('real batch', batch['frame_id'], 'voxels', len(batch['voxels']))
            opt.zero_grad()
            scheduler.step(step)
            result, metrics, _ = model(batch)
            loss = result['loss'].mean()
            print('loss', metrics, 'active', [len(h.forward_ret_dict['voxel_indices'])
                  for h in (model.dense_head, model.dense_head.fine)])
            self.assertTrue(torch.isfinite(loss))
            self.assertAlmostEqual(loss.item(), metrics['c2_coarse_loss'].item() + metrics['c2_fine_rpn_loss'], delta=1e-3)
            loss.backward()
            bad = [k for k, v in model.named_parameters() if v.grad is None or not torch.isfinite(v.grad).all()]
            self.assertEqual(bad, [])
            before = {k: p.detach().clone() for k, p in new.items()}
            nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
            opt.step()
            self.assertEqual([k for k, p in new.items() if torch.equal(p, before[k])], [])
            del batch, result, loss, before
        print('peak MiB allocated/reserved', torch.cuda.max_memory_allocated()/2**20,
              torch.cuda.max_memory_reserved()/2**20)
        buffer = io.BytesIO()
        torch.save(checkpoint_state(model, opt, 1, 2), buffer, _use_new_zipfile_serialization=False)
        print('complete checkpoint MiB', buffer.tell()/2**20)
        opt.zero_grad()
        model.eval()
        val, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 4, False, workers=0,
                                      logger=logging.getLogger('c2'), training=False)
        batch = val.collate_batch([val[i] for i in (0, 100, 200, 300)])
        batch.pop('gt_boxes')
        load_data_to_gpu(batch)
        with torch.no_grad():
            preds, _ = model(batch)
        self.assertEqual(len(preds), 4)
        print('eval without GT', [len(p['pred_scores']) for p in preds])
        for p in preds:
            self.assertTrue(torch.isfinite(p['pred_boxes']).all())
            self.assertTrue(torch.isfinite(p['pred_scores']).all())
            self.assertTrue(((p['pred_labels'] >= 1) & (p['pred_labels'] <= 4)).all())
            self.assertEqual(p['pred_boxes'].shape, (len(p['pred_scores']), 7))


def sparse(coords, values, shape=(4, 4), batch_size=2):
    indices = torch.tensor(coords, device=values.device, dtype=torch.int32).reshape(-1, len(shape)+1)
    return spconv.SparseConvTensor(values, indices, list(shape), batch_size)


def make_head(cfg):
    head = cfg.MODEL.DENSE_HEAD
    with patch.object(torch.Tensor, 'cuda', lambda x: x):
        return dense_heads.__all__[head.NAME](model_cfg=head, input_channels=128,
            num_class=4, class_names=cfg.CLASS_NAMES, grid_size=[1152, 768, 32],
            point_cloud_range=cfg.DATA_CONFIG.POINT_CLOUD_RANGE, voxel_size=[.2, .2, .3])


class Geometry(unittest.TestCase):
    def test_height_sum_union_gradient_and_order(self):
        coords = [[1, 1, 2, 1], [0, 0, 2, 1], [0, 2, 2, 1], [0, 1, 3, 3]]
        a = torch.tensor([[2.], [5.]], requires_grad=True)
        b = torch.tensor([[4.], [1.], [2.], [3.]], requires_grad=True)
        up = sparse([[1, 0, 0], [0, 2, 1]], a)
        out = merge_c3(up, sparse(coords, b, (3, 4, 4)), nn.Identity())
        self.assertEqual(out.indices.tolist(), [[0, 2, 1], [0, 3, 3], [1, 0, 0], [1, 2, 1]])
        self.assertEqual(out.features.flatten().tolist(), [8., 3., 2., 4.])
        other = merge_c3(up, sparse(coords[::-1], b.flip(0), (3, 4, 4)), nn.Identity())
        torch.testing.assert_close(other.features, out.features)
        out.features[0].sum().backward()
        self.assertEqual(b.grad.flatten().tolist(), [0., 1., 1., 0.])
        self.assertEqual(a.grad.flatten().tolist(), [0., 1.])

    def test_fusion_support_boundary_and_empty_scene(self):
        low = sparse([[0, 0, 0], [0, 0, 1]], torch.tensor([[.2], [.6]]), (2, 2))
        high = sparse([[1, 0, 0], [0, 3, 3], [0, 0, 0], [0, 1, 1], [0, 2, 2]], torch.full((5, 1), .8))
        out = fuse_heatmaps(low, low.features, high, high.features)
        # At (1,1) the missing bottom neighbors leave x weights .75 and .25.
        torch.testing.assert_close(out[:, 0], torch.tensor([.8, .8, .5, .55, .65]))
        empty = sparse([], torch.zeros(0, 1))
        self.assertEqual(fuse_heatmaps(low, low.features, empty, empty.features).shape, (0, 1))

    def test_joint_maxima_and_ties(self):
        boxes = torch.tensor([[0., 0.], [.1, 0.], [0., 0.], [2., 0.], [2., 0.]])
        scores = torch.tensor([.6, .7, .9, .8, .8])
        labels = torch.tensor([0, 0, 1, 0, 0])
        keep = joint_maxpool(boxes, scores, labels, [.1, .1], [3, 3], 500)
        self.assertEqual(keep.tolist(), [2, 3, 1])

    def test_config_and_baseline_state(self):
        cfg = config()
        base = config('maxpool_classwise_x1536')
        original = make_head(base)
        head = make_head(cfg)
        missing, extra = head.load_state_dict(original.state_dict(), strict=False)
        self.assertFalse(extra)
        # PyTorch supplies missing BatchNorm counters when loading old state dictionaries.
        expected = {k for k in head.state_dict() if k.startswith(('higher.', 'fine.'))}
        self.assertEqual(set(head.state_dict()) - set(original.state_dict()), expected)
        self.assertTrue(set(missing) <= expected)
        self.assertTrue(all(k.endswith('num_batches_tracked') for k in expected - set(missing)))
        empty = dict(encoded_spconv_tensor=sparse([], torch.empty(0, 128)),
                     encoded_spconv_tensor_stride=8, multi_scale_3d_strides={'x_conv3': 4},
                     multi_scale_3d_features={'x_conv3': sparse([], torch.empty(0, 64), (2, 8, 8))})
        self.assertEqual([len(p['pred_scores']) for p in head.eval()(empty)['final_box_dicts']], [0, 0])
        base.OPTIMIZATION.NUM_EPOCHS = 160
        base.MODEL.DENSE_HEAD.NAME = cfg.MODEL.DENSE_HEAD.NAME
        base.MODEL.DENSE_HEAD.C2 = cfg.MODEL.DENSE_HEAD.C2
        del cfg['_BASE_CONFIG_']
        self.assertEqual(cfg, base)
        cfg.MODEL.DENSE_HEAD.C2.ENABLED = False
        disabled = make_head(cfg)
        disabled.load_state_dict(original.state_dict(), strict=True)
        self.assertIsNone(disabled.higher)

    def test_targets_same_grid_sigma_and_metric_decode(self):
        head = make_head(config())
        gt = torch.tensor([[0., 0., 0., 32., 20., 3., 0., 1.]])
        outputs = []
        for level in (head, head.fine):
            stride = level.feature_map_stride
            center = torch.tensor([576 // stride, 384 // stride])
            xy = center + torch.tensor([[0, 0], [1, 0], [0, 3], [-1, -1]])
            target, reg, _, _ = level.assign_target_of_single_head(4, gt, 4, xy,
                                          [768//stride, 1152//stride], stride)
            outputs.append(target)
            torch.testing.assert_close(reg[0, 3:6].exp(), gt[0, 3:6])
        torch.testing.assert_close(*outputs)
        low = sparse([[0, 48, 72]], torch.ones(1, 1), (96, 144))
        high = sparse([[0, 96, 144], [0, 96, 150]], torch.ones(2, 1), (192, 288))

        def pred(n, offset):
            heat = torch.full((n, 4), -30.)
            heat[:, 1] = 3.
            return dict(hm=heat, iou=torch.ones(n, 1), center=torch.full((n, 2), offset),
                        center_z=torch.zeros(n, 1), dim=torch.zeros(n, 3), rot=torch.ones(n, 2))
        out, empty = head.decode(low, pred(1, .25), high, pred(2, .5))
        self.assertEqual(out['pred_labels'].tolist(), [2, 2])
        torch.testing.assert_close(out['pred_boxes'][:, 0].sort().values, torch.tensor([.4, 5.2]), atol=1e-5, rtol=1e-5)
        self.assertEqual(empty['pred_boxes'].shape, (0, 7))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class CudaTests(unittest.TestCase):
    def test_isolated_corner_and_missing_c3(self):
        branch = HigherResolution(128, 4, config().MODEL.DENSE_HEAD.C2).cuda().eval()
        coarse = sparse([[1, 0, 0]], torch.randn(1, 128, device='cuda'))
        c3 = sparse([], torch.empty(0, 64, device='cuda'), (2, 8, 8))
        out = branch(coarse, torch.randn(1, 4, device='cuda'), c3)
        self.assertEqual(out.indices.tolist(), [[1, y, x] for y in range(3) for x in range(3)])
        self.assertTrue(torch.isfinite(out.features).all())

    def test_transpose_reference_and_gradient(self):
        torch.manual_seed(666)
        resolution = HigherResolution(128, 4, config().MODEL.DENSE_HEAD.C2).cuda()
        conv = resolution.upsample[0]
        values = torch.randn(4, 132, device='cuda', requires_grad=True)
        x = sparse([[0, 0, 0], [1, 2, 2], [1, 2, 1], [0, 3, 3]], values)
        out = conv(x)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            ref = F.conv_transpose2d(x.dense(), conv.weight.permute(3, 0, 1, 2), stride=2, padding=1)
            actual = out.dense()
            torch.testing.assert_close(actual, ref, atol=3e-5, rtol=1e-3)
            weight = torch.randn_like(ref)
            dx = torch.autograd.grad((actual * weight).sum(), (values, conv.weight))
            dr = torch.autograd.grad((ref * weight).sum(), (values, conv.weight))
            for a, b in zip(dx, dr):
                torch.testing.assert_close(a, b, atol=3e-3, rtol=2e-3)

    def test_fine_gradient_into_logits_and_c3(self):
        coords = [[0, 0, 0], [1, 2, 2], [0, 1, 1], [1, 3, 3]]
        branch = HigherResolution(128, 4, config().MODEL.DENSE_HEAD.C2).cuda()
        for amp in (False, True):
            branch.zero_grad()
            dtype = torch.float16 if amp else torch.float32
            def values(n):
                return torch.randn(4, n, device='cuda', dtype=dtype, requires_grad=True)
            x = sparse(coords, values(128))
            c3 = sparse([[b, 0, 2*y, 2*u] for b, y, u in coords], values(64), (2, 8, 8))
            logits = values(4)
            with torch.cuda.amp.autocast(enabled=amp):
                out = branch(x, logits, c3)
                loss = out.features.float().square().mean()
            loss.backward()
            self.assertEqual(list(out.spatial_shape), [8, 8])
            for p in (x.features, logits, c3.features, *branch.parameters()):
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)


if __name__ == '__main__':
    unittest.main()
