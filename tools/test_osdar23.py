"""Focused regression checks; run with python -m unittest test_osdar23 -v in tools/."""
import _init_path
import json
import math
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from prepare_osdar23 import DEFAULT_CLASSES, prepare_dataset, quaternion_to_yaw, read_frame_annotations
from pcdet.datasets.kitti import kitti_utils
from pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou_torch import rotate_iou_gpu_eval
from pcdet.datasets.kitti.kitti_object_eval_python.numba_cuda_compat import (
    map_single_visible_context_to_logical_device,
)


class ConversionTests(unittest.TestCase):
    def test_quaternion_and_class_filter(self):
        yaw = math.pi / 3
        cuboid = dict(name='lidar__cuboid__person', coordinate_system='lidar',
                      val=[1, 2, 3, 0, 0, 2 * math.sin(yaw / 2), 2 * math.cos(yaw / 2), 4, 5, 6])
        frame = {'objects': {'a': {'object_data': {'cuboid': [
            cuboid, dict(cuboid, name='lidar__cuboid__signal'),
            dict(cuboid, coordinate_system='rgb_center'),
        ]}}}}
        names, boxes = read_frame_annotations(frame, DEFAULT_CLASSES)
        self.assertEqual(names.tolist(), ['person'])
        np.testing.assert_allclose(boxes, [[1, 2, 3, 4, 5, 6, yaw]], atol=1e-6)
        for quaternion in ((0, 0, 0, 0), (0, 0, float('nan'), 1)):
            with self.assertRaises(ValueError):
                quaternion_to_yaw(*quaternion)

    def test_pcd_uri_conversion_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence = root / 'raw' / 'sequence'
            (sequence / 'lidar').mkdir(parents=True)
            # Nonstandard field order ensures columns are selected by name.
            (sequence / 'lidar' / 'exact.pcd').write_text(
                'FIELDS intensity z x y timestamp sensor_index\n'
                'DATA ascii\n9 3 1 2 123 0\n')
            frame = {'frame_properties': {'streams': {'lidar': {'uri': 'lidar/exact.pcd'}}}}
            (sequence / 'sequence_labels.json').write_text(json.dumps(
                {'openlabel': {'frames': {'11': frame, '2': frame}}}))
            output = root / 'converted'
            prepare_dataset(root / 'raw', output, DEFAULT_CLASSES, 0.2)
            self.assertEqual((output / 'ImageSets/train.txt').read_text(), 'sequence__2\n')
            self.assertEqual((output / 'ImageSets/val.txt').read_text(), 'sequence__11\n')
            points = np.load(output / 'points/sequence__2.npy')
            self.assertEqual(points.dtype, np.float32)
            np.testing.assert_array_equal(points, [[1, 2, 3, 9]])
            infos = pickle.loads((output / 'custom_infos_train.pkl').read_bytes())
            self.assertEqual(infos[0]['annos']['gt_boxes_lidar'].shape, (0, 7))

    def test_longer_kitti_name_is_not_truncated(self):
        annotations = [dict(name=np.array(['person']), gt_boxes_lidar=np.zeros((1, 7)))]
        kitti_utils.transform_annotations_to_kitti_format(annotations, {'person': 'Pedestrian'})
        self.assertEqual(annotations[0]['name'].tolist(), ['Pedestrian'])

    def test_validation_gt_range_filter_keeps_aligned_arrays_and_empty_frames(self):
        from easydict import EasyDict
        from pcdet.datasets.custom.custom_dataset import CustomDataset

        dataset = CustomDataset.__new__(CustomDataset)
        dataset.dataset_cfg = EasyDict({
            'EVAL_FILTER_GT_BY_RANGE': True,
            'POINT_CLOUD_RANGE': [-10, -10, -2, 10, 10, 2],
        })
        dataset.class_names = ['buffer_stop']
        dataset.map_class_to_kitti = {'buffer_stop': 'Van'}
        dataset.logger = None
        dataset.custom_infos = [
            {'annos': {
                'name': np.asarray(['buffer_stop', 'buffer_stop']),
                'gt_boxes_lidar': np.asarray([
                    [0, 0, 0, 2, 2, 2, 0],
                    [20, 0, 0, 2, 2, 2, 0],
                ], dtype=np.float32),
            }},
            {'annos': {
                'name': np.asarray([], dtype='<U12'),
                'gt_boxes_lidar': np.zeros((0, 7), dtype=np.float32),
            }},
        ]
        captured = {}

        def fake_eval(gt_annos, dt_annos, current_classes):
            captured['gt_annos'] = gt_annos
            captured['dt_annos'] = dt_annos
            captured['classes'] = current_classes
            return 'ok', {}

        from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
        original_eval = kitti_eval.get_official_eval_result
        kitti_eval.get_official_eval_result = fake_eval
        try:
            result, _ = dataset.evaluation(
                [
                    {'name': np.asarray([], dtype='<U12'),
                     'boxes_lidar': np.zeros((0, 7), dtype=np.float32),
                     'score': np.zeros((0,), dtype=np.float32)},
                    {'name': np.asarray([], dtype='<U12'),
                     'boxes_lidar': np.zeros((0, 7), dtype=np.float32),
                     'score': np.zeros((0,), dtype=np.float32)},
                ], ['buffer_stop'], eval_metric='kitti'
            )
        finally:
            kitti_eval.get_official_eval_result = original_eval

        self.assertEqual(result, 'ok')
        self.assertEqual(captured['gt_annos'][0]['name'].tolist(), ['Van'])
        self.assertEqual(captured['gt_annos'][0]['gt_boxes_lidar'].shape, (1, 7))
        self.assertEqual(captured['gt_annos'][1]['name'].tolist(), [])
        self.assertEqual(captured['gt_annos'][1]['gt_boxes_lidar'].shape, (0, 7))
        self.assertEqual(captured['classes'], ['Van'])

    def test_validation_sample_filters_gt_before_recall_is_computed(self):
        from easydict import EasyDict
        from pcdet.datasets.custom.custom_dataset import CustomDataset

        dataset = CustomDataset.__new__(CustomDataset)
        dataset.training = False
        dataset.dataset_cfg = EasyDict({
            'EVAL_FILTER_GT_BY_RANGE': True,
            'POINT_CLOUD_RANGE': [-10, -10, -2, 10, 10, 2],
        })
        dataset._merge_all_iters_to_one_epoch = False
        dataset.custom_infos = [{
            'point_cloud': {'lidar_idx': 'sample'},
            'annos': {
                'name': np.asarray(['buffer_stop', 'buffer_stop']),
                'gt_boxes_lidar': np.asarray([
                    [0, 0, 0, 2, 2, 2, 0],
                    [20, 0, 0, 2, 2, 2, 0],
                ], dtype=np.float32),
            },
        }]
        dataset.sample_id_list = ['sample']
        dataset.get_lidar = lambda _: np.zeros((0, 4), dtype=np.float32)
        dataset.prepare_data = lambda data_dict: data_dict

        sample = dataset[0]
        self.assertEqual(sample['gt_names'].tolist(), ['buffer_stop'])
        self.assertEqual(sample['gt_boxes'].shape, (1, 7))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for the compiled overlap operator')
class RotatedOverlapTests(unittest.TestCase):
    def test_native_numba_backend_with_single_visible_gpu(self):
        from numba import cuda
        if len(cuda.gpus) != 1:
            self.skipTest('This workaround is specifically for a single visible GPU')

        map_single_visible_context_to_logical_device()
        from pcdet.datasets.kitti.kitti_object_eval_python import rotate_iou

        boxes = np.array([[0, 0, 4, 2, 0]], dtype=np.float32)
        np.testing.assert_allclose(rotate_iou.rotate_iou_gpu_eval(boxes, boxes), [[1]], atol=1e-6)

    def test_rotated_translated_rectangles(self):
        angle = math.pi / 6
        a = np.array([[0, 0, 4, 2, angle]], dtype=np.float32)
        b = np.array([[math.cos(angle), -math.sin(angle), 4, 2, angle]], dtype=np.float32)
        np.testing.assert_allclose(rotate_iou_gpu_eval(a, b), [[0.6]], atol=1e-5)
        np.testing.assert_allclose(rotate_iou_gpu_eval(a, b, 2), [[6]], atol=1e-5)

    def test_containment_and_criterion_conventions(self):
        a = np.array([[0, 0, 4, 4, 0]], dtype=np.float32)
        b = np.array([[0, 0, 2, 2, 0]], dtype=np.float32)
        for criterion, expected in ((-1, 0.25), (0, 1), (1, 0.25), (2, 4)):
            np.testing.assert_allclose(rotate_iou_gpu_eval(a, b, criterion), [[expected]], atol=1e-6)
        self.assertEqual(rotate_iou_gpu_eval(a[:0], b).shape, (0, 1))

    def test_rotated_square_and_disjoint(self):
        a = np.array([[0, 0, 2, 2, 0]], dtype=np.float32)
        b = np.array([[0, 0, 2, 2, math.pi / 4], [20, 20, 2, 2, 0]], dtype=np.float32)
        intersection = 8 * (math.sqrt(2) - 1)
        np.testing.assert_allclose(rotate_iou_gpu_eval(a, b),
                                   [[intersection / (8 - intersection), 0]], atol=1e-5)


if __name__ == '__main__':
    unittest.main()
