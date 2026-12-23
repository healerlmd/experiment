import argparse
import json
import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np


DEFAULT_CLASSES = ('road_vehicle', 'person', 'buffer_stop', 'train')


def read_pcd_xyz_intensity(pcd_path):
    fields = None
    data_line = None
    with pcd_path.open('r') as f:
        for line_number, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == 'FIELDS':
                fields = parts[1:]
            elif parts[0] == 'DATA':
                if len(parts) != 2 or parts[1].lower() != 'ascii':
                    raise ValueError(f'{pcd_path}: only ASCII PCD is supported, got {parts[1:]}')
                data_line = line_number
                break
    if fields is None or data_line is None:
        raise ValueError(f'{pcd_path}: missing FIELDS or DATA header')
    try:
        columns = [fields.index(name) for name in ('x', 'y', 'z', 'intensity')]
    except ValueError as exc:
        raise ValueError(f'{pcd_path}: expected x, y, z, intensity fields; got {fields}') from exc

    points = np.loadtxt(pcd_path, dtype=np.float32, skiprows=data_line + 1, usecols=columns)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError(f'{pcd_path}: point cloud contains non-finite values')
    return points


def quaternion_to_yaw(qx, qy, qz, qw):
    if not all(math.isfinite(value) for value in (qx, qy, qz, qw)):
        raise ValueError('cuboid has a non-finite quaternion')
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-8:
        raise ValueError('cuboid has a zero-length quaternion')
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def read_frame_annotations(frame, selected_classes):
    names = []
    boxes = []
    for obj in frame.get('objects', {}).values():
        for cuboid in obj.get('object_data', {}).get('cuboid', []):
            if cuboid.get('coordinate_system') != 'lidar':
                continue
            name = cuboid.get('name', '').replace('lidar__cuboid__', '', 1)
            if name not in selected_classes:
                continue
            values = cuboid.get('val', [])
            if len(values) != 10:
                raise ValueError(f'Expected 10 cuboid values for {name}, got {len(values)}')
            x, y, z, qx, qy, qz, qw, dx, dy, dz = map(float, values)
            dimensions = (dx, dy, dz)
            if not all(math.isfinite(value) for value in (x, y, z, *dimensions)) or min(dimensions) <= 0:
                raise ValueError(f'Invalid cuboid for {name}: {values}')
            yaw = quaternion_to_yaw(qx, qy, qz, qw)
            names.append(name)
            boxes.append((x, y, z, dx, dy, dz, yaw))
    return np.asarray(names, dtype=str), np.asarray(boxes, dtype=np.float32).reshape(-1, 7)


def get_lidar_path(sequence_dir, frame):
    uri = frame.get('frame_properties', {}).get('streams', {}).get('lidar', {}).get('uri')
    if not uri:
        raise ValueError(f'{sequence_dir}: frame has no lidar stream URI')
    pcd_path = sequence_dir / uri.lstrip('/')
    if not pcd_path.is_file():
        raise FileNotFoundError(f'LiDAR URI points to missing file: {pcd_path}')
    return pcd_path


def prepare_dataset(source_root, output_root, selected_classes, val_fraction):
    label_files = sorted(source_root.glob('*/*labels.json'))
    if not label_files:
        raise FileNotFoundError(f'No sequence label files found under {source_root}')

    (output_root / 'points').mkdir(parents=True, exist_ok=True)
    (output_root / 'ImageSets').mkdir(parents=True, exist_ok=True)
    split_ids = {'train': [], 'val': []}
    split_infos = {'train': [], 'val': []}
    class_counts = {'train': Counter(), 'val': Counter()}
    total_frames = 0

    for label_path in label_files:
        sequence_dir = label_path.parent
        with label_path.open() as f:
            openlabel = json.load(f).get('openlabel', {})
        frames = openlabel.get('frames', {})
        ordered_frames = sorted(frames.items(), key=lambda item: int(item[0]))
        if not ordered_frames:
            raise ValueError(f'{label_path}: no labeled frames found')
        val_count = max(1, int(math.ceil(len(ordered_frames) * val_fraction))) if len(ordered_frames) > 1 else 0
        val_start = len(ordered_frames) - val_count

        for frame_index, (frame_id, frame) in enumerate(ordered_frames):
            split = 'val' if frame_index >= val_start else 'train'
            pcd_path = get_lidar_path(sequence_dir, frame)
            sample_id = f'{sequence_dir.name}__{frame_id}'
            points = read_pcd_xyz_intensity(pcd_path)
            names, boxes = read_frame_annotations(frame, selected_classes)
            np.save(output_root / 'points' / f'{sample_id}.npy', points)

            for name in names:
                class_counts[split][str(name)] += 1
            split_ids[split].append(sample_id)
            split_infos[split].append({
                'point_cloud': {'num_features': 4, 'lidar_idx': sample_id},
                'annos': {
                    'name': names,
                    'gt_boxes_lidar': boxes,
                },
            })
            total_frames += 1

        print(f'{sequence_dir.name}: {len(ordered_frames)} frames, validation={val_count}')

    for split in ('train', 'val'):
        if not split_ids[split]:
            raise ValueError(f'{split} split is empty')
        (output_root / 'ImageSets' / f'{split}.txt').write_text(''.join(f'{sample_id}\n' for sample_id in split_ids[split]))
        with (output_root / f'custom_infos_{split}.pkl').open('wb') as f:
            pickle.dump(split_infos[split], f, protocol=pickle.HIGHEST_PROTOCOL)

    summary = {
        'source_root': str(source_root.resolve()),
        'output_root': str(output_root.resolve()),
        'classes': list(selected_classes),
        'total_frames': total_frames,
        'splits': {
            split: {
                'frames': len(split_ids[split]),
                'cuboids': dict(class_counts[split]),
            }
            for split in ('train', 'val')
        },
        'split_method': f'last {val_fraction:.0%} of each sequence by frame order goes to validation',
    }
    (output_root / 'conversion_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description='Convert OSDaR23 PCD/OpenLABEL data for OpenPCDet CustomDataset.')
    default_source = Path(__file__).resolve().parents[3] / 'datasets' / 'osdar23'
    parser.add_argument('--source', type=Path, default=default_source)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--classes', nargs='+', default=DEFAULT_CLASSES)
    parser.add_argument('--val-fraction', type=float, default=0.2)
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output = (args.output or args.source / 'voxelnext_format').resolve()
    if not 0.0 < args.val_fraction < 1.0:
        parser.error('--val-fraction must be between 0 and 1')
    if set(args.classes) != set(DEFAULT_CLASSES):
        parser.error(f'This experiment expects exactly these classes: {DEFAULT_CLASSES}')
    if args.output == args.source:
        parser.error('output must be a separate directory from the raw source')
    return args


if __name__ == '__main__':
    args = parse_args()
    prepare_dataset(args.source, args.output, args.classes, args.val_fraction)
