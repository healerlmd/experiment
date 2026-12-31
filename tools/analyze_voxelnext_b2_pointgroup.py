"""Compare person recall by nearest-neighbour distance on trusted local OSDaR23 results."""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment


TOOLS = Path(__file__).resolve().parent


def read(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def corners(box):
    return cv2.boxPoints(((float(box[0]), float(box[1])), (float(box[3]), float(box[4])),
                          float(np.degrees(box[6]))))


def match(gt, pred):
    """Maximize the number of one-to-one matches above 0.5 3D IoU, then total IoU."""
    iou = np.zeros((len(gt), len(pred)))
    radii = (np.linalg.norm(gt[:, None, 3:5], axis=-1) + np.linalg.norm(pred[None, :, 3:5], axis=-1)) / 2
    for i, j in zip(*np.where(np.linalg.norm(gt[:, None, :2] - pred[None, :, :2], axis=-1) < radii)):
        a, b = gt[i], pred[j]
        height = min(a[2]+a[5]/2, b[2]+b[5]/2) - max(a[2]-a[5]/2, b[2]-b[5]/2)
        if height <= 0:
            continue
        inter = cv2.intersectConvexConvex(corners(a), corners(b))[0] * height
        iou[i, j] = inter / (np.prod(a[3:6]) + np.prod(b[3:6]) - inter)
    rows, cols = linear_sum_assignment(-((iou > .5) * (min(iou.shape) + 1) + iou))
    hits = np.zeros(len(gt), dtype=bool)
    hits[rows] = iou[rows, cols] > .5
    return hits


def summarize(frames, predictions, limits):
    index = {p['frame_id']: p for p in predictions}
    if len(index) != len(predictions) or len(index) != len(frames) or set(index) != {
            frame['point_cloud']['lidar_idx'] for frame in frames}:
        raise ValueError('Validation and prediction frame IDs must match one-to-one')
    neighbors, hits = [], []
    for frame in frames:
        ann = frame['annos']
        gt = ann['gt_boxes_lidar']
        in_range = ((gt[:, :3] >= limits[:3]) & (gt[:, :3] <= limits[3:])).all(1)
        gt = gt[(ann['name'] == 'person') & in_range]
        if not len(gt):
            continue
        dist = np.linalg.norm(gt[:, None, :2] - gt[None, :, :2], axis=-1)
        np.fill_diagonal(dist, np.inf)
        neighbors.extend(dist.min(1))
        pred = index[frame['point_cloud']['lidar_idx']]
        hits.extend(match(gt, pred['boxes_lidar'][pred['name'] == 'person']))
    dist, hits = np.asarray(neighbors), np.asarray(hits, dtype=bool)
    for name, mask in [('dense', dist <= 1.6), ('middle', (dist > 1.6) & (dist <= 3.2)),
                       ('isolated', dist > 3.2), ('all', dist >= 0)]:
        count = mask.sum()
        recall = hits[mask].mean() if count else float('nan')
        print(f'  {name:10} {hits[mask].sum():4}/{count:<4} {recall:7.2%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='+', help='One or more result.pkl files')
    args = parser.parse_args()
    with (TOOLS / 'cfgs/osdar23_models/voxelnext_maxpool_classwise_x1536.yaml').open() as stream:
        cfg = yaml.safe_load(stream)['DATA_CONFIG']
    frames = read(TOOLS / cfg['DATA_PATH'] / cfg['INFO_PATH']['test'][0])
    for path in args.results:
        print(path)
        summarize(frames, read(path), np.array(cfg['POINT_CLOUD_RANGE'], dtype=np.float32))


if __name__ == '__main__':
    main()
