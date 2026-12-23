"""KITTI rotated overlap using OpenPCDet's existing CUDA extension."""
import numpy as np
import torch

from ....ops.iou3d_nms import iou3d_nms_cuda


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """Match the Numba backend's [x, y, dx, dy, clockwise_angle] API.

    KITTI uses criterion=-1 for BEV IoU and criterion=2 for intersection area.
    The legacy backend divides by query area for 0 and box area for 1.
    """
    output_dtype = boxes.dtype
    if len(boxes) == 0 or len(query_boxes) == 0:
        return np.zeros((len(boxes), len(query_boxes)), dtype=output_dtype)

    with torch.cuda.device(device_id), torch.no_grad():
        def to_lidar(rectangles):
            rectangles = torch.as_tensor(rectangles, dtype=torch.float32, device='cuda')
            result = rectangles.new_zeros((len(rectangles), 7))
            result[:, :2] = rectangles[:, :2]
            result[:, 3:5] = rectangles[:, 2:4]
            result[:, 5] = 1.0
            result[:, 6] = -rectangles[:, 4]
            return result

        boxes_a, boxes_b = to_lidar(boxes), to_lidar(query_boxes)
        overlap = boxes_a.new_zeros((len(boxes_a), len(boxes_b)))
        iou3d_nms_cuda.boxes_overlap_bev_gpu(boxes_a, boxes_b, overlap)
        area_a = (boxes_a[:, 3] * boxes_a[:, 4])[:, None]
        area_b = (boxes_b[:, 3] * boxes_b[:, 4])[None, :]
        if criterion == -1:
            overlap = overlap / (area_a + area_b - overlap).clamp_min(1e-8)
        elif criterion == 0:
            overlap = overlap / area_b.clamp_min(1e-8)
        elif criterion == 1:
            overlap = overlap / area_a.clamp_min(1e-8)
        return overlap.cpu().numpy().astype(output_dtype, copy=False)
