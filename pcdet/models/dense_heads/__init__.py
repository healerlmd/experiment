from .anchor_head_multi import AnchorHeadMulti
from .anchor_head_single import AnchorHeadSingle
from .anchor_head_template import AnchorHeadTemplate
from .point_head_box import PointHeadBox
from .point_head_simple import PointHeadSimple
from .point_intra_part_head import PointIntraPartOffsetHead
from .center_head import CenterHead
from .voxelnext_head import VoxelNeXtHead
from .voxelnext_head_onnx import VoxelNeXtHeadONNX
from .voxelnext_head_maxpool import VoxelNeXtHeadMaxPool
from .voxelnext_head_b1_softsplat import VoxelNeXtHeadB1SoftSplat
from .voxelnext_head_c1_pointrend import VoxelNeXtHeadC1PointRend
from .voxelnext_head_c2_higherhrnet import VoxelNeXtHeadC2HigherHRNet
from .voxelnext_head_iou import VoxelNeXtHeadIoU



__all__ = {
    'AnchorHeadTemplate': AnchorHeadTemplate,
    'AnchorHeadSingle': AnchorHeadSingle,
    'PointIntraPartOffsetHead': PointIntraPartOffsetHead,
    'PointHeadSimple': PointHeadSimple,
    'PointHeadBox': PointHeadBox,
    'AnchorHeadMulti': AnchorHeadMulti,
    'CenterHead': CenterHead,
    'VoxelNeXtHead': VoxelNeXtHead,
    'VoxelNeXtHeadONNX': VoxelNeXtHeadONNX,
    'VoxelNeXtHeadMaxPool': VoxelNeXtHeadMaxPool,
    'VoxelNeXtHeadB1SoftSplat': VoxelNeXtHeadB1SoftSplat,
    'VoxelNeXtHeadC1PointRend': VoxelNeXtHeadC1PointRend,
    'VoxelNeXtHeadC2HigherHRNet': VoxelNeXtHeadC2HigherHRNet,
    'VoxelNeXtHeadIoU': VoxelNeXtHeadIoU
}
