# 关闭 IoU 分支重新训练

本文单独记录无 IoU 分支的 OSDaR23 VoxelNeXt 对照实验。训练启动由用户手动执行；本文记录当前配置准备情况，并在后续补充真实训练和评估结果。

## 实验目的

与启用 IoU 分支的 `rail_db_iou` 实验比较，观察关闭 IoU 分支并将框回归损失权重从 2 调回 1 后的检测性能。

这次比较同时改变两项设置：关闭 IoU 分支、框回归权重从 2 改为 1。因此结果表示这套无 IoU 基线配置的整体表现，不能把性能差异单独归因于 IoU 分支。

## 本次新增文件

### `tools/cfgs/osdar23_models/voxelnext_no_iou.yaml`

新建独立模型配置，避免覆盖已有的 IoU 配置。主要设置如下：

- `IOU_BRANCH: False`，关闭 IoU 质量预测分支及对应的 IoU loss。
- 从 `SEPARATE_HEAD_CFG.HEAD_DICT` 移除 `iou` 输出头。
- 移除 `RECTIFIER` 分数校准参数；推理使用类别分数和常规 NMS。
- 恢复常规 NMS 参数：阈值 `0.1`、预筛选上限 `4096`、最终上限 `500`。
- 分类损失权重为 `1.0`，框回归损失权重为 `1.0`，八个框编码项权重均为 `1.0`。
- 保持原生 `VoxelNeXt`、类别、GT database 采样、点云范围、数据增强、体素大小、优化器和训练轮数设置。
- 保留 `EVAL_FILTER_GT_BY_RANGE: True`，使验证 Recall 和 AP 都只统计点云范围内的 GT。

### `关闭IoU分支重新训练.md`

新建本文档，独立记录配置、训练日志、checkpoint、评估结果和问题。不修改 `OSDAR23_ADAPTATION.md` 或 `修复范围外目标漏检.md`。

## 数据和输出目录

继续使用现有转换数据和 GT database，不重新转换：

```text
/root/autodl-tmp/datasets/osdar23/voxelnext_format/
```

由于新配置文件 stem 为 `voxelnext_no_iou`，训练输出会写入新的独立目录：

```text
/root/autodl-tmp/voxelnext/VoxelNeXt/output/osdar23_models/voxelnext_no_iou/no_iou_loc1/
```

该目录包含配置副本、训练日志、TensorBoard、checkpoint 和训练结束时的评估结果。旧的 `rail_db_iou` 实验和范围修复后的旧 checkpoint 重评结果都保留。

## 手动训练命令

训练尚未启动；按此前约定由你在 AutoDL shell 手动执行以下命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate voxelnext
cd /root/autodl-tmp/voxelnext/VoxelNeXt/tools
OMP_NUM_THREADS=1 python train.py \
  --cfg_file cfgs/osdar23_models/voxelnext_no_iou.yaml \
  --workers 4 --batch_size 2 --epochs 80 \
  --fix_random_seed --extra_tag no_iou_loc1 \
  --max_ckpt_save_num 30
```

`--max_ckpt_save_num 30` 让训练程序只保留最近 30 个 epoch checkpoint。按现有 checkpoint 每个约 85.62 MiB 估算，30 个约占 2.51 GiB。

检查时数据盘总容量为 150 GiB，已用约 144 GiB，可用约 7.0 GiB。按 30 个 checkpoint 约 2.51 GiB 估算，空间可容纳本次 checkpoint，预计还剩约 4.5 GiB 给日志、评估文件和其他训练输出。checkpoint 大小会随训练状态略有变化，启动前可用 `df -h /root/autodl-tmp` 再确认可用空间。

## 对照评估

启用 IoU 旧实验的范围修复后第 80 轮结果位于：

```text
output/osdar23_models/voxelnext/rail_db_iou_evalrange_old80_final/eval/epoch_80/val/default/
```

无 IoU 新实验应使用相同验证数据、相同范围过滤和相同类别映射进行比较。类别映射为 `road_vehicle -> Car`、`person -> Pedestrian`、`buffer_stop -> Van`、`train -> Truck`。

## 验证记录

- 配置解析和参数核对：[待填写]
- 磁盘空间检查：可用约 7.0 GiB；30 个 checkpoint 估算约 2.51 GiB
- 训练是否完成及总 epoch 数：[待填写]
- 保留的 checkpoint 范围：[待填写]
- 每类 AP/AP_R40 和曲线：[待填写]
- 与启用 IoU 的第 80 轮对比：[待填写]
- 训练或评估遇到的问题：[待填写]
