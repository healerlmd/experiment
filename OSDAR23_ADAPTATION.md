# OSDaR23 适配原生 VoxelNeXt 记录

本文详细记录本仓库适配 OSDaR23 数据集时的代码改动、生成的数据目录、验证结果和遇到的问题。后续每次改动都应继续更新本文。

## 目标与范围

- 使用本仓库原生 VoxelNeXt 在已解压的 OSDaR23 LiDAR 序列上训练。
- 只检测 `road_vehicle`、`person`、`buffer_stop`、`train` 四类，与选定的 RailVoxelDet 类别一致。
- 只借鉴 RailVoxelDet 对数据集和类别的处理经验，不迁移其模型代码或模型权重。
- OSDaR23 原始文件保留在 `/root/autodl-tmp/datasets/osdar23`。转换后的数据写到原始序列旁边的 `voxelnext_format/`，不放进本 Git 仓库。

## 仓库改动记录

### 2026-11-21：新增数据转换流程和原生模型配置

1. 新增 `tools/prepare_osdar23.py`。
   - 搜索已解压序列中的 `*_labels.json`，读取 OpenLABEL 帧信息，并根据每帧的 `frame_properties.streams.lidar.uri` 找到对应 PCD 文件。脚本不会根据帧号猜测 PCD 文件名。
   - 读取 ASCII 格式 PCD，按字段名提取 `x`、`y`、`z`、`intensity`，不依赖这些字段在文件中的列顺序。导出的点云为四列 float32 NPY；不保留 `timestamp` 和 `sensor_index`。
   - 仅保留类别属于配置中四类且坐标系为 LiDAR 的 cuboid。图像、相机坐标系标注及其他 OSDaR 类别不会成为训练目标。
   - 对 cuboid 四元数归一化并提取 yaw，转换为 OpenPCDet 使用的 `[x, y, z, dx, dy, dz, heading]` 格式。对于零长度或非有限四元数、非有限数值及非正尺寸，脚本会报错。
   - 保留没有目标类别的帧，作为负样本。
   - 在仓库外创建以下数据结构：`points/*.npy`、`ImageSets/train.txt`、`ImageSets/val.txt`、`custom_infos_train.pkl`、`custom_infos_val.pkl` 和 `conversion_summary.json`。
   - 每个序列最后 20% 的帧用于验证，以便两个划分中都保留少量 `train` 样本。帧号按数值排序。脚本默认路径根据脚本位置计算，因此可从任意工作目录运行；也可以通过 `--source` 和 `--output` 指定其他路径。

2. 新增 `tools/cfgs/osdar23_models/voxelnext.yaml`。
   - 使用现有 `CustomDataset`，以及原生的 `VoxelNeXt`、`MeanVFE`、`VoxelResBackBone8xVoxelNeXt` 和 `VoxelNeXtHead`，不替换检测网络结构。
   - 初始配置使用点云范围 `[-8, -40, -4.8, 280, 40, 7.2]`，以覆盖当前数据中距离超过 200 米的标注目标；2026-12-04 按用户要求改为与 RailVoxelDet 相同的 `[-76.8, -76.8, -4.8, 76.8, 76.8, 4.8]`，并同步修改模型后处理的 `POST_CENTER_LIMIT_RANGE`。
   - 数据增强现与 RailVoxelDet 一致：`random_world_flip` 使用 `['x', 'y']`，随机旋转范围为 `[-0.78539816, 0.78539816]`（约 ±45°），随机缩放为 `[0.95, 1.05]`。OpenPCDet 对 x/y 分别执行对应坐标轴的镜像；由于点云范围关于 x、y 对称，两种翻转都不会因非对称范围而把前向目标整体映射到范围外。
   - 体素大小仍保留 VoxelNeXt 当前的 `[0.2, 0.2, 0.3]` 米，没有照搬 RailVoxelDet 的 `[0.15, 0.15, 0.3]` 米。由此点云网格尺寸为 `[768, 768, 32]`；更细的 x/y 体素会显著增加网格规模，因此本次只对齐用户指定的点云范围和数据增强。
   - 2026-12-04 按用户要求启用与 RailVoxelDet 相同的 GT database 采样设置。数据库从训练集标注生成，按每类至少 5 个点过滤，采样组为 `road_vehicle:10`、`person:1`、`buffer_stop:15`、`train:10`。由于启用了 `LIMIT_WHOLE_SCENE: True`，这些数字是每帧每类的目标总数上限，已有目标会占用额度；不足额度时再从数据库采样，实际数量还会受碰撞过滤影响。全量转换后 `train` 类训练框为 880 个，但这不代表采样后一定改善效果，需通过训练对照实验验证。
   - 按 RailVoxelDet 的 OSDaR 配置将分类/框回归损失权重设为 `1.0/2.0`，并启用原生 VoxelNeXtHead 已有的 IoU 分支、类别分数校准和逐类 NMS 设置。该改动只使用 VoxelNeXt 仓库现有检测头实现，不替换成 RailVoxelDet 的 `RailFastVoxelNet` 或其 backbone。
   - 为调用仓库已有评估器，将类别映射为 KITTI 名称：`road_vehicle -> Car`、`person -> Pedestrian`、`buffer_stop -> Van`、`train -> Truck`。这只是兼容映射，不代表类别语义相同，也不会生成 OSDaR 官方指标。

3. 修改 `pcdet/datasets/__init__.py`。
   - 当 Python 环境中没有 `av2` 包时，将 `Argo2Dataset` 作为可选注册项。原先无条件导入 Argo2，导致当前环境即使选择 `CustomDataset` 也无法构建数据集。若缺失的是 `av2` 以外的模块，仍会抛出异常。

4. 修改 `pcdet/datasets/kitti/kitti_utils.py`。
   - 类别映射后重新创建标注名称数组，不再把较长的字符串写入固定宽度的 NumPy 字符串数组。旧逻辑会把 `Pedestrian` 截断成 `Pedest`，导致映射后的行人检测无法正常参与评估。

5. 修改 `pcdet/datasets/kitti/kitti_object_eval_python/eval.py`。
   - 先启用下述单卡上下文编号兼容处理，再导入仓库原有的 Numba CUDA 旋转框 IoU 评估器。若上下文无法安全映射且导入仍出现 `IndexError`，则发出警告并改用 PyTorch/CUDA 扩展后端。其他导入异常仍会正常抛出。

6. 新增 `pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou_torch.py`。
   - 通过仓库已编译的 `iou3d_nms_cuda` 扩展实现 KITTI 评估器所需的旋转框重叠计算接口。将 KITTI BEV 矩形转换为等价的薄 LiDAR 盒，计算旋转后的交集面积，并实现 IoU 及两种方向的重叠比例。该实现不需要新增依赖，也不修改环境中安装的 Numba。

7. 新增 `pcdet/datasets/kitti/kitti_object_eval_python/numba_cuda_compat.py`。
   - 当前进程仅有一张可见 GPU，但驱动返回的活动 CUDA 上下文编号超出 Numba 的本地设备列表。该模块只在这一单卡且编号越界时，尝试把上下文映射到本地逻辑设备 0；只有活动上下文句柄与该设备的 primary context 句柄一致时才映射。句柄不匹配时不做映射，保留原有后备路径。这个处理没有把任意设备编号无条件改成 0。

8. 新增 `tools/test_osdar23.py`。
   - 添加针对性 `unittest` 回归测试，覆盖四元数归一化和类别筛选、PCD 字段提取及 URI 配对、帧划分和空标注、KITTI 长类别名保留、单卡 Numba CUDA 上下文映射，以及 GPU 旋转框 IoU/面积计算规则（包括旋转框和不相交框）。

9. 新增并持续维护本文档 `OSDAR23_ADAPTATION.md`。
   - 记录适配范围、文件和数据改动、命令、数据统计、问题、验证结果及限制。

## 转换后的数据与统计

2026-12-04 已根据当前解压目录重新转换全部 45 个序列，共 1534 个标注帧，并按每个序列末尾 20% 划分训练/验证数据。转换点云、info 和摘要均位于 `/root/autodl-tmp/datasets/osdar23/voxelnext_format`，合计约 5.0 GB。转换过程只读取原始标注和 PCD，没有修改原始序列。

| 类别 | 标注框总数 | 训练集 | 验证集 |
|---|---:|---:|---:|
| road_vehicle | 1311 | 1077 | 234 |
| person | 13508 | 10907 | 2601 |
| buffer_stop | 745 | 583 | 162 |
| train | 1119 | 880 | 239 |

训练集有 1226 帧，验证集有 308 帧。重新转换前，只包含 250 帧的旧转换结果已经过时；本次已更新所有点云 NPY、训练/验证清单、info pickle 和转换摘要。校验确认 1534 个帧 ID 均唯一，清单和 info 数量一致，且每个 ID 都有对应点云文件；重新统计得到的四类标注框数量与转换摘要完全一致。`train` 类不再只有旧子集中的 10 个框，但类别分布及序列间分布仍需进一步检查。

OSDaR 文档说明 LiDAR 参考坐标轴为 x 向前、y 向左、z 向上。所选 cuboid 四元数中的 roll/pitch 较小，最大绝对 roll 约 2.85 度、pitch 约 0.20 度。原生 VoxelNeXt 只表示 yaw，因此转换时有意将轻微倾斜的盒子近似为水平面上的 yaw 盒。当前尺寸转换假设 OpenLABEL 的 `dx,dy,dz` 分别对应 cuboid 本地坐标系的 x/y/z 轴。该假设通过数值和合成测试验证过，但仍需叠加到真实点云上进行视觉确认。

## 遇到的问题及处理

1. 最初构建数据集时，在选择 `CustomDataset` 之前就失败，因为数据集注册表无条件导入 Argo2，而环境中没有 `av2`。现已将 Argo2 注册改为可选。
2. 最初导入原生 KITTI 评估器时，Numba CUDA 内核报错 `IndexError: list index out of range`。Torch 可以识别 RTX 4090，Numba 也能枚举到 1 张设备，但 Numba 创建 CUDA 上下文后，`cuCtxGetDevice` 返回编号 `8`；Numba 将其当作设备列表下标，而本地列表只有索引 `0`。先后测试 Numba 0.58.1、0.56.4、0.58.0 后，错误都仍存在，因此单纯调整 Numba 版本没有解决问题。现新增单卡上下文编号兼容模块：只有在上下文句柄确认属于唯一可见 GPU 时才将本地编号映射为 0。修改后原生 Numba evaluator 已成功导入，并在验证集烟雾测试中实际运行；若设备数量或上下文句柄不符合条件，仍保留 PyTorch/CUDA 后备实现。
3. KITTI 类别映射曾将 `Pedestrian` 写入为 `person` 分配的短字符串数组，导致名称被静默截断。现已在映射时创建足够宽度的新 NumPy 字符串数组，并添加回归测试。
4. 第一版配置的翻转轴不适用于仅向前扩展的点云范围。现已改为左右镜像，并在配置中说明 OpenPCDet 的轴约定。
5. 标准 KITTI 评估器目前仅用于确认兼容流程。它会伪造图像框，并套用 KITTI 类别、物体高度及阈值；图像 AP 和映射类别 AP 不能解释为 OSDaR 性能。用完全相同的标注框做评估时，稀少且特别长的 `train` 框仍表现出不可信的评估行为，因此更应谨慎看待这些指标。本次适配尚未实现专用的 OSDaR 评估指标。

## 使用命令

仓库现有训练脚本会根据当前工作目录解析相对路径形式的 `DATA_PATH`，因此应在 `tools/` 目录下运行。先激活已经配置好的 Conda 环境：

```bash
conda activate voxelnext
cd /root/autodl-tmp/voxelnext/VoxelNeXt/tools
OMP_NUM_THREADS=1 python prepare_osdar23.py
OMP_NUM_THREADS=1 python create_osdar23_gt_database.py
OMP_NUM_THREADS=1 python -m unittest test_osdar23 -v
OMP_NUM_THREADS=1 python train.py --cfg_file cfgs/osdar23_models/voxelnext.yaml --workers 4
```

针对当前仓库，转换脚本默认读取 `/root/autodl-tmp/datasets/osdar23`，并写入 `/root/autodl-tmp/datasets/osdar23/voxelnext_format`。数据位于其他位置时，可使用 `--source` 和 `--output` 覆盖默认路径。当前环境继承的 `OMP_NUM_THREADS` 值为 0，会产生 OpenMP 警告，因此命令中设为 1。训练日志和 checkpoint 写入仓库中被 Git 忽略的 `output/` 目录。已完成的单 epoch 验证使用单独的测试命令运行，没有包含在完整训练命令中。

## 验证记录

- 首次适配时完成过 250 帧转换；2026-12-04 检查到新增序列后，重新转换当前全部 1534 帧。最终清单、info、NPY 文件数量均为 1534，四类标注总数与上表一致。
- 曾在旧配置下成功构建包含 50 个样本的 `CustomDataset` 验证数据加载器，网格尺寸为 `[1440, 400, 40]`；该记录对应旧的较大前向范围，不代表当前范围配置已完成相同验证。
- 在 RTX 4090 上使用原生 VoxelNeXt 对 batch size 为 2 的批次完成前向计算、loss 和反向传播；初始 loss 约为 17.10。
- 为排查 Numba 设备枚举异常，在 `voxelnext` 环境先后测试 Numba 0.58.1、0.56.4 和 0.58.0，匹配的 llvmlite 版本分别为 0.41.1、0.39.1 和 0.41.1。Python 3.8.10、PyTorch 1.10.0+cu113、spconv 2.3.6 和 NumPy 1.23.5 保持不变，`pip check` 通过。版本切换本身均未解决设备编号异常。当前环境保留用户指定的 Numba 0.58.0。
- 新增兼容处理后，Numba CUDA 单卡上下文测试通过，且原生 Numba `rotate_iou` 后端的相同框 IoU 自测为 1。全新进程导入 KITTI evaluator 后确认实际选择 `pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou`，并使用原生 Numba 后端完成了 OSDaR 全部 50 个验证帧的标注框评估烟雾测试。
- 通过兼容评估器完成空预测和真实标注框预测的流程测试。空预测得到零指标；相同标注框的测试也完成了重叠计算检查。指标数值本身不作为 OSDaR 分数。
- 在 `tools/` 目录运行 `python -m unittest test_osdar23 -v`，7 项测试全部通过，包括单卡 Numba 上下文映射及 GPU 旋转框重叠测试。
- 使用真实训练入口、2 个 worker 和固定随机种子完成 1 个 epoch。100/100 个 batch 均完成；日志中的 loss 从首批次的 27.16 降至末批次的 3.656。成功保存约 89.6 MB 的 `checkpoint_epoch_1.pth`，并对全部 50 个验证帧完成自动评估。这验证了训练更新、checkpoint 保存及评估流程，不代表模型已达到有效检测效果。
- 改动完成后运行 `git diff --check`，检查通过。

### 2026-12-04：点云范围与数据增强对齐 RailVoxelDet

- 修改 `tools/cfgs/osdar23_models/voxelnext.yaml`：将 `POINT_CLOUD_RANGE` 和 `POST_CENTER_LIMIT_RANGE` 统一设置为 `[-76.8, -76.8, -4.8, 76.8, 76.8, 4.8]`；将随机翻转轴设为 `['x', 'y']`，旋转设为约 ±45°。缩放本来就是 `[0.95, 1.05]`，保持不变；VoxelNeXt 体素大小 `[0.2, 0.2, 0.3]` 也保持不变。
- 以当前转换数据的标注框中心统计，新范围内会覆盖 13,588 / 16,683 个框中心；3,095 个框中心（约 18.5%）在范围外。其中训练集范围外 2,514 / 13,447，验证集范围外 581 / 3,236。当前 OpenPCDet 的 `mask_boxes_outside_range_numpy` 默认按框中心过滤（`REMOVE_OUTSIDE_BOXES: True` 且未设置 `USE_CENTER_TO_FILTER: False`），所以训练预处理会过滤这 3,095 个范围外框；超出范围的点也不会进入体素网格。
- 新网格尺寸按 `(76.8 - (-76.8)) / 0.2`、`(76.8 - (-76.8)) / 0.2`、`(4.8 - (-4.8)) / 0.3` 计算为 `[768, 768, 32]`。调整范围时尚未立即重新跑数据加载；之后在启用 GT 采样的配置下已完成样本体素化和 GPU 训练/验证烟雾测试，记录见下文。

### 2026-12-04：GT database 采样与 IoU 分支对齐 RailVoxelDet

- 修改 `tools/cfgs/osdar23_models/voxelnext.yaml`，新增 `gt_sampling` 配置：读取数据目录中的 `custom_dbinfos_train.pkl`，按 `road_vehicle:5`、`person:5`、`buffer_stop:5`、`train:5` 的最少点数过滤数据库对象，并设置采样组 `road_vehicle:10`、`person:1`、`buffer_stop:15`、`train:10`。由于 `LIMIT_WHOLE_SCENE: True`，这些是每帧每类采样后的目标数量上限，不是固定额外增加数；已有目标会抵扣配额，碰撞检查也可能让实际数量低于配额。
- 使用现有 `CustomDataset.create_groundtruth_database` 逻辑从 `custom_infos_train.pkl` 和对应训练点云生成数据库对象文件及 `custom_dbinfos_train.pkl`。生成过程只使用训练 split，不从验证 split 取目标，避免验证数据泄漏。
- 新增 `tools/create_osdar23_gt_database.py`，用于在需要时重建该数据库；默认使用当前 OSDaR 转换目录，也可传入 `--data-root`。首次生成发现 `CustomDataset.create_groundtruth_database` 使用 `Path` 却未导入，补上该标准库导入后生成成功。
- 数据库共生成 13,447 个目标点云文件，约 0.162 GB；索引文件约 2.54 MB。按至少 5 个点过滤后可供采样的实例数为：`road_vehicle` 1,071、`person` 10,841、`buffer_stop` 579、`train` 880。少数目标点数不足 5，因此被采样器排除。
- 修改检测头配置启用现有原生 `VoxelNeXtHead` 的 `IOU_BRANCH`，增加单通道 `iou` 输出头，采用 RailVoxelDet 的 `RECTIFIER` 参数和逐类 NMS 阈值/上限；分类损失权重为 `1.0`、框回归损失权重为 `2.0`。未替换 VoxelNeXt 的 backbone 或检测头类，因而这仍是原生 VoxelNeXt 加其仓库内已有的 IoU 分支实现，不等同于 RailVoxelDet 的 RailFastVoxelNet。
- 验证：训练数据集成功读取并启用数据库采样；抽样帧体素化后有 25,462 个 voxels，GT 数量为 14。batch size 2 的模型前向、分类/框/IoU loss 和反向传播均成功，loss 约 27.26，其中 IoU loss 约 1.98、IoU box regression loss 约 2.42。验证模式单帧推理和 IoU 校准后的逐类 NMS 也成功，输出 150 个预测框。以上是流程烟雾测试，不代表模型精度。
- 尚未运行新配置的完整训练。启用数据库采样会改变每个训练样本的组成，开启 IoU 分支会改变训练目标和推理分数；新模型的 checkpoint 不能与旧的无 IoU 配置直接视为同一实验结果。应从头训练，并与未启用这两项的基线做对照。

## 当前限制与后续工作

- 当前 `train` 类有 1119 个框（训练集 880 个、验证集 239 个），比旧的 250 帧子集大幅增加；仍需按序列统计类别分布，并通过可视化检查这些长列车框。
- 当前按每个序列末尾帧切分训练集和验证集，前后相邻帧可能高度相关。应将此划分视为流程验证划分，而不是独立泛化基准。要按完整序列留出验证集，需要有足够的各类样本。
- 当前按用户要求采用 RailVoxelDet 的 +/-76.8 米范围，会排除约 18.5% 标注框中心位于范围外的目标；相比旧配置，覆盖距离更远但仅向前延伸的区域会减少。按当前 OpenPCDet 默认中心过滤逻辑，训练集的范围外框会被直接移除。
- 目前还没有将标注框叠加到点云上做视觉检查。正式开展较长训练前，应检查近处、远处及不同朝向的目标，确认尺寸和 yaw 方向。
- 现有评估器不是 OSDaR 官方评估指标。报告基准结果前，应实现适用于该数据集的评估方法。
- 本次没有启动完整的 80 epoch 训练；这些仓库改动也尚未提交或推送。
