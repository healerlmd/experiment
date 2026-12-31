# OSDaR23 上的 VoxelNeXt 双分支与多尺度融合

## 实验入口

从仓库的 `tools/` 目录运行。新配置用顶层 `_BASE_CONFIG_` 继承原配置，加载器按运行目录解析相对路径。复现实验时保留基线 YAML 和所用的增量 YAML。

| 实验 | `cfgs/osdar23_models/` 下的配置 | Conv4 双分支 | 三尺度对齐 | 尺度选择 |
| --- | --- | --- | --- | --- |
| A | voxelnext_pvtransformer_classwise_x1536.yaml | 关 | 关 | 原始求和 |
| B | voxelnext_lion.yaml | 开 | 关 | 原始求和 |
| C | voxelnext_aligned_fusion.yaml | 关 | 开 | 有效尺度等权 |
| D | voxelnext_adaptive_fusion.yaml | 关 | 开 | 学习权重 |
| E | voxelnext_lion_fusion.yaml | 开 | 开 | 学习权重 |

在有可用 CUDA 设备、已准备好 OSDaR23 数据和本项目扩展的环境下，完整方案的启动命令如下。

```bash
cd /root/autodl-tmp/voxelnext/VoxelNeXt/tools
OMP_NUM_THREADS=1 /root/miniconda3/envs/voxelnext/bin/python train.py \
  --cfg_file cfgs/osdar23_models/voxelnext_lion_fusion.yaml \
  --extra_tag full_run --workers 4
```

基线 YAML 默认训练 80 轮，每卡 batch size 为 4。若比较之前手动指定 160 轮的实验，各组统一加 `--epochs 160`，同时保持数据、随机种子、批大小和评估条件一致。训练前确认存储空间充足。切换配置或重复实验时使用独立的 `--extra_tag`，避免训练脚本自动续跑同目录旧权重。

从原模型初始化可用 `--pretrained_model`，新分支保留初始化值。`--ckpt` 用于恢复结构和优化器都相同的实验。训练与测试使用同一份配置。

## 模块与兼容性

- `LOCAL_GLOBAL_FUSION.ENABLED` 控制 Conv4 最后一个残差块。原卷积权重名保持不变。长距离分支采用 LION v2 窗口顺序、帧内分组填充、X 和 Y 串行双向 Mamba-1，并在恢复原行序后以逐通道门控加入净更新。位置编码使用归一化三维坐标。
- Conv4 双分支直接使用安装的 mamba_ssm.Mamba，X 和 Y 方向各有前向与反向 Mamba。状态递推由 Mamba 的 CUDA selective_scan_cuda 扩展执行。没有 NumPy 或纯 PyTorch 递推替代。该实现采用两个官方 Mamba 模块组成双向分支，权重与 LION 自定义共享投影的 Mamba 模块不兼容。
- `MULTI_SCALE_FUSION.ENABLED` 控制独立高度压缩和稀疏对齐。三个尺度保留原始投影坐标并集，粗尺度只查询同一帧内的有效邻居。`USE_SCALE_GATE` 控制逐位置学习权重或有效尺度等权。`USE_RESIDUAL` 保留原始求和路径。输出仍为步长 8、128 通道。
- 两个开关都关时使用原主干前向。新增分支的层缩放初值为 0.01。C 和 D 均含独立投影和残差路径，比较两组可单独观察尺度门控的贡献。
- 参考 LION 官方实现 `happinesslz/LION` 的版本 `f7cbdf97e805de3d6beff5f1995e45926680ad4f` 中的 `lion_backbone_one_stride.py` 和 `mamba_simple.py`。本项目的多尺度插值和门控是针对 VoxelNeXt 的改动。

## 当前机器的安装环境

本机使用 `voxelnext` 环境中的 Python 3.8、PyTorch 1.10.0+cu113、`mamba-ssm==1.2.0.post1`、`causal-conv1d==1.2.0.post2` 和 `triton==2.1.0`。官方 Python 模块直接调用 CUDA 扩展。为适配本机编译内存上限，使用 CUDA 11.8 将同一版本的扫描内核按序列长度和精度拆开编译，保留 FP32 和 FP16 输入及实数 FP32 状态权重。该构建不支持 BF16 或复数状态。扩展包含 compute_70 PTX，训练机需要支持该 PTX 版本的驱动和计算能力至少为 7.0 的 GPU。首次运行可能需要驱动即时编译。

两个带 CUDA 扩展的本地安装包保存在 `/root/voxelnext-wheels/torch1.10-cu113/`。它们针对本机 Linux x86_64、CPython 3.8 和上述 PyTorch 版本构建。当前环境已经安装。若在相同环境中恢复，可执行以下命令。

```bash
/root/miniconda3/envs/voxelnext/bin/python -m pip install --no-deps --force-reinstall /root/voxelnext-wheels/torch1.10-cu113/*.whl
/root/miniconda3/envs/voxelnext/bin/python -m pip check
```

`--no-deps` 保留已有依赖版本。若更换 Python 或 PyTorch，请改用与新环境匹配的安装包。

`adam_onecycle` 原先只收集叶子模块的参数。现在将原分组遗漏且带有 `_no_weight_decay` 标记的参数加入独立的零衰减组。Conv4 两个方向共四个 Mamba 实例，合计 8 个 `A_log` 和 `D` 张量。原基线保留原有分组。

## 验证

在 `tools/` 下运行以下命令，无需下载权重。

```bash
OMP_NUM_THREADS=1 /root/miniconda3/envs/voxelnext/bin/python -m unittest test_voxelnext_lion -v
```

无 GPU 时只验证模块构造、分组索引、优化器和不依赖 Mamba 的稀疏融合计算。有 GPU 时同一条命令还会运行长度 2048 的 FP32 和 AMP 双向 Mamba 前反向测试、帧间隔离测试及主干对照测试。完整检测头、显存峰值和 AP 需要另行实测。
