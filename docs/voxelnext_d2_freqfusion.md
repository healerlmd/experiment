# OSDaR23 · D2 稀疏 FreqFusion

## 实验与接入

以四类严格 3D AP_R40 的算术平均衡量第 160 轮的变化。固定沿用基线的 1,226 帧训练集、308 帧验证集和按框中心过滤的评估范围。使用本项目的 KITTI 映射口径。历史基线未固定随机种子，本次固定为 666，单次实验存在随机波动。

| 指标 | road_vehicle | person | buffer_stop | train | mAP |
|---|---:|---:|---:|---:|---:|
| 3D IoU | 0.70 | 0.50 | 0.70 | 0.70 | |
| 基线第 160 轮 | 40.6001 | 86.3504 | 92.5000 | 57.4996 | 69.2375 |
| D1 第 160 轮，辅助参考 | 43.4499 | 85.5706 | 92.4202 | 58.8672 | 70.0770 |

基线与 D1 记录分别在以下项目相对路径。

- `output/osdar23_models/voxelnext_maxpool_classwise_x1536/iou_maxpool_160ep/eval/eval_all_default/all_epochs/log_eval_20261224-204932.txt`
- `output/osdar23_models/voxelnext_d1_dysample/lp4_160ep_bs4/train_20261231-104433.log`

[主干子类](../pcdet/models/backbones_3d/spconv_backbone_voxelnext_d2.py) 只重写 `fuse_multiscale`。先在 C4、C5、C6 各自网格按高度求和，BEV 每格分别为 1.6、3.2、6.4 米。通过两个独立的 [FreqFusionBlock](../pcdet/models/backbones_3d/d2_modules/sparse_freqfusion.py) 计算 P5 = FF(C5, C6) 和 P4 = FF(C4, P5)。每级只在细层与粗层投影的并集计算，最终输出仍为 `S4 ∪ 2S5 ∪ 4S6`。没有叠加原求和或 D1 分支。保留 conv_out、shared_conv、步长 8 检测头、标签分配、IoU 监督、分数校准和逐类 MaxPool。训练与推理使用同一融合路径，没有额外损失。辅助输出 x_conv4 保存原始 C4，检测头只使用 encoded_spconv_tensor。禁用 D2 时回到基线的投影与辅助输出。

## 原作与适配

参照 Chen 等的 [FreqFusion 论文](https://arxiv.org/abs/2408.12879) 和作者仓库 84cf2270dd51（Apache-2.0）。依据 [R50 检测配置](https://github.com/Linwei-Chen/FreqFusion/blob/84cf2270dd51a73e9176f4c5246ce6eb6d6d117c/mmdetection/configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco_freqfusion.py)、[FPN 调用](https://github.com/Linwei-Chen/FreqFusion/blob/84cf2270dd51a73e9176f4c5246ce6eb6d6d117c/mmdetection/mmdet/models/necks/fpn_carafe.py#L284-L407) 和 [核心实现](https://github.com/Linwei-Chen/FreqFusion/blob/84cf2270dd51a73e9176f4c5246ce6eb6d6d117c/mmdetection/mmdet/models/necks/FreqFusion.py#L65-L396) 独立实现，无需安装 MMCV 或外部 CUDA 算子。

| 原始机制 | D2 实现与影响 |
|---|---|
| 增强初始融合 | 两路 128 通道各压缩为 32。先对细层压缩特征做高通增强，再用初始低通核重组粗层低通 logits。合并的新低通核用于重组粗层高通 logits。每级内部共用同一对核生成器。 |
| ALPF 与 AHPF | 5×5 粗层低通重组，3×3 细层高通残差。细层输出为原值加上原值与局部均值之差。生成器用 3×3 邻域展平和线性层实现。掩码只覆盖有效邻居，softmax 后乘二维 Hamming 窗并重新归一化。只有自身时细节为零。空窗口输出零。 |
| 相似度引导偏移 | 在每个场景的有效行上按每组 8 通道做 GroupNorm。拼接 dilation=2 的八邻域余弦相似度和归一化特征，分别预测偏移与门控。按细层子像素相位选取粗层预测，缺失一路时该路贡献为零。合并偏移乘 sigmoid 门控，分 4 组重采样已上采样的低通结果。 |
| 采样与边界 | 细层坐标 q 的父格为 floor(q/2)，重采样位置为 q + 2Δ。直接选择相位等价于规则两倍网格的子像素重排。用场景内整数索引表查行号，无稠密特征图。双线性只使用有粗层支持的角点，有效权重和低于 1e-6 时回退到 q 的低通值。与原图像边界复制及零填充有行为差异。 |
| 初始化 | 采用作者 FreqFusion 最外层初始化后的权重分布。低通和高通生成器标准差 0.001，压缩、偏移和门控均为 Xavier uniform，偏置为零。独立初始化不改变原检测头随机数序列。 |

验证集几何推算中，约 75.1% 的 C4 坐标未命中同位置粗层特征，最终并集约 11.7% 仅来自粗层。邻域重组可能改善车辆和列车的定位，也可能混合相邻行人或放大稀疏边界噪声。应同时查看四类 AP、少点目标误检和框尺寸误差。几何覆盖与单帧损失无法预测涨点。

## 验证记录

在项目 tools 目录使用 [专项测试](../tools/test_voxelnext_d2_freqfusion.py)。本机容器内存限制为 2 GiB，首次合并测试收到 SIGKILL。单独检查四帧通过，调整 CPU 内存分配环境后整套复跑通过，未调整模型或训练预算。

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_TRIM_THRESHOLD_=0 MALLOC_MMAP_THRESHOLD_=131072 D2_REAL_CPU=1 /root/miniconda3/envs/voxelnext/bin/python -m unittest -v test_voxelnext_d2_freqfusion test_voxelnext_d1_dysample.Integration
~~~

- D2 通过 10 项，另通过 D1 的 2 项集成回归。跳过 1 项 GPU 测试。独立稠密参考使用 Conv2d、unfold、GroupNorm、pixel_shuffle 和 grid_sample，按照本地边界规则核对整个单级模块、输入和所有参数梯度。另覆盖边界、孤立点、空输入、缺邻居、顺序、批次隔离、CPU BF16、禁用回退、初始化随机数和坐标完整性。未与官方 MMCV 算子直接对跑。未启用梯度重算。
- 两级模块共 94,180 个新增参数，整网 8,351,185 个参数，基线 8,257,005 个。合成双样本主干反传后，40 个新增参数张量都被 Adam OneCycle 收集一次并更新。按验证集平均坐标数估算，主要投影和滤波约增加 0.09 GMAC/帧，未计索引查找、归一化和部分逐元素操作。
- CPU 上使用 spconv Native，测试时适配检测头设备常量，并用项目 CPU 旋转框交集与高度重叠计算对齐 IoU。增强训练帧 10_station_suelldorf_10.1__216 有 27,883 个体素，从头初始化整网损失 15.4888，所有 D2 参数梯度有限且非零。
- 验证时只为检查兼容性读取基线 iou_maxpool_160ep/ckpt/checkpoint_epoch_160.pth，272 个状态张量全部兼容。新增 40 个可训练张量及 4 个 Hamming 缓冲。验证帧 10_station_suelldorf_10.1__224 有 27,689 个体素，C4、C5、C6、融合并集分别有 1,491、615、234、1,812 个位置，特征范数中位数依次为 5.28、9.31、12.98、16.08。检测头输入 3,257 个位置，无真值解码 32 个框。四个场景逐帧提取 BEV 再合批，融合的 7,777 行输出与逐帧对照一致。
- 当前无可见 GPU，未测整网 batch 4 的 CUDA 显存、速度或精度。下列独立检查只在临时模型执行一个更新步骤和无真值推理，不写正式权重。

~~~bash
OMP_NUM_THREADS=1 D2_REAL_GPU=1 /root/miniconda3/envs/voxelnext/bin/python -m unittest -v test_voxelnext_d2_freqfusion.RealData.test_gpu_step
~~~

## 一次正式训练

[独立配置](../tools/cfgs/osdar23_models/voxelnext_d2_freqfusion.yaml) 继承 voxelnext_maxpool_classwise_x1536。[启动脚本](../tools/train_voxelnext_d2_freqfusion.sh) 已通过 bash 语法和 --check 实际参数解析。单卡 batch 4，4 workers，160 轮，Adam OneCycle，最大学习率 0.003，FP32，从头训练，不加载预训练或续训权重。没有启动正式训练。

~~~bash
bash /root/autodl-tmp/voxelnext/VoxelNeXt/tools/train_voxelnext_d2_freqfusion.sh
~~~

输出目录为 `output/osdar23_models/voxelnext_d2_freqfusion/topdown_160ep_bs4/`。若 ckpt 中存在权重，脚本退出以防 train.py 自动续训。每轮保存并轮换最近 15 轮，训练结束评估第 146 至 160 轮，固定用第 160 轮比较。

基线完整 Adam 权重为 99,214,850 字节。按新增参数每个 12 字节估算每份 95.70 MiB，含 10% 余量按 105.27 MiB 计。最近 15 轮和额外一份 latest_model 合计约 1.645 GiB。另留 1 GiB 给日志、评估和其他写入。交付时输出盘可用约 3.527 GiB，启动时再次检查至少 2,709 MiB，空间不足会退出，保留原实验文件。
