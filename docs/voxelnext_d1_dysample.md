# OSDaR23 · D1 稀疏 DySample+

## 实验问题

C5、C6 的固定坐标放大只把粗层信息落在步长为 2、4 的格点上。D1 检验同一组输出位置改用可学习采样后，四类整体 3D AP_R40 能否提高。只安排一次从头训练，主指标固定比较第 160 轮。

直接替换 C5、C6 向 C4 网格投影的操作。原有对齐位置也参与学习，每层只贡献一次。保留 C4 细节、各层沿高度求和、位置并集、conv_out、shared_conv、检测头、监督与解码。这样可把错位的粗层信息带到已有细层位置，同时避免叠加两份同源特征。风险是动态偏移可能模糊小目标边缘，或把长车和邻近物体混在一起。保持坐标并集也意味着三层均无覆盖的位置仍无新增查询。

## 实现与来源

- [Learning to Upsample by Learning to Sample，ICCV 2023](https://arxiv.org/abs/2308.15085)。参考 Wenze Liu 的 [DySample 独立实现](https://github.com/tiny-smart/dysample/blob/81a1de5caa95d55a0f5488425fa53ec7ef47f8f0/dysample.py)（MIT）。本地独立实现稀疏查找与聚合，不依赖外部仓库。
- 作者[检测配置](https://github.com/tiny-smart/detection-with-upsamplers/blob/fef67b6a83cc25aa014b6f3d1715852c04bd99f4/configs/dynamic_upsampling/faster-rcnn_r50_fpn_dysample-lpg4ds_1x_coco.py)（Apache-2.0）经同版本的 `mmdet/models/necks/fpn_upsample.py` 调用 `mmdet/models/upsamplers/dysample.py`。采用 LP、4 组、动态范围控制。scope 层跟随独立实现省去偏置，作者检测版本带偏置。
- [稀疏算子](../pcdet/models/backbones_3d/d1_modules/sparse_dysample.py) · [主干子类](../pcdet/models/backbones_3d/spconv_backbone_voxelnext_d1.py) · [独立配置](../tools/cfgs/osdar23_models/voxelnext_d1_dysample.yaml) · [测试](../tools/test_voxelnext_d1_dysample.py) · [启动脚本](../tools/train_voxelnext_d1_dysample.sh)。原主干抽出 `fuse_multiscale`，禁用 D1 时原样调用。启用时辅助输出 `multi_scale_3d_features['x_conv4']` 保存原 C4，基线该字段含拼接的粗层。当前 MaxPool 检测头读取融合后的 `encoded_spconv_tensor`。

| 操作 | 作者实现 | D1 的选择与影响 |
|---|---|---|
| 偏移和分组 | 1×1 卷积后按像素重排 | 在非空粗层行上用线性层，按目标余数选取子像素，顺序为 x/y、组、子行、子列。128 通道分 4 组。偏移权重标准差 0.001，偏置为零，scope 权重全零。位移为 `offset × 0.5 × sigmoid(scope)`，初值接近零，无硬截断。 |
| 采样坐标 | 图像半像素网格 | 对称填充和步长卷积共用原点。以 `q/2`、`q/4` 采样 C5、C6。只查询 `S4 ∪ 2S5 ∪ 4S6`，输出网格高 96、宽 144，步长 8。C4、C5、C6 分别为每格 1.6、3.2、6.4 米。 |
| 邻域 | 稠密双线性采样与边界复制 | 按场景分开查四角，越界或缺失角权重归零，在有效角上归一化。预测偏移的父格缺失时用固定邻域。原对齐位置若有效权重和低于 1e-6，或只剩一个其他点，则回到原值。新增贡献无有效支持时为零。 |
| 融合 | 稠密 FPN 逐级上采样 | 直接计算 `F4 + sampled_C5 + sampled_C6`。对齐位置增益为 1，新增贡献的逐通道可学增益分别从 0.10、0.05 开始。新增位置仅单角有效时使用固定邻域，再乘 0.25。未叠加其他实验模块。 |

## 验证记录

在项目的 `tools/` 目录，使用 voxelnext 环境。CPU 运行命令如下。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 D1_REAL_CPU=1 /root/miniconda3/envs/voxelnext/bin/python -m unittest -v test_voxelnext_d1_dysample
```

- D1 共 9 项通过，跳过 1 项 CUDA。两种倍率在稠密内部点对照独立 Conv2d、pixel_shuffle、grid_sample 参考的输出及梯度，参考使用同一 BEV 原点。未和官方算子直接对跑。另覆盖空集合、批次和边界隔离、孤立点、锚点替换、零偏移零增益恢复基线、禁用回退和 CPU BF16。无梯度重算路径。
- CPU Native 主干双样本反传，8 个新增参数张量均被 adam_onecycle 收集一次并更新。真实增强训练帧 `10_station_suelldorf_10.1__216` 共 27,883 个体素，随机初始化整网损失 16.9034，8 个张量梯度均非零且有限。仅测试时用 CPU 旋转框 BEV IoU 和高度交集计算 3D IoU，并适配 spconv 的 CPU 偏置与检测头的设备常量。
- 只在验证测试中读入基线第 160 轮的 272 个状态张量，缺失项恰好是 D1 的 8 项。验证帧 `10_station_suelldorf_10.1__224` 共 27,689 个体素。C4、C5、C6 分别为 1,491、615、234 个 BEV 位置，融合并集 1,812 个位置，特征范数中位数依次为 5.28、9.31、12.98、7.54。检测头输入 3,257 个位置，无真值解码 25 个框。这些检查只验证功能。
- 参数从 8,257,005 增至 8,298,381，净增 41,376。该验证帧的两层 offset 和 scope 投影增加约 1,271 万次乘加，另有排序、索引和插值开销。未测 GPU 吞吐、显存或 AP。独立的单步 CUDA 检查可用 `D1_REAL_GPU=1 python -m unittest -v test_voxelnext_d1_dysample.RealData.test_gpu_step`，需在有 GPU 的 voxelnext 环境运行。

## 一次正式训练

```bash
bash /root/autodl-tmp/voxelnext/VoxelNeXt/tools/train_voxelnext_d1_dysample.sh
```

仅执行过脚本语法和 `--check` 参数解析。使用基线 `voxelnext_maxpool_classwise_x1536` 的数据、增强和检测配置，单卡 batch 4，4 个加载进程，160 轮，Adam OneCycle，LR 0.003，FP32，种子 666。历史运行未固定种子，比较有随机性。无预训练、无续训。输出目录 `output/osdar23_models/voxelnext_d1_dysample/lp4_160ep_bs4/`，已有权重时启动脚本退出。

每轮保存，滚动保留最近 18 轮，完成后评估第 143 至 160 轮。以完整 Adam 权重 99,214,850 字节推算每份约 95.09 MiB。含 10% 余量及单独一份 latest_model 约 1.94 GiB，另预留 1.8 GiB。检查时剩余 3.839 GiB，脚本启动时按向上取整的 3,839 MiB 检查。

基线记录位于 `output/osdar23_models/voxelnext_maxpool_classwise_x1536/iou_maxpool_160ep/eval/eval_all_default/all_epochs/log_eval_20261224-204932.txt`。第 160 轮 road_vehicle、person、buffer_stop、train 的严格 3D AP_R40 分别为 40.6001、86.3504、92.5000、57.4996，对应 IoU 0.70、0.50、0.70、0.70。四类均值为 **69.2375**。D1 尚无正式结果。
