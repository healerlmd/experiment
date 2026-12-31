# B2 · OSDaR23 上的 PointGroup 双坐标分组

B2 指实验模块，Conv3（C3）指插入位置。基线为 `voxelnext_maxpool_classwise_x1536`，保留 MeanVFE、原来的 BEV 融合、分类别 MaxPool、IoU 分支、目标分配和后处理。本实验独立于 B1。

## 实现与参考

参考 [PointGroup 论文](https://arxiv.org/abs/2004.01658) 第 3.2 至 3.4 节和 [作者仓库](https://github.com/JIA-Lab-research/PointGroup/tree/a41c2cd22808861f0d4986b2825875c10bb661e5) 的 `model/pointgroup/pointgroup.py`、`lib/pointgroup_ops/src/bfs_cluster`（Apache-2.0）。本地为独立实现，未做作者算子的数值等价验证。

| 环节 | 原论文 | 本地选择及影响 |
| --- | --- | --- |
| 表示 | 三维点 | Conv3 后、Conv4 前，步长 4、64 通道。按批次与三维索引匹配输入细体素，取细体素中心均值 P。仅处理有观测的活跃位置，粒度较粗 |
| 监督 | 实例掩码和点语义 | 由旋转三维框生成背景及四类语义。一个位置触及多框就忽略。每个实例的目标质心只统计唯一归属位置内的框内细体素。框内背景会引入噪声 |
| 分组 | 原坐标和偏移坐标分别做同类 BFS | 在 P 和 Q = P + 预测 XYZ 偏移上独立分组，半径分别为 1.5 m 和 0.6 m，每组至少 2 个位置。CPU SciPy 搜索会引入同步开销 |
| 评分 | 候选重体素化、稀疏 U-Net 和池化 | 两路共用轻量 MLP，输入包括特征均值与最大值、P 和 Q 的标准差、语义置信度均值和组大小的 log1p。目标是组与所有弱标注实例的最大位置集合 IoU，0.25 至 0.75 线性映射到 0 至 1 |
| 输出 | 候选掩码和实例 NMS | 每个成员按组分数加权汇集组平均特征。分母取 1 与该成员所有组分数之和的较大值。通过零初始化线性层残差写回，保持原有稀疏坐标，无法补空格 |

前 20 轮正常训练检测器，B2 仅学习语义与偏移。第 21 轮起启用分组、评分和残差。辅助损失系数依次为语义交叉熵 1、以米计的 XYZ L1 0.1、方向 1−cos 0.2、组评分 BCE 0.5。语义背景类别权重 0.1，前景各 1。以上参数是这次检测适配的选择，未做超参搜索。

## 运行

从仓库根目录执行。运行前需要单卡 CUDA 环境，训练入口会检查 GPU、scatter 算子、剩余空间和同名权重。附加 `--check` 只解析配置。启动器以单卡 batch 4、4 workers、Adam OneCycle、最大学习率 0.003、FP32、种子 666 从头训练 160 轮。历史基线实际训练 160 轮，未固定种子。

```bash
bash tools/train_voxelnext_b2_pointgroup.sh
```

实验目录为 `output/osdar23_models/voxelnext_b2_pointgroup/conv3_160ep_bs4/`。每轮保存到 `ckpt/`，滚动保留最后 13 轮，并为可能生成的 `latest_model.pth` 留空间。训练器会评估第 160 轮，结果在 `eval/eval_with_train/epoch_160/val/`。TensorBoard 的 `train/b2_p_*` 和 `train/b2_q_*` 分别表示两套分组。

- `coverage` 表示预测前景中进入有效分组的比例，`groups` 为组数。无候选时两者记零。
- `purity` 为组内最大实例占比的组均值，`mixed` 为触及多个实例的组占比，`split` 为在已触及实例中被同一路多个组覆盖的比例。歧义位置不计入监督。无组时不记录组质量。
- `score` 按组平均，`weight` 按组成员平均。`train/b2_residual_ratio` 为写回增量与预测前景特征的范数比。结合覆盖率和分组数量判断分支是否实际生效。

## 一次训练后的判断方法

先对齐第 160 轮验证集四类严格 3D AP_R40。历史基线的 road_vehicle、person、buffer_stop、train 分别为 40.6001、86.3504、92.5000、57.4996。再用同一份 B2 权重进行四次推理，观察各路对相邻行人召回的贡献。

```bash
bash tools/eval_voxelnext_b2_pointgroup.sh
```

四组结果在 `eval/epoch_160/val/{both,original,shifted,disabled}/`。单路模式只限制分组选用哪套坐标，评分描述仍包含 P 和 Q。关闭 B2 时保留受辅助监督和残差训练影响的主干权重。这些对照只能诊断推理时的写回贡献，不能替代独立重训消融。

脚本在四次推理后调用 `tools/analyze_voxelnext_b2_pointgroup.py`，也可以单独给该程序传入一个或多个本地 `result.pkl`。按帧对齐预测，保留检测范围内的真值，使用保存的后处理结果，按 3D IoU > 0.5 做一对一最大匹配。按最近其他行人的水平中心距离分为密集（≤1.6 m）、中间（>1.6 且 ≤3.2 m）、孤立（>3.2 m，含单人帧）。历史基线分别召回 863/1024、737/766、617/675。这是补充诊断，和官方 AP 的统计方式不同。
