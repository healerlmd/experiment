# C2 双分辨率检测实验

本次只做一次从头训练，主要比较 OSDaR23 验证集第 160 轮的四类 3D AP_R40 算术平均。原基线为 `voxelnext_maxpool_classwise_x1536/iou_maxpool_160ep`，保存的评估记录为 `eval/eval_all_default/all_epochs/log_eval_20261224-204932.txt`。按 road_vehicle、person、buffer_stop、train 顺序，IoU 阈值分别为 0.7、0.5、0.7、0.7，AP 分别为 40.6001、86.3504、92.5000、57.4996，平均 69.2375。基线日志未固定种子，本次固定为 666。

## 与作者代码的对应关系

参考 HigherHRNet 论文第 3.3–3.5 节和作者仓库 HRNet/HigherHRNet-Human-Pose-Estimation 的提交 `aa23881492ff511185acf756a2e14725cc4ab4d7`（MIT），采用 W32-512 配置的阶段数和残差块数。本地使用 PyTorch 和已有 spconv 独立实现。

- 对照 `lib/models/pose_higher_hrnet.py` 的 CAT_OUTPUT，将步长 8 的 128 通道特征与 4 通道原始分类输出拼接，不截断梯度。使用 4×4、步长 2、padding 1 的稀疏转置卷积、BN 和 ReLU，输出 128 通道。与按高度求和并线性投影、BN 归一化的 C3 按坐标相加，取活跃坐标并集，再做四个稀疏残差块。新特征分支卷积和投影权重按标准差 0.001 初始化，两个预测头沿用本地初始化。
- 对照 `lib/core/loss.py` 和 `lib/core/trainer.py` 的分级监督。两个头按各自步长生成中心标签和框偏移。高斯半径统一用基线步长 8 计算，使同一目标在两层的网格宽度相同。将姿态任务的 MSE 和关联标签替换为本地分类、框回归、IoU 和 DIoU 损失，两个头等权相加。没有仅针对小目标的筛选或加权。
- 对照 `lib/core/inference.py` 的双线性上采样和平均。使用 sigmoid 后的概率及有效掩码，按有效权重重新归一化，无低分辨率支撑时保留步长 4 的分数。只有四类概率和一个掩码平面转为密集表示。两个分支各取最多 500 个候选，分别以自己的步长解码，IoU 质量限制在 [0, 1]。按场景、类别在物理中心坐标中联合做局部极大值筛选，沿用基线网格和窗口，同分时优先细分支，每帧最多输出 500 框。

## 复查与启动

从仓库根目录检查参数或运行一次性功能测试。测试使用临时模型，完整 checkpoint 只在内存中序列化。


```bash
bash tools/train_voxelnext_c2_higherhrnet.sh --check
(cd tools && OMP_NUM_THREADS=1 C2_REAL_BATCH=1 /root/miniconda3/envs/voxelnext/bin/python -m unittest -v test_voxelnext_c2_higherhrnet)
```

正式训练由用户运行 `bash tools/train_voxelnext_c2_higherhrnet.sh`。单卡 batch 4、160 轮、4 workers、FP32、Adam OneCycle，峰值学习率 0.003。独立输出到 `output/osdar23_models/voxelnext_c2_higherhrnet/dual_160ep_bs4/`。每轮保存，滚动保留最近 14 轮，训练正常结束后自动评估第 147–160 轮。启动时要求输出盘至少有 3,034 MiB 可用空间，已为可能生成的 `latest_model.pth` 和 1 GiB 余量预留空间。已有权重时启动器拒绝自动续训。最终以第 160 轮对齐基线，其余轮次仅供观察稳定性。
