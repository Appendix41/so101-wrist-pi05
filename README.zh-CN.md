# SO-101 单腕相机抓放

**一台腕部相机、一对 SO-101 主从臂、51 条人工示范。** 我用主臂遥操作从臂，演示如何把一个小物体拾起并放进容器，再用这批数据微调原版 π0.5。视觉语言模型（VLM）全部冻结，只更新动作部分。

[English](README.md) · [Hugging Face 公开数据集](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) · [遥操采集](docs/RECORDING.md) · [训练复现](docs/TRAINING.md) · [数据发布说明](docs/DATASET.md) · [真机演示](#真机演示)

![左图为每条遥操示范的时长，右图为十个检查点的离线验证损失](docs/assets/run.png)

| 采集规模 | 策略一次看什么 | 策略一次学什么 |
| :--- | :--- | :--- |
| 51 条 · 26,261 帧 · 30 fps | 1 张腕部 RGB 图、6 个关节实测位置、任务文字 | 未来 50 步的 6 轴关节目标，约 1.67 秒 |

## 数据集

完整的 LeRobot v3.0 数据集已[公开发布到 Hugging Face](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full)，包含 51 条人工示范、26,261 帧腕部相机视频和关节轨迹。实验中第 `0–44` 条用于训练，第 `45–50` 条留作验证。微调后的模型权重尚未发布。

## 真机演示

<!-- REAL-ROBOT-DEMO: replace the note below with the reviewed policy video. -->
> **视频待补。** 这里预留给训练后策略自主控制从臂的实机视频。训练集里的腕部录像是人工示范，不能拿来当作策略成功的证据。

## 从遥操到训练

1. **采集。** [网页采集台](station/) 将目标 60 Hz 的控制循环与相机、写盘分开。每条演示都能保存、丢弃或事后删除。状态是从臂读回的关节位置，动作是实际发给从臂的目标位置。
2. **划分。** `#0–44` 训练，共 23,492 帧；`#45–50` 验证，共 2,769 帧。按整条示范切分，只用训练集计算归一化统计。每次验证在 6 条留出轨迹上各取相同的 64 个位置。
3. **微调。** 起点是 [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base)。用 flow matching 训练动作 Transformer、动作输入输出投影和时间 MLP，共 **430,098,464** 个参数，不用 LoRA。[首步审计](results/freeze-audit.json)确认 208 个动作张量都有梯度，VLM 梯度张量为零。

| 更新步数 | Batch | 优化器 | 学习率 | 精度 |
| ---: | ---: | :--- | :--- | :--- |
| 5,000 | 8 | AdamW | 预热 500 步，峰值 `2.5e-5`，最终 `2.5e-6` | FP32 权重，BF16 计算 |

**离线结果：**第 500 步的验证损失是 **0.0678**，第 5,000 步是 **0.0470**。[十个验证点](results/validation.csv)来自同一次训练，并非十次独立实验。采集时物体位于容器右侧；此结果不代表换侧、换物体后的表现，也不代表真机成功率。

## 使用入口

按[环境说明](docs/TRAINING.md#environment)安装后，先用 `python station/preview_catalog.py 8879` 浏览示例采集台；浏览器打开 `http://127.0.0.1:8879`。预览使用两条临时生成的示例，不会连接真机。

| 目的 | 指南 |
| :--- | :--- |
| 用自己的主从臂采集 | [标定路径、跟随、录制与删除](docs/RECORDING.md) |
| 用自己的数据训练 | [CPU 预检、权重准备和单卡训练](docs/TRAINING.md) |
| 获取公开数据或发布其他数据副本 | [Hugging Face 完整数据集](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) · [数据发布说明](docs/DATASET.md) |

仓库包含采集器、训练代码、汇总指标和数据发布工具；**不包含原始录像或微调权重**。

### 上游项目

[LeRobot](https://github.com/huggingface/lerobot) 提供数据格式和策略实现；[openpi](https://github.com/Physical-Intelligence/openpi) 是 π 系列模型的上游项目；[SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) 提供机械臂硬件资料。采集台图标：[Lucide](third_party/LUCIDE-LICENSE)。
