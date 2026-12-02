# SO-101 单腕相机抓放

SO-101 通过一台腕部相机定位物体、抓取并放入容器。用主从臂遥操采集 51 条示范，冻结 π0.5 的视觉语言模型，只微调动作专家。

[English](README.md) · [Hugging Face 公开数据集](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) · [遥操采集](docs/RECORDING.md) · [训练复现](docs/TRAINING.md)

## 真机演示

| 真机 · 01 | 真机 · 02 | 真机 · 03 |
| :---: | :---: | :---: |
| [![第一段真机抓放](media/loops/rollout-01.webp)](media/clips/rollout-01.mp4) | [![第二段真机抓放，夹爪近景](media/loops/rollout-02.webp)](media/clips/rollout-02.mp4) | [![第三段真机抓放，工作台俯视](media/loops/rollout-03.webp)](media/clips/rollout-03.mp4) |
| **真机 · 04** | **真机 · 05** | **网页监控 · 腕部视角** |
| [![第四段真机抓放](media/loops/rollout-04.webp)](media/clips/rollout-04.mp4) | [![第五段真机抓放，物体落入容器](media/loops/rollout-05.webp)](media/clips/rollout-05.mp4) | [![模型运行时监控网页上的腕部画面](media/loops/policy-monitor.webp)](media/clips/policy-monitor.mp4) |

*循环预览为 2 倍速 · [完整原速视频](media/README.md)*

## 遥操作演示

<p align="center"><a href="media/clips/teleoperation.mp4"><img src="media/loops/teleoperation.webp" width="480" alt="主臂遥操从臂抓取"></a></p>

## 界面截图

### 模型操控台

<p align="center"><a href="media/screens/policy-console.png"><img src="media/screens/policy-console.png" width="800" alt="模型操控台"></a></p>

### 腕部相机采集台 · [启动说明](docs/RECORDING.md)

<p align="center"><a href="media/screens/teleop-recorder.png"><img src="media/screens/teleop-recorder.png" width="800" alt="腕部相机遥操采集台"></a></p>

### 已录数据

<p align="center"><a href="media/screens/episode-library.png"><img src="media/screens/episode-library.png" width="800" alt="已录数据列表"></a></p>

## 数据与训练

| 数据 | 实验配置 |
| :--- | :--- |
| [51 条示范 · 26,261 帧](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) | 第 `0–44` 条训练，第 `45–50` 条验证 |
| 腕部 RGB · 640 × 480 · 30 fps | 输入六轴关节位置，预测未来 50 步的六轴目标 |
| [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) | 只微调动作专家 · 5,000 步 · batch 8 |

[数据读取](docs/DATASET.md) · [训练曲线](docs/assets/run.png) · [验证损失](results/validation.csv) · [冻结参数核验](results/freeze-audit.json)

上游：[LeRobot](https://github.com/huggingface/lerobot) · [π0.5](https://github.com/Physical-Intelligence/openpi) · [SO-101 硬件](https://github.com/TheRobotStudio/SO-ARM100) · [Lucide 图标](third_party/LUCIDE-LICENSE)
