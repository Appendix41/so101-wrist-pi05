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

<p align="center"><a href="media/screens/policy-console.png"><img src="media/screens/policy-console.png" width="800" alt="SO-101 模型操控台，左侧为腕相机画面和 RL Token 接管、切回按钮，右侧为策略和运行模式"></a></p>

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

## V2 · RL Token 与实时动作分块（RTC）

竖放糖果时，微调后的 π0.5 已经能抓稳，但有时会夹到头尾。我们保留原策略负责接近和放罐，只在最后对准、闭爪和首次提起时手动切给 RL Token。成功按**首次夹在糖果长轴的中间三分之一，提起后稳定约一秒**计分。

| 竖放糖果 · RTC 关闭 | 首次中段抓稳 | 成功率 | 记录来源 |
| :--- | ---: | ---: | :--- |
| π0.5 微调基线 | 11 / 17 | 64.7% | 逐条评分。另 6 次夹在端部，也都抓稳了 |
| π0.5 + RL Token | 15 / 17 | 88.2% | 操作者真机汇总。下方 5 条回放另有逐条复核结果 |

同样各试抓 17 次，RL Token **多 4 次首次中段抓稳，提升 23.5 个百分点**。评分到首次试提结束，放罐不计入这个指标。

### RL Token 接管回放

以下为TL-token的接管抓取效果。前 4 条成功，最后 1 条失败。每段预览都包含 RL Token 接管和切回 π0.5 的时刻，点开可看完整试抓。

| 样本 01 · 成功 | 样本 02 · 成功 | 样本 03 · 成功 |
| :---: | :---: | :---: |
| [![样本 01，RL Token 成功回放](media/loops/rl-token-01.webp)](media/clips/rl-token-01.mp4) | [![样本 02，RL Token 成功回放](media/loops/rl-token-02.webp)](media/clips/rl-token-02.mp4) | [![样本 03，RL Token 成功回放](media/loops/rl-token-03.webp)](media/clips/rl-token-03.mp4) |

| 样本 04 · 成功 | 样本 05 · 失败 |
| :---: | :---: |
| [![样本 04，RL Token 成功回放](media/loops/rl-token-04.webp)](media/clips/rl-token-04.mp4) | [![样本 05，RL Token 失败回放](media/loops/rl-token-05.webp)](media/clips/rl-token-05.mp4) |

[查看全部 5 条完整回放](media/README.md#v2--rl-token)

### RL Token 怎么训练

1. **沿用微调权重。** 从 V1 的 π0.5 第 5,000 步出发，冻结视觉语言模型和动作专家。
2. **用原遥操示范学视觉表示。** 第 `0–44` 条用于训练，把每帧的 256 个腕图特征压成一个 2,048 维 RL token，再重建原特征。第 `45–50` 条单独验证，重建 MSE 从第 500 步的 `0.4703` 降到第 2,000 步的 `0.3990`。
3. **用新标注的试抓学动作。** 让冻结的 π0.5 自主执行 23 次，标出最后对准到首次试提的片段。中段抓稳记 `1`，端部、抓空或滑落记 `0`。按整次试抓拆成 18 条训练、5 条验证，共 665 / 195 个回放样本。Actor 结合视觉 token、六轴实测位置和 π0.5 的 10 步参考动作输出关节目标，离线完成 1,000 次双 Q 更新和 500 次 Actor 更新。

训练用的 23 条试抓与基线评估的 17 条分别归档。[训练命令、回放与验证结果](v2/README.md) · [同一数据集中的分类目录](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/tree/main/v2)

### 网页更新 · 试抓采集与标注

模型操控台新增了「切换到 RL Token」和「抓稳了，切回 π0.5」两个按钮。勾选「仅交接时平滑」后，操控台从上一条已下发的指令开始过渡，下发指令与新策略的目标一致时就结束平滑。[查看模型操控台](#模型操控台)

网页自动保存试抓记录。打开「查看 / 修改」可以回看腕相机画面，选取最后对准到首次试提的片段，标记首次夹持位置和抓取结果，也可以从列表删除记录。下图是冻结的 π0.5 采集的 23 条试抓，其中 9 条奖励为 `1`，14 条为 `0`。

<p align="center"><a href="media/screens/grasp-trial-labels.png"><img src="media/screens/grasp-trial-labels.png" width="900" alt="23 条试抓记录，列出糖果摆位、首次夹持位置、抓取结果和奖励"></a></p>

### RTC 怎么接续动作

原 π0.5 也可以单独开启 guided RTC。机械臂按 30 Hz 执行当前 50 步动作块，通常在剩 30 步时后台预测下一块。模型用剩余的归一化动作和预计延迟做引导，返回时按实际经过的控制步数跳过前缀。一次真机接续预计延迟 11 步，实际执行了 15 步，新块从第 16 步开始。RL Token 试抓统一关闭 RTC。[RTC 实现](v2/rtc.py) · [真机动作块时间记录](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/blob/v2/v2/rtc/chunks.csv)
