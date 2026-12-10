# Full-length recordings · 完整原速视频

| View / 视角 | MP4 | Length |
| :--- | :--- | ---: |
| Web monitor / 网页监控 | [Wrist camera](clips/policy-monitor.mp4) | 0:45 |
| Robot / 真机 | [01](clips/rollout-01.mp4) | 0:43 |
| Robot / 真机 | [02](clips/rollout-02.mp4) | 0:20 |
| Robot / 真机 | [03](clips/rollout-03.mp4) | 0:19 |
| Robot / 真机 | [04](clips/rollout-04.mp4) | 0:21 |
| Robot / 真机 | [05](clips/rollout-05.mp4) | 0:17 |
| Teleoperation / 主从臂遥操 | [Leader → follower](clips/teleoperation.mp4) | 0:20 |

[Policy console / 模型监控台](screens/policy-console.png) · [Recorder / 遥操采集台](screens/teleop-recorder.png) · [Episode library / 已录数据](screens/episode-library.png)

## V2 · RL Token

5 条腕相机回放的样本编号与公开数据集一致。画面中的 `RL Token` 表示 Actor 接管，`π0.5 · Resumed` 表示切回原策略，旁边显示操作者确认的抓取结果。

Each wrist-camera replay shows which policy is in control and the operator-reviewed grasp result. The trial IDs match the [evaluation index](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/blob/main/v2/rl_token/evaluation/trials.csv).

| 完整回放 / MP4 | 抓取结果 / Result | 交接平滑 / Smoothing |
| :--- | :--- | :--- |
| [Trial 01](clips/rl-token-01.mp4) | 成功 / Success | 关 / Off |
| [Trial 02](clips/rl-token-02.mp4) | 成功 / Success | 关 / Off |
| [Trial 03](clips/rl-token-03.mp4) | 成功 / Success | 关 / Off |
| [Trial 04](clips/rl-token-04.mp4) | 成功 / Success | 开 / On |
| [Trial 05](clips/rl-token-05.mp4) | **失败 / Failure** | 开 / On |
