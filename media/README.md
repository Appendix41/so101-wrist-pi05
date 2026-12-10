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

5 条回放均来自 2026 年 12 月 9 日的腕相机记录，编号与公开数据集一致。视频按采样时间戳播放，相邻采样之间保持上一帧。下表的秒数从每条视频开头算起。`RL Token` 表示 Actor 接管，`π0.5 · Resumed` 表示控制已交回原策略，旁边显示操作者确认的本次抓取结果。

All five replays follow the recorded wrist-snapshot timing, holding the last image between samples. Times below are seconds from the start of each video. The trial IDs and operator-reviewed results match the [evaluation index](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/blob/main/v2/rl_token/evaluation/trials.csv).

| 完整回放 / MP4 | 开录 / Local time | 抓取结果 / Result | 时长 / Length | 接管 / Actor starts | 切回 / π0.5 resumes | 交接平滑 / Smoothing |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| [Trial 01](clips/rl-token-01.mp4) | 21:21:49 | 成功 / Success | 18.8 s | 8.2 s · #200 | 10.7 s · #246 | 关 / Off |
| [Trial 02](clips/rl-token-02.mp4) | 21:31:34 | 成功 / Success | 21.6 s | 8.3 s · #206 | 11.3 s · #250 | 关 / Off |
| [Trial 03](clips/rl-token-03.mp4) | 21:33:56 | 成功 / Success | 18.7 s | 7.8 s · #198 | 10.2 s · #230 | 关 / Off |
| [Trial 04](clips/rl-token-04.mp4) | 21:37:01 | 成功 / Success | 20.0 s | 8.8 s · #220 | 11.0 s · #250 | 开 / On |
| [Trial 05](clips/rl-token-05.mp4) | 21:38:30 | **失败 / Failure** | 18.2 s | 8.1 s · #200 | 9.5 s · #222 | 开 / On |
