# SO-101 Wrist Policy

A single wrist camera guides an SO-101 through pick-and-place. The π0.5 action expert is fine-tuned on 51 leader–follower demonstrations; the vision-language model stays frozen.

[简体中文](README.zh-CN.md) · [Dataset on Hugging Face](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) · [Recording setup](docs/RECORDING.md) · [Training recipe](docs/TRAINING.md)

## Hardware demo

| Robot · 01 | Robot · 02 | Robot · 03 |
| :---: | :---: | :---: |
| [![SO-101 picking and placing an object, first recording](media/loops/rollout-01.webp)](media/clips/rollout-01.mp4) | [![Second recording, close view of the gripper](media/loops/rollout-02.webp)](media/clips/rollout-02.mp4) | [![Third recording, view over the workbench](media/loops/rollout-03.webp)](media/clips/rollout-03.mp4) |
| **Robot · 04** | **Robot · 05** | **Wrist camera · Web monitor** |
| [![Fourth recording of the arm grasping and placing](media/loops/rollout-04.webp)](media/clips/rollout-04.mp4) | [![Fifth recording of the arm moving the object into the container](media/loops/rollout-05.webp)](media/clips/rollout-05.mp4) | [![Wrist-camera feed during policy execution on the web monitor](media/loops/policy-monitor.webp)](media/clips/policy-monitor.mp4) |

*Previews at 2× · [Full-length, real-time videos](media/README.md)*

## Teleoperation Demo

<p align="center"><a href="media/clips/teleoperation.mp4"><img src="media/loops/teleoperation.webp" width="480" alt="Leader arm teleoperating the follower"></a></p>

## Interface Screenshots

### Policy Console

<p align="center"><a href="media/screens/policy-console.png"><img src="media/screens/policy-console.png" width="800" alt="Policy console"></a></p>

### Wrist-Camera Recorder · [Startup guide](docs/RECORDING.md)

<p align="center"><a href="media/screens/teleop-recorder.png"><img src="media/screens/teleop-recorder.png" width="800" alt="Wrist-camera teleoperation recorder"></a></p>

### Recorded Episodes

<p align="center"><a href="media/screens/episode-library.png"><img src="media/screens/episode-library.png" width="800" alt="Recorded episode list"></a></p>

## Data and training

| Dataset | Experiment |
| :--- | :--- |
| [51 episodes · 26,261 frames](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) | Episodes `0–44` train; `45–50` validation |
| Wrist RGB · 640 × 480 · 30 fps | Six joint positions → 50 six-joint targets |
| [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) | Action expert only · 5,000 steps · batch 8 |

[Load the dataset](docs/DATASET.md) · [Training curve](docs/assets/run.png) · [Validation loss](results/validation.csv) · [Freeze audit](results/freeze-audit.json)

Built with [LeRobot](https://github.com/huggingface/lerobot), [π0.5](https://github.com/Physical-Intelligence/openpi) and [SO-101 hardware](https://github.com/TheRobotStudio/SO-ARM100). Interface icons: [Lucide](third_party/LUCIDE-LICENSE).
