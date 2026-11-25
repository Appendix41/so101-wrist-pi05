# SO-101 Wrist Policy

**One wrist camera, two SO-101 arms, 51 human demonstrations.** I used the leader arm to teach a follower to pick up a small object and place it in a container. Then I fine-tuned the action expert of π0.5 on those recordings, keeping the entire vision-language model frozen.

[简体中文](README.zh-CN.md) · [Public dataset on Hugging Face](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) · [Record](docs/RECORDING.md) · [Train](docs/TRAINING.md) · [Dataset guide](docs/DATASET.md) · [Hardware demo](#hardware-demo)

![Recorded episode durations and held-out validation loss across ten checkpoints](docs/assets/run.png)

| Recorded on hardware | Seen by the policy | Predicted per observation |
| :--- | :--- | :--- |
| 51 demonstrations · 26,261 frames · 30 fps | One wrist RGB frame, six measured joint positions, task text | 50 sets of six absolute joint targets, about 1.67 s |

## Dataset

The complete LeRobot v3.0 dataset is [publicly available on Hugging Face](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full): 51 human demonstrations, 26,261 frames, wrist-camera videos and joint trajectories. Episodes `0–44` are the training split used in the experiment; `45–50` are held out for validation. The fine-tuned model weights are not published.

## Hardware demo

<!-- REAL-ROBOT-DEMO: replace the note below with the reviewed policy video. -->
> **Video pending.** This space is reserved for an autonomous rollout on the physical follower arm. The recordings used for training are human teleoperation, not policy rollouts.

## How it was trained

1. **Collect.** A local [browser station](station/) separates the 60 Hz target control loop from wrist capture and episode writing. The operator can save, discard, review and delete demonstrations. The dataset stores measured follower state and the positions actually **commanded** to it.
2. **Split.** Entire episodes `0–44` were used for training (23,492 frames); `45–50` were held out (2,769). State and action normalization uses only the training episodes. Each validation pass samples 64 fixed positions per held-out episode.
3. **Fit.** Start from [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base). Train the action transformer, its input/output projections and time MLPs with flow matching. No LoRA. The first optimizer step saw gradients in all 208 action tensors and none in the VLM. [Freeze audit](results/freeze-audit.json)

| Steps | Batch | Optimizer | Learning rate | Precision |
| ---: | ---: | :--- | :--- | :--- |
| 5,000 | 8 | AdamW | 500-step warmup; `2.5e-5` peak, `2.5e-6` final | FP32 parameters, BF16 compute |

**Offline result:** validation loss was **0.0678** at step 500 and **0.0470** at step 5,000. The [ten checkpoints](results/validation.csv) are one run, not ten independent trials. Data was collected with the object on the right of the container. Performance in other layouts, on other objects, and the hardware success rate are not established here.

## Try it

After the [environment setup](docs/TRAINING.md#environment), preview the recorder using two generated test episodes:

```bash
python station/preview_catalog.py 8879
```

Open `http://127.0.0.1:8879`. This preview uses a temporary dataset and cannot connect to hardware. For your own experiment:

| Step | Entry point |
| :--- | :--- |
| Calibrated arms → real recordings | [Hardware setup and recording](docs/RECORDING.md) |
| Local dataset → CPU preflight → trained checkpoint | [Training and reproduction](docs/TRAINING.md) |
| Public dataset and publishing another export | [Open the dataset](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full) · [Export guide](docs/DATASET.md) |

This Git repository contains the recorder, training recipe, numerical results and export tools. The demonstrations and fine-tuned weights are **not bundled or published here**.

### Upstream

[Hugging Face LeRobot](https://github.com/huggingface/lerobot) provides the dataset and policy implementation. [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi) documents the π model family; [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) documents the SO-101 hardware. Recorder icons: [Lucide](third_party/LUCIDE-LICENSE).
