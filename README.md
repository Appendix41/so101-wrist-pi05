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

<p align="center"><a href="media/screens/policy-console.png"><img src="media/screens/policy-console.png" width="800" alt="SO-101 policy console with the wrist-camera view and handover buttons on the left, and policy and run-mode controls on the right"></a></p>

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

## V2 · RL Token and Real-Time Chunking (RTC)

The fine-tuned π0.5 can lift an upright candy even when the gripper closes near one end. We kept π0.5 for approach and placement and handed the final alignment, closure and first lift to an RL Token actor. A trial scores **1 when the first grasp lands in the middle third of the candy’s long axis and holds it up for about one second**.

| Upright candy · RTC off | First middle grasp held | Rate | Evidence |
| :--- | ---: | ---: | :--- |
| Fine-tuned π0.5 baseline | 11 / 17 | 64.7% | Individual labels. The other six grasps held the candy by an end. |
| π0.5 + RL Token | 15 / 17 | 88.2% | Operator-reported hardware total. The five replays below also have individual operator reviews. |

Across 17 attempts per policy, the actor achieved **four more first middle grasps, a gain of 23.5 percentage points**. Scoring ends at the first lift attempt, before placement in the container.

### RL Token handover replays

The operator reviewed all five wrist-camera replays and marked the first four grasps successful and the fifth unsuccessful. Each preview spans the switch to RL Token and the return to π0.5. Click a preview for the full trial.

| Trial 01 · Success | Trial 02 · Success | Trial 03 · Success |
| :---: | :---: | :---: |
| [![Trial 01, RL Token handover, success](media/loops/rl-token-01.webp)](media/clips/rl-token-01.mp4) | [![Trial 02, RL Token handover, success](media/loops/rl-token-02.webp)](media/clips/rl-token-02.mp4) | [![Trial 03, RL Token handover, success](media/loops/rl-token-03.webp)](media/clips/rl-token-03.mp4) |

| Trial 04 · Success | Trial 05 · Failure |
| :---: | :---: |
| [![Trial 04, RL Token handover, success](media/loops/rl-token-04.webp)](media/clips/rl-token-04.mp4) | [![Trial 05, RL Token handover, failure](media/loops/rl-token-05.webp)](media/clips/rl-token-05.mp4) |

[Watch all five full replays](media/README.md#v2--rl-token)

### Training the RL Token

1. **Start from the V1 checkpoint.** Freeze the vision-language model and action expert from step 5,000 of the π0.5 fine-tune.
2. **Learn a visual representation from the original demonstrations.** Use episodes `0–44` to compress 256 wrist-image features per frame into one 2,048-dimensional RL token and reconstruct the features. On episodes `45–50`, reconstruction MSE fell from `0.4703` at step 500 to `0.3990` at step 2,000.
3. **Learn grasp actions from new scored trials.** Let frozen π0.5 run 23 grasps and mark final alignment through the first lift. A middle grasp held earns `1`, and an end grasp, miss or slip earns `0`. Split by whole trial into 18 for training and five for validation, yielding 665 and 195 replay transitions. The actor takes the visual token, six measured joint positions and a ten-step π0.5 reference. Offline training used 1,000 twin-Q updates and 500 actor updates.

The 23 training and validation trials are archived separately from the 17 baseline evaluation trials. [Training commands, replay and validation results](v2/README.md) · [Dataset by purpose](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/tree/main/v2)

### Web console updates · Recording and labeling grasps

The console now has buttons to hand control to RL Token and return it to π0.5 once the grasp is stable. Optional handover smoothing starts from the last command sent and ends when the command matches the new policy’s target. [View the policy console](#policy-console)

The console saves each trial automatically. Operators can replay the wrist-camera frames, select the interval from final alignment through the first lift attempt, and label the first grip location and outcome. They can also revise a label or delete a trial. The screenshot shows the 23 grasps collected with frozen π0.5. Nine earned reward `1` and fourteen earned `0`.

<p align="center"><a href="media/screens/grasp-trial-labels.png"><img src="media/screens/grasp-trial-labels.png" width="900" alt="23 grasp trials showing candy orientation, first grip location, grasp outcome and reward"></a></p>

### Real-Time Chunking

The base π0.5 can also run with guided RTC. The arm streams a 50-step chunk at 30 Hz and normally starts the next prediction with 30 steps left. The model conditions on the remaining normalized actions and estimated delay. When the prediction arrives, the runner skips as many steps as the arm actually executed. One hardware handoff estimated 11 steps, executed 15, and started the new chunk at step 16. RTC was off for the grasp comparison. [RTC implementation](v2/rtc.py) · [Hardware chunk timings](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/blob/v2/v2/rtc/chunks.csv)
