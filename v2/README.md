# V2 · Upright candy grasps

The SO-101 approaches with the V1 fine-tuned π0.5. At final alignment, the operator switches to a ten-step actor conditioned on a learned RL token. After the first lift the operator can return control to π0.5 to finish placement. The grasp comparison used a 30 Hz control loop with RTC off. [中文概览](../README.zh-CN.md#v2--rl-token-与实时动作分块rtc) · [Published trial groups](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/tree/main/v2)

## Start with the scored replay

The Stage 2 replay already contains frozen visual tokens, measured states, reference chunks, executed actions, next observations, masks and rewards. To fit the actor and critic from this point, use the Python 3.12 environment from the V1 recipe and the pinned RL Token source tree. Run from the root of this repository. [V1 environment](../docs/TRAINING.md) · [RL Token upstream](https://github.com/Zhengsw03/RL-Token-Pi05-open/tree/e3c1f4517108fdff66d93b68bae3a16fc1cd5dd3)

```bash
export V2_WORK="$PWD/.local/candy-v2"
mkdir -p "$V2_WORK"
export RLT="$V2_WORK/RL-Token-Pi05-open"
git clone https://github.com/Zhengsw03/RL-Token-Pi05-open.git "$RLT"
git -C "$RLT" checkout e3c1f4517108fdff66d93b68bae3a16fc1cd5dd3
export PYTHONPATH="$RLT/lerobot/src:$RLT${PYTHONPATH:+:$PYTHONPATH}"
hf download Appendix41/so101-wrist-teleop-full --repo-type dataset --revision v2 \
  --include 'v2/rl_token/warmup/*/transitions.npz' --local-dir "$V2_WORK/data"
python v2/train_stage2.py --replay "$V2_WORK/data/v2/rl_token/warmup" \
  --output "$V2_WORK/actor-critic.pt" --device cuda
```

The output contains `actor_state_dict`, `critic_state_dict` and held-out metrics. Use `--device cpu` for a CPU run. The following sections describe how the original experiment produced the inputs and how to inspect the actor’s output.

## 1. Freeze π0.5 and train the visual token

Start with the complete wrist-only SFT checkpoint, its processors and training-split quantiles. The 51 demonstrations supply wrist images for representation learning. Episodes `0–44` provide 23,492 training frames and episodes `45–50` provide 2,769 held-out frames. Cache image-only, post-transformer features. Each frame contributes 256 features of width 2,048. An encoder produces a single token and a causal decoder learns to reconstruct the valid visual features. [SFT checkpoint recipe](../docs/TRAINING.md)

Set `SO101_RUN` to the completed V1 run, `DATASET_ROOT` to the original 51-episode LeRobot snapshot and `PI05_TOKENIZER` to its local tokenizer. The following commands use the environment above.

```bash
export PI05_SFT="$SO101_RUN/training/checkpoints/005000/pretrained_model"
for episodes in 0-44 45-50; do
  python "$RLT/scripts/precompute_pi05_embeddings.py" \
    --pi05_path "$PI05_SFT" --tokenizer_path "$PI05_TOKENIZER" \
    --dataset_repo_id "$DATASET_ROOT" --shard_episodes "$episodes" \
    --camera_map '{"observation.images.wrist":"observation.images.wrist"}' \
    --output_dir "$V2_WORK/embeddings-$episodes"
done
python "$RLT/scripts/train_rlt_stage1_pi05.py" \
  --precomputed_path "$V2_WORK/embeddings-0-44" --output_dir "$V2_WORK/stage1" \
  --steps 2000 --batch_size 16 --lr 1e-4 --warmup_steps 200 --num_workers 2 \
  --save_every 500 --log_every 25 --device cuda --gpus 0 --use_amp
```

Held-out reconstruction MSE was `0.4703` at step 500 and `0.3990` at step 2,000. At step 2,000, swapping in a token from another held-out episode gave `0.4235`. A static per-position mean fitted on training frames gave `0.4344`. These numbers measure error in the visual features. [Stage 1 held-out results](results/stage1-holdout.json)

## 2. Score a grasp and build the replay

Let frozen π0.5 execute an upright-candy trial. In the recorded wrist view, mark the beginning of final alignment and the first frame that resolves the lift. A trial earns `1` when the gripper first closes on the middle third along the candy’s length and holds the lift for about one second. An end grasp, empty closure or slip earns `0`. There is no corrective teleoperation in this replay. Only the marked interval contributes samples, even when an archive includes later placement footage.

| Whole-trial split | Middle and held | Reward 0 | Transitions |
| :--- | ---: | ---: | ---: |
| 18 train | 7 | 11 | 665 |
| 5 validation | 2 | 3 | 195 |

At 30 Hz the recorder captures wrist RGB and measured joints every two control steps plus the endpoint. Replay windows start on stride-two boundaries, span up to ten executed commands and stay inside the marked interval. The archive contains the policy reference and the actual commands sent. Encoder ticks are converted back to joint units with the recording calibration, then normalized with V1 training quantiles. `valid_mask` selects executed steps in each window. The terminal reward is applied only at the final valid step of a terminal window. [Replay downloads and field definitions](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full)

## 3. Fit the actor and twin critic offline

The actor takes the frozen 2,048-dimensional token, six measured joint positions and a normalized `10 × 6` π0.5 reference. It predicts a full `10 × 6` action chunk. The twin critic fits discounted masked rewards plus the target-network value for nonterminal windows. The actor minimizes `10 × BC − min(Q1, Q2)`, where BC is masked mean-squared deviation from the reference. Half of the sampled actor inputs have the reference zeroed while the original reference remains the BC target.

| Setting | Recorded run |
| :--- | :--- |
| Replay | Uniform sampling with replacement, batch 64, seed 42 |
| Optimization | Adam at `3e-4` for both networks, discount `0.99` |
| Updates | 1,000 critic, 500 actor, Polyak coefficient `0.005` |
| Held-out actor-to-reference RMSE | `0.6481` before training, `0.1561` after training |

During packaging, training on the published NPZ arrays reproduced every tensor of the recorded actor and critic on the original GPU environment. Offline RMSE measures deviation from the reference actions. The independent hardware score counts first middle grasps held. [Offline trainer](train_stage2.py) · [Stage 2 validation](results/stage2-validation.json) · [Hardware score counts](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/blob/v2/v2/results.csv)

## 4. Inspect one handover

The operator requests the actor for final alignment and returns control after the lift. The runner switches on a two-step boundary. The actor uses the current wrist frame, the measured joints and the unconsumed portion of the base reference. It executes the deterministic actor mean, using up to ten targets at a time and refreshing the reference when its 50 steps are consumed. Optional smoothing in either direction starts from the last command sent and releases on the first tick that reaches the new policy target. Per-chunk records separate model targets from encoder commands actually sent.

To recompute the first actor plan of a preserved trial on GPU, use the paired SFT and Stage 1 checkpoints, the V1 training statistics and the actor trained above. The example prints the first decoded target and the largest absolute difference from the stored model plan. The five archived handovers contain switch timing and wrist frames. The operator marked trials 01–04 as successes and trial 05 as a failure. The evaluation index stores these reviews as binary rewards. [Recorded handovers](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/tree/main/v2/rl_token/evaluation)

```bash
hf download Appendix41/so101-wrist-teleop-full v2/rl_token/evaluation/trials.tar.gz \
  --repo-type dataset --revision v2 --local-dir "$V2_WORK/data"
mkdir -p "$V2_WORK/rollouts"
tar -xzf "$V2_WORK/data/v2/rl_token/evaluation/trials.tar.gz" -C "$V2_WORK/rollouts"
python v2/replay_actor.py --pi05 "$PI05_SFT" --stats "$SO101_RUN/train-stats.json" \
  --encoder "$V2_WORK/stage1/checkpoint_step2000.pt" --actor "$V2_WORK/actor-critic.pt" \
  --trial "$V2_WORK/rollouts/trial-004"
```

## Guided RTC on the base policy

RTC runs with the base π0.5 policy independently of the grasp actor. In a caller-paced 30 Hz loop, `rtc_targets` yields one decoded target at a time. After sending a target, the control loop requests the next one. The scheduler starts background inference when the remaining queue reaches `max(30, estimated delay + 5)` steps, capped at 49. It estimates delay from the longest inference observed so far. The worker passes the unexecuted **model-normalized** prefix, the delay estimate and `execution_horizon=40` to π0.5. On return the scheduler skips the number of commands actually executed during inference. If inference outlasts the queue, the loop waits for the replacement. [RTC predictor and queue implementation](rtc.py)

```python
from contextlib import closing
from v2.rtc import make_predictor, rtc_targets

predict = make_predictor(pi05_model, preprocessor, postprocessor)
with closing(rtc_targets(observe, predict)) as targets:
    for _ in control_ticks():  # Station supplies one tick at 30 Hz.
        send_calibrated_target(next(targets))
```

`observe()` supplies a fresh `observation.state` of shape `[6]`, `observation.images.wrist` of shape `[3, 480, 640]` as RGB floats in `[0, 1]`, and `task`. The decoded output uses the checkpoint’s six joint units. The station supplies the calibrated transport and stop control. In the December 3 hardware trace, chunk 2 received a 30-step prefix and an estimated delay of 11 steps. The robot actually executed 15 commands during the prediction, so the scheduler resumed at zero-based index 15. [Recorded RTC timings](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full/blob/v2/v2/rtc/chunks.csv)
