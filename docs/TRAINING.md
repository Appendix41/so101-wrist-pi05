# Reproduce the action-expert fine-tune

## Environment

The recorded run used Linux, Python 3.12, PyTorch `2.7.0+cu128`, torchvision `0.22.0+cu128`, Transformers `5.5.4` and [LeRobot at `4aaff99`](https://github.com/huggingface/lerobot/tree/4aaff99be4a1d81568c08c8f0296b41b40c99ec4). Use this commit: `training/train.py` wraps specific LeRobot trainer hooks to enforce the split, normalization and freeze audit.

Example setup on Linux with a CUDA 12.8-compatible NVIDIA driver:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Dataset checks and the recorder do not require a GPU. Training needs one BF16-capable GPU: peak **reported by the training loop** was about 19.0 GiB (not a guarantee of total VRAM required). Ten standalone checkpoints with optimizer state occupied **about 168 GiB** in this run, in addition to the base download. The recorded run completed; the release wrapper's CPU path was also checked against the original split, statistics and validation indices. No fresh 5,000-step run is implied by packaging these scripts.

## 1. Check the local dataset

```bash
export DATASET_ROOT=/absolute/path/to/your/finalized-dataset
bash training/run.sh --check-data
```

No weights, Hub access, robot or CUDA required. This reads a training sample, derives the split and checks the wrist image, joint order and `[50, 6]` action target. For the recorded experiment the output is:

```text
45 train / 6 held-out episodes; 23492 / 2769 frames; 384 validation positions
```

Use a read-only snapshot or a copy that is no longer being recorded into. Only the last 10% of **whole episodes per task** (rounded up) are held out. The small three-episode export is for inspecting the format, not for reproducing the reported result. For new data use multiple complete demonstrations per task, at least 64 frames per held-out episode and variation on all six axes.

## 2. Prepare the base and tokenizer once

Review the [base model card](https://huggingface.co/lerobot/pi05_base) and obtain access to the [PaliGemma tokenizer](https://huggingface.co/google/paligemma-3b-pt-224) with your own Hugging Face account. No checkpoint or tokenizer is redistributed here.

```bash
hf auth login
export PI05_BASE="$PWD/.local/models/pi05-base"
export PI05_TOKENIZER="$PWD/.local/models/tokenizer"
hf download lerobot/pi05_base --revision 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 --local-dir "$PI05_BASE"
hf download google/paligemma-3b-pt-224 tokenizer.json tokenizer_config.json \
  --revision 35e4f46485b4d07967e7e9935bc3786aad50687c --local-dir "$PI05_TOKENIZER"
```

If the two pinned directories are already cached, point the two variables to them and skip the downloads.

## 3. Train offline

```bash
export SO101_RUN="$PWD/.local/fit-01"  # A new directory, created by the script.
bash training/run.sh train
# After an interruption, with the same paths, data and environment:
# bash training/run.sh resume
```

The script never opens the robot or pushes checkpoints to the Hub. It adapts the base policy to a **single** wrist image and six state/action axes. State and action quantiles come from training episodes only. A sample starts at frame `t`; its target is the teleoperator's command sequence from `t` through `t+49` (endpoint-padded within each episode). The starting frames of a batch can belong to the same episode.

| Setting | Value |
| :--- | :--- |
| Trainable weights | Action expert transformer, action in/out projections, two time MLPs; no adapters |
| Frozen weights | Whole VLM and unused expert vocabulary head |
| Optimizer | AdamW, betas `(0.9, 0.95)`, weight decay `0.01`, grad norm clip `1.0` |
| Schedule | 500-step warmup, cosine decay `2.5e-5` to `2.5e-6` |
| Batch / steps / seed | 8 / 5,000 / 101; no gradient accumulation beyond one batch |
| Validation / save | Every 500 steps; 64 evenly spaced positions per held-out episode |
| Normalization | Per-axis state/action quantiles (`q01`, `q99`), no color augmentation |

Check `metrics.jsonl` for `freeze_audit` and `first_optimizer_update`. Each checkpoint is saved under `training/checkpoints/<step>/`; use the complete `pretrained_model/` including processors, tokenizer and normalization state, not just `model.safetensors`. Do not publish a whole run directory: its generated configs contain local paths and its training-state files are not inference weights.

For the recorded run see [validation losses](../results/validation.csv), [episode lengths](../results/episodes.csv) and the [first-update audit](../results/freeze-audit.json). To regenerate the figure, run `python scripts/plot_run.py` with Matplotlib installed. The curve measures held-out imitation loss; report completed/attempted real rollouts separately.
