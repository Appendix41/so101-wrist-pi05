#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-train}
case "$mode" in
  train|--check-data|resume) ;;
  *) printf 'Usage: DATASET_ROOT=... bash training/run.sh [--check-data|train|resume]\n' >&2; exit 2 ;;
esac
export DATASET_ROOT="${DATASET_ROOT:?Set DATASET_ROOT to a finalized LeRobot v3 dataset.}"
[[ -f "$DATASET_ROOT/meta/info.json" ]] || { printf 'Missing dataset metadata\n' >&2; exit 1; }
export SO101_RUN="${SO101_RUN:-$repo/.local/$([[ $mode == --check-data ]] && echo preflight || echo fit)}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
py=${PYTHON:-python}
if [[ $mode == --check-data ]]; then
  [[ ! -e "$SO101_RUN/training" ]] || { printf 'Use a separate preflight directory\n' >&2; exit 1; }
  mkdir -p -- "$SO101_RUN"
  exec "$py" "$repo/training/train.py" --check-data
fi
: "${PI05_BASE:?Set PI05_BASE to the pinned local model directory.}"
: "${PI05_TOKENIZER:?Set PI05_TOKENIZER to the pinned tokenizer directory.}"
[[ -f "$PI05_BASE/model.safetensors" && -f "$PI05_TOKENIZER/tokenizer.json" ]] || {
  printf 'Missing model or tokenizer files; see docs/TRAINING.md\n' >&2; exit 1; }
if [[ $mode == resume ]]; then
  ckpt="$SO101_RUN/training/checkpoints/last/pretrained_model/train_config.json"
  [[ -f "$ckpt" ]] || { printf 'No complete checkpoint to resume\n' >&2; exit 1; }
  exec "$py" "$repo/training/train.py" --config_path="$ckpt" --resume=true
fi
mkdir -p -- "$(dirname -- "$SO101_RUN")"
mkdir -- "$SO101_RUN" || { printf 'Use a new SO101_RUN or use resume\n' >&2; exit 1; }
exec "$py" "$repo/training/train.py" \
  --dataset.repo_id=local/so101-teleop --dataset.root="$DATASET_ROOT" \
  --dataset.eval_split=0.10 --dataset.video_backend=pyav \
  --policy.path="$PI05_BASE" --policy.device=cuda --policy.train_expert_only=true \
  --policy.freeze_vision_encoder=true --policy.dtype=float32 --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false --policy.scheduler_warmup_steps=500 --policy.scheduler_decay_steps=5000 \
  --accelerator.mixed_precision=bf16 --batch_size=8 --num_workers=0 \
  --steps=5000 --eval_steps=500 --save_freq=500 --max_eval_samples=0 --log_freq=10 \
  --env_eval_freq=0 --seed=101 --wandb.enable=false --save_checkpoint_to_hub=false \
  --job_name=so101_wrist_pi05 --output_dir="$SO101_RUN/training"
