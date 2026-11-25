"""Single-GPU wrist-only fine-tune, with a CPU-only dataset preflight."""

import json
import logging
import math
import os
import shutil
import struct
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from torch.utils.data import Subset

from lerobot.policies.pi05 import PI05Policy
from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep
from lerobot.scripts import lerobot_train as native

RUN = Path(os.environ["SO101_RUN"]).resolve()
SNAP = Path(os.environ["DATASET_ROOT"]).resolve()
MODEL = Path(os.environ["PI05_BASE"]).resolve() if os.environ.get("PI05_BASE") else None
TOKENIZER = os.environ.get("PI05_TOKENIZER")
VLM = "model.paligemma_with_expert.paligemma."
EXPERT = "model.paligemma_with_expert.gemma_expert."
UNUSED = EXPERT + "lm_head.weight"
GROUPS = (EXPERT + "model.", "model.action_in_proj.", "model.action_out_proj.",
          "model.time_mlp_in.", "model.time_mlp_out.")
FEATURES = ("observation.state", "action")
native_datasets = native.make_train_eval_datasets
native_policy = native.make_policy
native_processors = native.make_pre_post_processors
native_loaders = native.make_dataloaders
native_update = native.update_policy
native_finalize = native.finalize_sharded_policy
stats = {}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def event(name, **values):
    row = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "event": name, **values}
    with (RUN / "metrics.jsonl").open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)
    logging.info("%s %s", name, json.dumps(values))


def datasets(cfg):
    check(Path(cfg.dataset.root).resolve() == SNAP, "Unexpected dataset root")
    check(cfg.policy.train_expert_only and cfg.peft is None and not cfg.policy.use_peft
          and not cfg.policy.push_to_hub and not cfg.save_checkpoint_to_hub, "Expert-only/offline required")
    from lerobot.utils.feature_utils import dataset_to_policy_features
    info = json.loads((SNAP / "meta/info.json").read_text())
    joints = [f"{n}.pos" for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
    check(info["robot_type"] == "so101_follower" and info["fps"] == 30 and info["codebase_version"] == "v3.0"
          and info["features"]["observation.images.wrist"]["shape"] == [480, 640, 3]
          and all(info["features"][k]["names"] == joints for k in FEATURES), "Wrong data schema or joint order")
    check(cfg.policy.empty_cameras == 0 and not cfg.policy.use_relative_actions, "Wrong input/action config")
    features = dataset_to_policy_features(info["features"])
    cfg.policy.input_features = {k: features[k] for k in ("observation.state", "observation.images.wrist")}
    cfg.policy.output_features = {"action": features["action"]}
    train, val = native_datasets(cfg)
    check(val is not None and train.episodes and val.episodes
          and not set(train.episodes).intersection(val.episodes)
          and sorted(train.episodes + val.episodes) == list(range(info["total_episodes"]))
          and train.num_frames + val.num_frames == info["total_frames"], "Incomplete or overlapping episode split")
    check(train.meta.camera_keys == ["observation.images.wrist"], "Unexpected cameras")
    # Compute exact per-axis quantiles; no camera stats needed (visual normalization is IDENTITY).
    tables = [pq.read_table(p, columns=["episode_index", *FEATURES])
              for p in sorted((SNAP / "data").rglob("*.parquet"))]
    for key in FEATURES:
        arrays = []
        for table in tables:
            ids = table["episode_index"].to_numpy()
            rows = np.flatnonzero(np.isin(ids, train.episodes))
            if rows.size:
                arrays.append(np.asarray(table[key].take(rows).to_pylist(), dtype=np.float64))
        a = np.concatenate(arrays)
        check(a.shape == (train.num_frames, 6) and np.isfinite(a).all(), f"Invalid train rows: {key}")
        s = {k: v.tolist() for k, v in {
            "min": a.min(0), "max": a.max(0), "mean": a.mean(0), "std": a.std(0),
            **{f"q{q:02d}": np.percentile(a, q, axis=0) for q in (1, 10, 50, 90, 99)},
        }.items()}
        check(np.all(np.asarray(s["q99"]) > s["q01"]), f"Degenerate quantile: {key}")
        stats[key] = {**s, "count": [len(a)]}
    for ds in (train, val):
        ds.meta.stats = stats
    (RUN / "train-stats.json").write_text(json.dumps(stats, indent=2))
    cfg.save_pretrained(RUN / "config")
    event("data_split", train_episodes=train.episodes, validation_episodes=val.episodes, train_frames=train.num_frames,
          validation_frames=val.num_frames, stats_from_training_only=True)
    return train, val


def validation_indices(val):
    ids = np.asarray(val.hf_dataset["episode_index"])
    indices = []
    for ep in val.episodes:
        rows = np.flatnonzero(ids == ep)
        check(len(rows) >= 64, f"Missing evaluation episode {ep}")
        indices.extend(rows[np.linspace(0, len(rows) - 1, 64, dtype=int)].tolist())
    (RUN / "eval-indices.json").write_text(json.dumps(indices))
    check(len(set(indices)) == 64 * len(val.episodes), "Invalid evaluation selection")
    return indices


def loaders(cfg, train, val, step, parallel_dims):
    check(cfg.max_eval_samples == 0, "Evaluation indices are already subsampled")
    indices = validation_indices(val)
    return native_loaders(cfg, train, Subset(val, indices), step, parallel_dims)


def policy(**kwargs):
    cfg = kwargs["cfg"]
    source = Path(cfg.pretrained_path).resolve()
    check(source == MODEL.resolve() or source.is_relative_to(RUN / "training" / "checkpoints"),
          f"Refusing unknown initial weights: {source}")
    check(cfg.dtype == "float32" and cfg.chunk_size == 50 and cfg.train_expert_only, "Unexpected policy")
    check(set(cfg.input_features) == {"observation.images.wrist", "observation.state"}
          and tuple(cfg.output_features["action"].shape) == (6,), "Wrong policy I/O")
    calls = []
    original = PI05Policy.load_state_dict

    def strict_load(model, state, strict=True, **kw):
        result = original(model, state, strict=True, **kw)
        check(strict and not result.missing_keys and not result.unexpected_keys, "Non-strict model load")
        calls.append(len(state))
        return result

    # Allocate directly on GPU instead of building a second 14 GB model on the shared host.
    with patch.object(PI05Policy, "load_state_dict", strict_load), torch.device("cuda"):
        p = native_policy(**kwargs)
    check(len(calls) == 1 and calls[0] == len(p.state_dict()), "Pretrained load failed or was skipped")
    p.get_parameter(UNUSED).requires_grad_(False)  # Not called by the continuous-action forward path.
    event("checkpoint_loaded", source=str(source), tensors=calls[0], missing=0, unexpected=0, strict=True)
    return p


def pack_frozen_heads(policy, parallel_dims):
    native_finalize(policy, parallel_dims)
    check(not parallel_dims.is_sharded and parallel_dims.dp_world_size == 1, "Single GPU run required")
    wrapper = policy.model.paligemma_with_expert
    head = wrapper.paligemma.lm_head.weight
    embed = wrapper.paligemma.model.language_model.embed_tokens.weight
    unused = wrapper.gemma_expert.lm_head.weight
    check(not any(p.requires_grad for p in (head, embed, unused)), "Expected frozen language heads")
    # The checkpoint explicitly ties these two tensors; the native loader populated two identical copies.
    with safe_open(MODEL / "model.safetensors", framework="pt", device="cpu") as f:
        alias = f.metadata() or {}
        check(alias.get("paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight")
              == "paligemma_with_expert.paligemma.lm_head.weight", "Missing explicit embedding alias")
        check(torch.equal(head.detach(), embed.detach()), "Frozen PaliGemma alias values differ")
        with torch.no_grad():
            head.data = embed.detach()
            unused.data = f.get_tensor(UNUSED.removeprefix("model."))
    def unused_head_called(*_):
        raise RuntimeError("Vocabulary logits are not part of this action objective")
    for module in (wrapper.paligemma.lm_head, wrapper.gemma_expert.lm_head):
        module.register_forward_pre_hook(unused_head_called)
    torch.cuda.empty_cache()
    event("compact_frozen_storage", tied_frozen_embedding=True, unused_expert_vocab_on_cpu=True,
          nominal_gpu_gib_released=(head.numel() + unused.numel()) * 4 / 2**30)


def processors(**kwargs):
    kwargs["preprocessor_overrides"]["tokenizer_processor"] = {"tokenizer_name": str(TOKENIZER)}
    pre, post = native_processors(**kwargs)
    for pipe, cls, keys in [(pre, NormalizerProcessorStep, FEATURES), (post, UnnormalizerProcessorStep, ("action",))]:
        normalizer, = (s for s in pipe.steps if isinstance(s, cls))
        state = normalizer.state_dict()
        for key in keys:
            for q in ("q01", "q99"):
                expected = torch.tensor(stats[key][q], dtype=torch.float32)
                check(torch.equal(state[f"{key}.{q}"], expected), f"Processor not using training stats: {key}.{q}")
    return pre, post


def save_model(self, directory):
    # The pinned checkpoint is all FP32. Copy its standalone safetensors container (including
    # its tied-embedding metadata), then replace only action tensors. Host staging is one tensor.
    src = MODEL / "model.safetensors"
    tmp = directory / "model.safetensors.part"
    with src.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    def disk_key(name):
        return name if name in header else name.removeprefix("model.")
    self.config._save_pretrained(directory)
    shutil.copyfile(src, tmp)
    check(tmp.stat().st_ino != src.stat().st_ino, "Would overwrite the source checkpoint")
    with tmp.open("r+b", buffering=0) as out:
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            meta = header[disk_key(name)]
            lo, hi = meta["data_offsets"]
            check(meta["dtype"] == "F32" and p.dtype == torch.float32
                  and list(p.shape) == meta["shape"] and hi - lo == p.numel() * 4, name)
            out.seek(8 + n + lo)
            p.detach().cpu().contiguous().numpy().tofile(out)
        os.fsync(out.fileno())
    with safe_open(tmp, framework="pt") as saved:
        for name in ("model.action_out_proj.weight", EXPERT + "model.layers.0.self_attn.q_proj.weight"):
            check(torch.equal(saved.get_tensor(disk_key(name)), self.get_parameter(name).detach().cpu()), name)
    tmp.replace(directory / "model.safetensors")


def optimizer(cfg, policy):
    params = dict(policy.named_parameters())
    allowed = {k: p for k, p in params.items() if k.startswith(GROUPS)}
    frozen = {k: p for k, p in params.items() if k.startswith(VLM)}
    check(frozen and set(allowed) == {k for k, p in params.items() if p.requires_grad}, "Trainable mismatch")
    check(set(params) == set(allowed) | set(frozen) | {UNUSED}, "Unclassified parameters")
    counts = Counter()
    for name, p in allowed.items():
        group, = (g for g in GROUPS if name.startswith(g))
        counts[group.rstrip(".").split(".")[-1] if group != GROUPS[0] else "gemma_expert"] += p.numel()
    check(len(counts) == len(GROUPS), "Incomplete action path")
    opt = cfg.optimizer.build(list(allowed.values()))
    members = [id(p) for g in opt.param_groups for p in g["params"]]
    check(len(members) == len(allowed) and set(members) == {id(p) for p in allowed.values()}, "Optimizer mismatch")
    policy._save_pretrained = MethodType(save_model, policy)
    event("freeze_audit", trainable_by_module=dict(counts), trainable_parameters=sum(counts.values()),
          vlm_parameters=sum(p.numel() for p in frozen.values()), vlm_trainable=0, vlm_in_optimizer=0,
          unused_expert_lm_head_frozen=params[UNUSED].numel(), optimizer_tensors=len(members))

    probe = EXPERT + "model.layers.0.self_attn.q_proj.weight"
    before, versions = {}, {}

    def first_pre(opt, args, kw):
        check(all(p.grad is None for p in frozen.values()) and not policy.model.paligemma_with_expert.paligemma.training,
              "Frozen VLM received gradients or entered training mode")
        with_grad = {k for k, p in allowed.items() if p.grad is not None}
        check(with_grad == set(allowed), f"Missing expert gradients: {set(allowed) - with_grad}")
        grad = params[probe].grad.abs().max().item()
        check(math.isfinite(grad) and grad > 0, "No finite expert gradient")
        before["probe"] = params[probe].detach().clone()
        before["grad"] = grad
        versions.update({k: p._version for k, p in frozen.items()})
        h_pre.remove()

    def first_post(opt, args, kw):
        changed = sum(p._version != versions[k] for k, p in frozen.items())
        delta = (params[probe].detach() - before.pop("probe")).abs().max().item()
        check(changed == 0 and math.isfinite(delta) and delta > 0, "First update failed freeze audit")
        event("first_optimizer_update", probe=probe, max_abs_expert_delta=delta,
              max_abs_clipped_expert_grad=before["grad"], vlm_grad_tensors=0, vlm_changed_versions=changed,
              expert_tensors_with_grad=len(allowed), applied_lr=opt.param_groups[0]["lr"])
        h_post.remove()

    h_pre = opt.register_step_pre_hook(first_pre)
    h_post = opt.register_step_post_hook(first_post)
    return opt, cfg.scheduler.build(opt, cfg.steps)


def update(*args, **kwargs):
    tracker, extra = native_update(*args, **kwargs)
    step = tracker.steps + 1
    loss, norm = tracker.loss.val, tracker.grad_norm.val
    check(math.isfinite(loss) and math.isfinite(norm), f"Non-finite training result at step {step}")
    if step <= 10 or step % 10 == 0:
        event("train_step", step=step, loss=loss, grad_norm=norm, lr_next=tracker.lr.val,
              seconds_update=tracker.update_s.val, gpu_peak_gib=tracker.gpu_mem_gb.val)
    return tracker, extra


def preflight():
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/so101-teleop", root=str(SNAP), eval_split=.1, video_backend="pyav"),
        policy=PI05Config(device="cpu", train_expert_only=True, freeze_vision_encoder=True, push_to_hub=False),
        max_eval_samples=0, save_checkpoint_to_hub=False,
    )
    train, val = datasets(cfg)
    indices = validation_indices(val)
    frame = train[0]
    check(tuple(frame["action"].shape) == (50, 6) and tuple(frame["observation.state"].shape) == (6,)
          and tuple(frame["observation.images.wrist"].shape) == (3, 480, 640), "Unexpected training sample")
    print(f"{len(train.episodes)} train / {len(val.episodes)} held-out episodes; "
          f"{train.num_frames} / {val.num_frames} frames; {len(indices)} validation positions")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-data"]:
        preflight()
        sys.exit(0)
    check(MODEL is not None and (MODEL / "model.safetensors").is_file() and TOKENIZER,
          "Prepare the pinned base and tokenizer before training")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 support required")
    native.finalize_sharded_policy = pack_frozen_heads
    native.make_train_eval_datasets = datasets
    native.make_policy = policy
    native.make_pre_post_processors = processors
    native.make_optimizer_and_scheduler = optimizer
    native.make_dataloaders = loaders
    native.update_policy = update
    native.main()
