"""Materialize complete LeRobot v3 episodes in a NEW local folder. No Hub writes."""

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--episodes", type=int, nargs="+", metavar="ID")
    which.add_argument("--all", action="store_true")
    p.add_argument("--task-label", help="Optionally replace the task wording in the exported copy only")
    args = p.parse_args()
    root, out = args.source.resolve(), args.out.expanduser().absolute()
    if not (root / "meta/info.json").is_file():
        p.error("Missing source meta/info.json")
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(root) or root.is_relative_to(out.resolve()):
        p.error("--out must be new and separate from --source")
    if args.task_label is not None and not args.task_label.strip():
        p.error("Empty replacement task")

    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.datasets.dataset_tools import modify_tasks, split_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = LeRobotDataset("local/source", root=root, video_backend="pyav")
    ids = list(range(src.num_episodes)) if args.all else sorted(args.episodes)
    if not ids or len(ids) != len(set(ids)) or not (0 <= ids[0] <= ids[-1] < src.num_episodes):
        p.error("Episode IDs must be unique and in range")
    if args.task_label and src.meta.info.total_tasks != 1:
        p.error("Refusing to collapse multiple distinct tasks into one label")
    if src.meta.camera_keys != ["observation.images.wrist"] or src.fps != 30:
        p.error("Expected one wrist RGB camera at 30 fps")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".export-") as work:
        stage = Path(work) / "release"
        subset = split_dataset(src, {"release": ids}, output_dir=work)["release"]
        if args.task_label:
            modify_tasks(subset, new_task=args.task_label.strip())
        subset = LeRobotDataset("local/release", root=stage, video_backend="pyav")
        expected = sum(int(src.meta.episodes[i]["length"]) for i in ids)
        if subset.num_episodes != len(ids) or subset.num_frames != expected:
            raise RuntimeError("Rebuilt dataset counts differ from the selected episodes")
        for new_id, old_id in enumerate(ids):
            old, new = src.meta.episodes[old_id], subset.meta.episodes[new_id]
            if old["length"] != new["length"] or (args.task_label and new["tasks"] != [args.task_label.strip()]):
                raise RuntimeError(f"Incorrect episode metadata for source #{old_id}")
            for k in ("action", "observation.state", "frame_index", "timestamp"):
                def values(ds, idx):
                    path = ds.root / ds.meta.get_data_file_path(idx)
                    return np.asarray(pq.read_table(path, columns=[k], filters=[("episode_index", "=", idx)])[k].to_pylist())
                if not np.array_equal(values(src, old_id), values(subset, new_id)):
                    raise RuntimeError(f"Trajectory changed: episode #{old_id}, {k}")
            for idx in (new["dataset_from_index"], new["dataset_to_index"] - 1):
                sample = subset[idx]
                if (tuple(sample["observation.images.wrist"].shape) != (3, 480, 640)
                        or (args.task_label and sample["task"] != args.task_label.strip())):
                    raise RuntimeError(f"Could not read back exported episode #{new_id}")

        label_note = ("The instruction was generalized in this release copy. "
                      "The numeric trajectories and frame timing match the source."
                      if args.task_label else "Original task wording was retained.")
        kind = "full recording set" if args.all else "sample"
        card = f"""---
tags:
- LeRobot
- robotics
- so101
- teleoperation
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*/*.parquet
---

# SO-101 wrist teleoperation | {kind}

{len(ids)} real leader–follower demonstrations, {expected:,} frames at 30 fps.
One wrist-mounted RGB camera (640 × 480), six measured follower joint positions
and six commanded joint positions per frame. Stored in LeRobotDataset v3.0 format.

These are human demonstrations, not autonomous policy rollouts. {label_note}
Source episode IDs in export order: `{", ".join(map(str, ids))}`; the copy is indexed
from zero. The storage split `train` is not a claim about evaluation or success rate.

Read the data with `LeRobotDataset("YOUR_NAMESPACE/YOUR_DATASET", revision="v3.0", video_backend="pyav")`.
"""
        (stage / "README.md").write_text(card, encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)
    print(json.dumps({"folder": str(out), "source_episodes": ids, "episodes": len(ids),
                      "frames": expected, "uploaded": False}, indent=2))


if __name__ == "__main__":
    main()
