"""Extract numerical evidence without copying machine paths, instructions or media."""

import argparse
import csv
import json
import re
from pathlib import Path

import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="Folder containing metrics.jsonl and train.log")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    events = [json.loads(line) for line in (args.run / "metrics.jsonl").read_text().splitlines()]
    split = next(e for e in events if e["event"] == "data_split")
    audit = next(e for e in events if e["event"] == "freeze_audit")
    first = next(e for e in events if e["event"] == "first_optimizer_update")
    held_out = set(split["validation_episodes"])
    records = pq.read_table(args.dataset / "meta" / "episodes", columns=["episode_index", "length"]).to_pylist()
    losses = re.findall(r"\bstep (\d+): eval_loss=([0-9.]+)", (args.run / "train.log").read_text())
    if not losses:
        raise ValueError("No validation loss entries")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "episodes.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("episode", "frames", "split"))
        for row in sorted(records, key=lambda row: row["episode_index"]):
            idx = row["episode_index"]
            w.writerow((idx, row["length"], "held-out" if idx in held_out else "train"))
    with (args.out / "validation.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("step", "eval_loss"))
        w.writerows(losses)
    fields = ("trainable_parameters", "trainable_by_module", "vlm_trainable", "vlm_in_optimizer", "optimizer_tensors")
    report = {k: audit[k] for k in fields}
    report["first_update"] = {k: first[k] for k in ("expert_tensors_with_grad", "vlm_grad_tensors", "vlm_changed_versions")}
    (args.out / "freeze-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
