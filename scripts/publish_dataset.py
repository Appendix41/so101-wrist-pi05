"""Review a staged wrist dataset. Upload only with --upload-private, to a NEW private HF dataset."""

import argparse
import json
import re
from pathlib import Path


SHARD = r"chunk-\d+/file-\d+"
ALLOWED = re.compile(r"README\.md|meta/(?:info\.json|stats\.json|tasks\.parquet)|"
                     rf"(?:meta/episodes|data)/{SHARD}\.parquet|"
                     rf"videos/observation\.images\.wrist/{SHARD}\.mp4")


def manifest(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a reviewed export directory")
    items = []
    for p in sorted(root.rglob("*")):
        name = p.relative_to(root).as_posix()
        if p.is_symlink() or (not p.is_dir() and (not p.is_file() or not ALLOWED.fullmatch(name))):
            raise ValueError(f"Unexpected file (nothing uploaded): {name}")
        if p.is_file():
            items.append(name)
    if (not {"README.md", "meta/info.json", "meta/stats.json", "meta/tasks.parquet"}.issubset(items)
            or not all(any(n.startswith(prefix) for n in items) for prefix in ("data/", "meta/episodes/", "videos/"))):
        raise ValueError("Incomplete sample. Run export_sample.py first.")
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--repo-id", help="Your HF namespace/name (not your GitHub login by default)")
    p.add_argument("--upload-private", action="store_true", help="Create a new private Hub dataset and upload")
    args = p.parse_args()
    root = args.root.expanduser()
    files = manifest(root)
    info = json.loads((root / "meta/info.json").read_bytes())
    if info.get("codebase_version") != "v3.0" or info.get("total_episodes", 0) < 1:
        p.error("Missing episodes or unsupported dataset format")
    size = sum((root / n).stat().st_size for n in files)
    print(f"{info['total_episodes']} episodes | {info['total_frames']} frames | {size / 2**20:.2f} MiB")
    print("\n".join(files))
    if not args.upload_private:
        print("LOCAL REVIEW ONLY. No Hub connection or transfer.")
        return
    if not args.repo_id or args.repo_id.count("/") != 1:
        p.error("--upload-private requires --repo-id YOUR_HF_USERNAME/DATASET_NAME")
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(args.repo_id)
    api = HfApi()
    api.whoami()  # Fail before trying to create anything without an active HF credential.
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=False)
    if not api.dataset_info(args.repo_id).private:
        raise RuntimeError("No files transferred: could not verify private visibility")
    commit = api.create_commit(
        repo_id=args.repo_id, repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=root / n) for n in files],
        commit_message="Add reviewed SO-101 teleoperation dataset",
    )
    api.create_tag(repo_id=args.repo_id, repo_type="dataset", tag="v3.0", revision=commit.oid)
    if api.dataset_info(args.repo_id, revision="v3.0").sha != commit.oid:
        raise RuntimeError("Uploaded, but could not verify the LeRobot version tag")
    print(f"Private dataset: https://huggingface.co/datasets/{args.repo_id}  revision: {commit.oid}")


if __name__ == "__main__":
    main()
