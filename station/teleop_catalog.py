"""Disk-only catalog and transactional edits for the station's local LeRobot v3 dataset."""

import ctypes
import fcntl
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

from settings import NAMES

RECORD_FPS = 30
WRIST_KEY = "observation.images.wrist"


def features():
    from lerobot.utils.feature_utils import hw_to_dataset_features

    joints = {f"{n}.pos": float for n in NAMES}
    return {**hw_to_dataset_features({**joints, "wrist": (480, 640, 3)}, "observation"),
            **hw_to_dataset_features(joints, "action")}


def check_schema(info, *, allow_legacy=False):
    from lerobot.datasets.utils import DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH
    from lerobot.utils.constants import DEFAULT_FEATURES

    expected = {**features(), **DEFAULT_FEATURES}
    specs = info["features"]
    joints = ("observation.state", "action")
    if all(specs.get(k, {}).get("names") == list(NAMES) for k in joints):
        if not allow_legacy:
            raise ValueError("旧采集站的关节列不带 .pos，可查看和删除；新录制请选择独立目录")
        for k in joints:
            expected[k] = dict(expected[k], names=list(NAMES))
    if (info.get("codebase_version") != "v3.0"
            or info["fps"] != RECORD_FPS or info["robot_type"] != "so101_follower"
            or info.get("data_path") != DEFAULT_DATA_PATH or info.get("video_path") != DEFAULT_VIDEO_PATH
            or set(specs) != set(expected)
            or any(specs[k].get("dtype") != f["dtype"] or specs[k].get("shape") != list(f["shape"])
                   or specs[k].get("names") != f["names"] for k, f in expected.items())):
        raise ValueError("数据集格式、帧率、腕部相机或六轴关节顺序不兼容；保留原目录")


def catalog(root):
    """No device, Hub access or writes. Reject torn catalogs, not just missing rows."""
    if not root.exists():
        return [], "absent"
    head = root / "meta/info.json"
    if not head.is_file():
        raise ValueError(f"目录已存在但缺少 meta/info.json：{root}")
    import pyarrow.parquet as pq

    info = json.loads(head.read_bytes())
    check_schema(info, allow_legacy=True)
    revision = hashlib.sha256()
    rows = []
    for path in [head, *sorted((root / "meta/episodes").rglob("*.parquet"))]:
        st = path.stat()
        revision.update(repr((str(path.relative_to(root)), st.st_dev, st.st_ino,
                              st.st_size, st.st_mtime_ns, st.st_ctime_ns)).encode())
        if path == head:
            continue
        for r in pq.read_table(path, columns=["episode_index", "length", "tasks"]).to_pylist():
            length = int(r["length"])
            rows.append(dict(index=int(r["episode_index"]), length=length,
                             duration=round(length / info["fps"], 1), task=" / ".join(r["tasks"])))
    rows.sort(key=lambda r: -r["index"])
    if ([r["index"] for r in reversed(rows)] != list(range(info["total_episodes"]))
            or any(r["length"] <= 0 for r in rows)
            or sum(r["length"] for r in rows) != info["total_frames"]):
        raise ValueError("目录与 episode 元数据的序号、帧数或条数不符；请先检查数据")
    return rows, revision.hexdigest()


@contextmanager
def writable(root):
    # The sibling lock survives dataset replacement. Other stations fail fast.
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{root.name}.writer.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("数据集正被另一采集站写入") from exc
        yield


def create_dataset(root, repo):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset.create(repo, root=root, fps=RECORD_FPS, features=features(),
                                 robot_type="so101_follower", use_videos=True)


def _exchange(a, b):
    # Linux renameat2(RENAME_EXCHANGE): no interval, even on SIGKILL, in which
    # the live root is missing. If unsupported, both directories are unchanged.
    fn = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if fn is None:
        raise OSError("当前系统不支持原子交换目录；未替换原数据集")
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if fn(-100, os.fsencode(a), -100, os.fsencode(b), 2) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def _check_contents(root):
    # Edits replace a directory. Never remove sidecars, partial PNGs, symlinks
    # or an unrelated tree just because its top-level schema looks compatible.
    shard = r"chunk-\d+/file-\d+"
    files = re.compile(r"meta/(?:info\.json|stats\.json|tasks\.parquet)|"
                       rf"(?:meta/episodes|data)/{shard}\.parquet|"
                       rf"videos/observation\.images\.wrist/{shard}\.mp4")
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if (p.is_symlink() or rel.parts[0] not in {"meta", "videos", "data", "images"}
                or (not p.is_dir() and not files.fullmatch(rel.as_posix()))):
            raise ValueError(f"发现非标准文件或未完成的采集：{rel}；未替换原目录")


def delete_one(root, repo, idx, revision):
    """Caller holds writable(root). Build and validate everything before the single commit."""
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rows, current = catalog(root)
    if current != revision or not any(r["index"] == idx for r in rows):
        raise ValueError("数据列表已变化，请核对新列表后再删")
    _check_contents(root)
    expected = [dict(r, index=r["index"] - (r["index"] > idx)) for r in rows if r["index"] != idx]
    with tempfile.TemporaryDirectory(prefix=f".{root.name}.edit-", dir=root.parent,
                                     ignore_cleanup_errors=True) as work:
        dest = Path(work) / "dataset"
        if expected:
            src = LeRobotDataset(repo, root=root, video_backend="pyav")
            delete_episodes(src, [idx], output_dir=dest, repo_id=repo).finalize()
        else:
            # LeRobot intentionally rejects filtering out every episode.
            create_dataset(dest, repo).finalize()
        updated = catalog(dest)
        if updated[0] != expected:
            raise ValueError("重建后保留的任务、帧数或序号不符；未替换原目录")
        if catalog(root)[1] != revision:
            raise ValueError("重建期间源目录发生变化；未替换原目录")
        _exchange(root, dest)
        return updated
