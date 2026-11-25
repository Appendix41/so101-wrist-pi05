"""Loopback-only disposable catalog preview. No policy, camera or motor commands."""

import os
import sys
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from server import Handler
from teleop_station import TeleopStation
from teleop_catalog import WRIST_KEY, create_dataset


class Preview(TeleopStation):
    def status(self):
        return dict(super().status(), catalog_only=True, note="目录预览：仅临时示例数据，不连接设备")

    def command(self, cmd, req):
        if cmd not in {"delete_episode", "reload_episodes"}:
            raise ValueError("目录预览不接受设备或录制指令")
        return super().command(cmd, req)


class PreviewHandler(Handler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.path = "/teleop"
        elif path not in {"/teleop", "/teleop.js", "/style.css", "/icons.svg", "/api/teleop"}:
            return self.send(404, b"", "text/plain")
        super().do_GET()

    def do_POST(self):
        if self.path not in {"/cmd/teleop/delete_episode", "/cmd/teleop/reload_episodes"}:
            return self.send(403, b"catalog only", "text/plain")
        super().do_POST()


def seed(root, repo):
    import numpy as np

    ds = create_dataset(root, repo)
    try:
        for task, value, length in [("示例：把木块放进框里", 35, 6), ("示例：把圆柱放到垫子上", 82, 8)]:
            for _ in range(length):
                ds.add_frame({"observation.state": np.zeros(6, dtype=np.float32),
                              "action": np.zeros(6, dtype=np.float32),
                              WRIST_KEY: np.full((480, 640, 3), value, dtype=np.uint8), "task": task})
            ds.save_episode()
    finally:
        ds.finalize()


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8879
    with tempfile.TemporaryDirectory(prefix="so101-catalog-preview-") as work:
        root, repo = Path(work) / "preview", "local/catalog-preview"
        seed(root, repo)
        with ThreadingHTTPServer(("127.0.0.1", port), PreviewHandler) as http:
            http.station = Preview(root, repo)
            http.serve_forever()
