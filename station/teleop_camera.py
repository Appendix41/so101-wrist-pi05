"""Capture cadence and session-scoped UVC settings for the wrist recorder."""

import collections
import fcntl
import math
import os
import struct
from contextlib import contextmanager

from teleop_catalog import RECORD_FPS

WINDOW_S = 2.0
CAMERA_TIMEOUT = 0.5
# One V4L2 buffer starves this wrist camera (A/B: ~24 vs 30 fps).
# The capture thread drains these continuously; the control loop sees only the latest image.
CAPTURE_BUFFERS = 4


def fps_ok(rate):
    return rate is not None and abs(rate - RECORD_FPS) <= RECORD_FPS * .1 + 1e-8


class Cadence:
    def __init__(self):
        self.times = collections.deque(maxlen=256)

    def observe(self, t):
        if self.times and not 0 < t - self.times[-1] < CAMERA_TIMEOUT:
            self.times.clear()
        self.times.append(t)
        while len(self.times) > 2 and self.times[1] <= t - WINDOW_S:
            self.times.popleft()

    def rate(self, now):
        ts = self.times
        if len(ts) < 2 or now - ts[-1] >= CAMERA_TIMEOUT or ts[-1] - ts[0] < WINDOW_S - 1e-8:
            return None
        return (len(ts) - 1) / (ts[-1] - ts[0])


def configure_camera(cam):
    import cv2

    # This camera advertises both MJPG and YUYV at VGA/30. The driver may
    # decline MJPG; allow a fallback if the measured delivery rate is good.
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, RECORD_FPS)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, CAPTURE_BUFFERS)
    code = int(cam.get(cv2.CAP_PROP_FOURCC))
    mode = (code & 0xffffffff).to_bytes(4, "little").decode("ascii", "replace")
    nominal = float(cam.get(cv2.CAP_PROP_FPS))
    buffers = float(cam.get(cv2.CAP_PROP_BUFFERSIZE))
    return (mode if mode.isprintable() else "未知", nominal if math.isfinite(nominal) else 0.,
            int(buffers) if math.isfinite(buffers) and buffers >= 1 else None)


_CONTROL = struct.Struct("=Ii")
_EXPOSURE_PRIORITY = 0x009a0903  # V4L2_CID_EXPOSURE_AUTO_PRIORITY


def _priority(fd, set_to=None):
    # VIDIOC_G_CTRL / VIDIOC_S_CTRL with struct v4l2_control on Linux.
    buf = bytearray(_CONTROL.pack(_EXPOSURE_PRIORITY, set_to or 0))
    fcntl.ioctl(fd, 0xc008561b if set_to is None else 0xc008561c, buf, True)
    return _CONTROL.unpack(buf)[1]


@contextmanager
def fixed_interval(device, log):
    """Leave automatic exposure enabled, but do not let it slow the stream."""
    fd = None
    restore = None
    try:
        try:
            fd = os.open(device, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
            old = _priority(fd)
            if old != 0:
                _priority(fd, 0)
                restore = old
            if _priority(fd) != 0:
                raise OSError("回读未生效")
            log("腕相机：动态帧率选项回读为 0；保留原曝光模式，帧率以实测为准")
        except OSError as exc:
            log(f"腕相机：无法确认固定帧间隔，以实测为准：{exc}")
        yield
    finally:
        if fd is not None:
            try:
                if restore is not None:
                    _priority(fd, restore)
            except OSError as exc:
                log(f"腕相机：恢复原曝光帧率选项失败：{exc}")
            finally:
                os.close(fd)
