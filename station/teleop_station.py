"""Web teleoperation recorder: leader arm -> follower arm + wrist camera -> LeRobot dataset.

The 60 Hz target is independent of camera acquisition and the bounded episode writer.
Only the control thread talks to the arms; only the episode thread touches its dataset.
"""

import collections
import datetime
import fcntl
import json
import math
import os
import queue
import secrets
import termios
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from settings import CAL, LEADER_CAL, LEADER_PORT, NAMES, PORT, WRIST, check_hardware_paths
from teleop_camera import CAMERA_TIMEOUT, Cadence, configure_camera, fixed_interval, fps_ok
from teleop_catalog import RECORD_FPS, catalog, check_schema, create_dataset, delete_one, writable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEVICE_LOCK = threading.Lock()
DATASET_REPO = os.environ.get("LEROBOT_DATASET_REPO", "local/so101-teleop")
DATASET_ROOT = Path(os.environ.get(
    "LEROBOT_DATASET_ROOT", str(ROOT / ".local" / "recordings")
)).expanduser().resolve()
TASK = os.environ.get("LEROBOT_TASK", "").strip()
FPS = 60          # control loop
RAMP_S = 0.4      # one-time soft start when follow is enabled
POS_ALIGN_LIMIT = 20.0
FRAME_BACKLOG = 32
VERSION = "so101-teleop-v3"
clock = time.monotonic


@dataclass(frozen=True)
class Finish:
    save: bool
    message: str


def _open_arm(port, cal_path):
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode as Mode
    from lerobot.motors.feetech import FeetechMotorsBus

    cal = {n: MotorCalibration(**v) for n, v in json.loads(Path(cal_path).read_text()).items()}
    motors = {n: Motor(i, "sts3215", Mode.RANGE_0_100 if n == "gripper" else Mode.RANGE_M100_100)
              for i, n in enumerate(NAMES, 1)}
    bus = FeetechMotorsBus(port, motors, calibration=cal)
    try:
        bus.connect()
        fcntl.ioctl(bus.port_handler.ser.fileno(), termios.TIOCEXCL)
        if bus.read_calibration() != bus.calibration:
            raise ValueError(f"硬件标定与文件不一致：{port}")
    except Exception:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
        raise
    return bus


def _verify(bus, register, expected, mask=None):
    actual = bus.sync_read(register, normalize=False, num_retry=2)
    for name, value in expected.items():
        got = int(actual[name])
        if (got if mask is None else got & mask) != value:
            raise IOError(f"{name}.{register} 回读 {got}，不符预期 {value}")


def _configure(bus, *, follower):
    """SO-101 setup without the automatic torque-on at exit of torque_disabled()."""
    _disable(bus)
    try:
        bus.sync_write("Lock", dict.fromkeys(NAMES, 0), normalize=False)
        _verify(bus, "Lock", dict.fromkeys(NAMES, 0))
        bus.configure_motors()
        for reg, value in (("Return_Delay_Time", 0), ("Maximum_Acceleration", 254),
                           ("Acceleration", 254)):
            _verify(bus, reg, dict.fromkeys(NAMES, value))
        _verify(bus, "Phase", dict.fromkeys(NAMES, 0), mask=0x10)
        settings = {"Operating_Mode": dict.fromkeys(NAMES, 0)}
        if follower:
            for reg, value in (("P_Coefficient", 16), ("I_Coefficient", 0), ("D_Coefficient", 32)):
                settings[reg] = dict.fromkeys(NAMES, value)
            for reg, value in (("Max_Torque_Limit", 500), ("Protection_Current", 250),
                               ("Overload_Torque", 25)):
                settings[reg] = {"gripper": value}
        for reg, expected in settings.items():
            old = bus.sync_read(reg, normalize=False, num_retry=2)
            for name, value in expected.items():
                if old[name] != value:
                    bus.write(reg, name, value, normalize=False)
            _verify(bus, reg, expected)
    finally:
        bus.sync_write("Lock", dict.fromkeys(NAMES, 1), normalize=False)
    _verify(bus, "Lock", dict.fromkeys(NAMES, 1))
    _verify(bus, "Torque_Enable", dict.fromkeys(NAMES, 0))


def _pose(bus, normalize=True):
    values = bus.sync_read("Present_Position", normalize=normalize, num_retry=2)
    if set(values) != set(NAMES) or not all(map(math.isfinite, values.values())):
        raise IOError("关节位置回读不完整")
    return {n: float(values[n]) for n in NAMES}


def _torque(bus):
    values = bus.sync_read("Torque_Enable", normalize=False, num_retry=1)
    return {n: int(values[n]) for n in NAMES}


def _disable(bus):
    bus.sync_write("Torque_Enable", dict.fromkeys(NAMES, 0), normalize=False, num_retry=2)
    if any(_torque(bus).values()):
        raise RuntimeError("无法确认六轴已断力矩")


def _enable(bus, raw_pose):
    bus.sync_write("Goal_Position", raw_pose, normalize=False)
    _verify(bus, "Goal_Position", raw_pose)
    bus.sync_write("Torque_Enable", dict.fromkeys(NAMES, 1), normalize=False)
    _verify(bus, "Torque_Enable", dict.fromkeys(NAMES, 1))


def _rate_limit(target, previous, dt, rate):
    if rate is None:
        return target
    # A delayed tick does not accumulate an unbounded movement allowance.
    step = rate * min(max(0., dt), 2 / FPS)
    return {n: min(previous[n] + step, max(previous[n] - step, target[n])) for n in NAMES}


class TeleopStation:
    def __init__(self, root=DATASET_ROOT, repo=DATASET_REPO):
        self.lock = threading.RLock()
        self.dataset_lock = threading.Lock()
        self.root = Path(root)
        self.repo = repo
        self.thread = None
        self.cancel = threading.Event()
        self.key = secrets.token_urlsafe(28)
        self.events = collections.deque(maxlen=30)
        self.last_seen = clock()
        self.phase = "idle"
        self.note = "未连接设备"
        self.task = TASK
        self.episodes = []
        self.revision = ""
        self.catalog_error = ""
        self.editing = False
        self.catalog_note = ""
        self.reset()
        self.load_episodes()

    def reset(self):
        with self.lock:
            self.jpeg = self.state = self.action = self.leader = self.torque = None
            self.frame = 0
            self.stamp = 0
            self.camera_frame = None
            self.cam_id = 0
            self.captured_at = 0.0
            self.camera_error = None
            self.camera_times = Cadence()
            self.camera_mode = None
            self.camera_nominal = None
            self.camera_buffers = None
            self.following = False
            self.rec_state = "idle"
            self.samples = None
            self.result = ""
            self.want_follow = False
            self.record_frames = 0
            self.record_started = 0.0
            self.dataset_worker = None
            self.loop_hz = 0.0
            self.p95_ms = None
            self.events.clear()

    def log(self, text):
        with self.lock:
            self.events.appendleft([datetime.datetime.now().strftime("%H:%M:%S"), text])
        print(text, flush=True)

    def status(self):
        with self.lock:
            duration = clock() - self.record_started if self.rec_state == "recording" else 0.0
            rate = self.camera_times.rate(clock())
            return dict(version=VERSION, phase=self.phase, note=self.note, task=self.task,
                        following=self.following, recording=self.rec_state == "recording",
                        record_state=self.rec_state, record_result=self.result,
                        episode=len(self.episodes), frames=self.record_frames,
                        duration=round(duration, 1), dataset=str(self.root),
                        frame=self.frame, state=self.state, action=self.action,
                        camera_timing={"fps": round(rate, 1) if rate is not None else None,
                                       "ready": fps_ok(rate) and not self.camera_error,
                                       "fourcc": self.camera_mode, "nominal": self.camera_nominal,
                                       "buffers": self.camera_buffers},
                        leader=self.leader, torque=self.torque, hz=self.loop_hz, p95_ms=self.p95_ms,
                        editing=self.editing, episodes=list(self.episodes), revision=self.revision,
                        catalog_error=self.catalog_error, catalog_note=self.catalog_note,
                        age=clock() - self.stamp if self.stamp else None,
                        events=list(self.events))

    def command(self, cmd, req):
        with self.lock:
            if cmd == "task":
                text = req.get("task")
                if not isinstance(text, str):
                    raise ValueError("指令必须是文本")
                text = " ".join(text.split())
                if not 3 <= len(text) <= 200 or any(ord(c) < 32 for c in text):
                    raise ValueError("指令长度需在 3–200 字符，且不能含控制字符")
                if self.rec_state != "idle" or self.editing:
                    raise ValueError("采集或编辑数据期间不能改指令")
                self.task = text
                self.log("任务指令已更新：" + text)
                return
            if cmd == "init":
                check_hardware_paths()
                if self.rec_state != "idle" or self.editing:
                    raise ValueError("请等待数据处理完成再连接")
                if self.thread and self.thread.is_alive():
                    raise ValueError("采集会话已在运行")
                if not DEVICE_LOCK.acquire(blocking=False):
                    raise ValueError("设备已被占用，请先结束其他会话")
                self.reset()
                self.cancel = threading.Event()
                self.last_seen = clock()
                self.phase, self.note = "connecting", "连接主臂、从臂和腕部相机"
                self.thread = threading.Thread(target=self.loop, daemon=True)
                try:
                    self.thread.start()
                except Exception:
                    DEVICE_LOCK.release()
                    raise
                return
            if cmd == "stop":
                self.cancel.set()
                if self.rec_state in ("preparing", "recording"):
                    self._end_record(False, "操作员停止，未提交的本条已丢弃")
                if self.thread and self.thread.is_alive():
                    self.phase, self.note = "stopping", "正在停止并释放设备"
                return
            if cmd == "follow":
                if self.phase != "ready" or self.editing:
                    raise ValueError("当前状态不能开始跟随")
                self.want_follow = True
                self.phase, self.note = "arming", "正在使能从臂"
                return
            if cmd == "pause":
                if not self.following:
                    raise ValueError("当前不在跟随")
                if self.rec_state in ("preparing", "recording"):
                    raise ValueError("先结束本条，再暂停跟随")
                self.want_follow = False
                self.note = "正在暂停并断力矩"
                return
            if cmd == "record_start":
                if (not self.following or not self.want_follow or self.phase != "following"
                        or self.cancel.is_set() or self.editing or self.rec_state != "idle"):
                    raise ValueError("先开始跟随，并等待上一条数据处理完成")
                if not 3 <= len(self.task) <= 200 or req.get("task", self.task) != self.task:
                    raise ValueError("请先输入本次演示的任务并点「更新」")
                if not self.cam_id or clock() - self.captured_at > CAMERA_TIMEOUT:
                    raise ValueError("腕部相机没有新画面，不能开始录制")
                if self.catalog_error:
                    raise ValueError(self.catalog_error)
                rate = self.camera_times.rate(clock())
                if self.camera_error:
                    raise ValueError(self.camera_error)
                if rate is None:
                    raise ValueError("腕相机正在测速，等约 2 秒再录制")
                if not fps_ok(rate):
                    raise ValueError(f"腕相机实测 {rate:.1f} fps，录制需要 27–33 fps；"
                                     "请先给工作区补光，再看实时帧率")
                self.samples = queue.Queue(FRAME_BACKLOG + 1)  # reserve one slot for finish
                self.rec_state, self.result = "preparing", ""
                self.catalog_note = ""
                self.record_frames = 0
                self.note = "准备录制"
                worker = threading.Thread(target=self._record_worker, args=(self.samples, self.task),
                                          name="lerobot-episode-writer", daemon=False)
                try:
                    worker.start()
                except Exception:
                    self.rec_state, self.samples = "idle", None
                    raise
                self.dataset_worker = worker
                return
            if cmd in ("record_stop", "discard"):
                if self.rec_state != "recording":
                    raise ValueError("当前没有在录")
                self._end_record(cmd == "record_stop", "已丢弃本条")
                return
            if cmd in ("delete_episode", "reload_episodes"):
                if self.rec_state != "idle":
                    raise ValueError("先结束本条并等保存完成，再管理数据")
                if self.editing:
                    raise ValueError("正在处理数据目录，请稍候")
                idx, revision = None, req.get("revision")
                if cmd == "delete_episode":
                    idx = req.get("episode")
                    if type(idx) is not int:
                        raise ValueError("episode 必须是整数")
                    if self.catalog_error:
                        raise ValueError(self.catalog_error)
                    if revision != self.revision:
                        raise ValueError("数据列表已变化，请核对新列表后再删")
                    if not any(e["index"] == idx for e in self.episodes):
                        raise ValueError("找不到这条数据")
                self.editing = True
                self.catalog_note = f"正在删除 #{idx}，正在重建数据集…" if idx is not None else "正在读取数据目录…"
                worker = threading.Thread(target=self._edit_worker, args=(idx, revision),
                                          name="teleop-catalog", daemon=False)
                try:
                    worker.start()
                except Exception:
                    self.editing = False
                    raise
                return
            raise ValueError("未知命令")

    # ---------- dataset ----------

    def load_episodes(self):
        try:
            rows, revision = catalog(self.root)
        except Exception as exc:
            with self.lock:
                self.catalog_error = f"数据目录读取失败：{exc}"
            return False
        with self.lock:
            self.episodes, self.revision, self.catalog_error = rows, revision, ""
        return True

    def make_dataset(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if self.root.exists():
            if catalog(self.root)[1] != self.revision:
                raise ValueError("数据目录已变化，请核对刷新后的列表再录制")
            check_schema(json.loads((self.root / "meta/info.json").read_bytes()))
            return LeRobotDataset.resume(self.repo, root=self.root)
        if self.revision != "absent":
            raise ValueError("原数据目录已移走，请检查路径")
        return create_dataset(self.root, self.repo)

    def _end_record(self, save, message):
        """Caller holds self.lock. A reserved slot makes even Stop nonblocking."""
        self.rec_state = "saving" if save else "discarding"
        self.note = "正在保存本条" if save else "正在丢弃本条"
        self.samples.put_nowait(Finish(save, message))

    def _sample(self, state, target, snapshot):
        cid, image, captured_at = snapshot
        with self.lock:
            if self.rec_state != "recording":
                return
            if clock() - captured_at > CAMERA_TIMEOUT:
                self._end_record(False, "腕部相机超时，本条已丢弃")
            elif cid > self.last_cam:
                if cid != self.last_cam + 1 or self.samples.qsize() >= FRAME_BACKLOG:
                    self._end_record(False, "相机帧跳号或写盘积压，本条已丢弃")
                    return
                self.last_cam = cid
                self.samples.put_nowait((image, tuple(state[n] for n in NAMES),
                                         tuple(target[n] for n in NAMES), captured_at))
                self.record_frames += 1

    def _record_worker(self, samples, task):
        count = 0
        first_at = last_at = None
        try:
            import cv2
            import numpy as np
            with self.dataset_lock, writable(self.root):
                ds = self.make_dataset()
                try:
                    with self.lock:
                        if self.rec_state == "preparing" and not self.cancel.is_set():
                            self.rec_state, self.note = "recording", "录制中"
                            self.record_started = clock()
                            self.last_cam = self.cam_id
                        elif self.rec_state == "preparing":
                            self._end_record(False, "会话已停止，本条已丢弃")
                    while True:
                        item = samples.get()
                        if isinstance(item, Finish):
                            break
                        bgr, state, action, last_at = item
                        if first_at is None:
                            first_at = last_at
                        ds.add_frame({"observation.state": np.asarray(state, dtype=np.float32),
                                      "action": np.asarray(action, dtype=np.float32),
                                      "observation.images.wrist": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                      "task": task})
                        count += 1
                    save = item.save and count >= 5
                    message = "帧数不足 5，本条已丢弃" if item.save else item.message
                    if save and count >= RECORD_FPS:
                        fps = (count - 1) / max(last_at - first_at, 1e-6)
                        if not fps_ok(fps):
                            save = False
                            message = f"相机实测 {fps:.1f} fps，与 30 fps 不符，本条已丢弃"
                    if save:
                        ds.save_episode()
                        idx = int(ds.num_episodes) - 1
                    else:
                        ds.clear_episode_buffer()
                finally:
                    ds.finalize()
                if not self.load_episodes():
                    raise IOError(self.catalog_error)
                if save:
                    if not any(e["index"] == idx and e["length"] == count for e in self.episodes):
                        raise IOError("写入后找不到对应条数或帧数")
                    message = f"第 {idx} 条已保存（{count} 帧）"
        except Exception as exc:
            message = f"采集写入失败，请检查数据目录：{type(exc).__name__}: {exc}"
            self.load_episodes()
        with self.lock:
            self.rec_state, self.samples = "idle", None
            self.record_frames, self.record_started = 0, 0.0
            self.result = message
            self.catalog_note = message
            if self.phase not in ("stopping", "stopped", "error"):
                self.note = message
            self.log(message)

    def _edit_worker(self, idx, revision):
        message = "已重新读取数据目录"
        try:
            with self.dataset_lock:
                if idx is None:
                    if not self.load_episodes():
                        raise ValueError(self.catalog_error)
                else:
                    with writable(self.root):
                        rows, new_revision = delete_one(self.root, self.repo, idx, revision)
                        with self.lock:
                            self.episodes, self.revision, self.catalog_error = rows, new_revision, ""
                    message = (f"已删除 #{idx}，剩余 {len(rows)} 条" if rows else
                               f"已删除最后一条 #{idx}；下次录制从 #0 开始")
        except Exception as exc:
            message = f"删除 #{idx} 失败：{exc}" if idx is not None else str(exc)
            self.load_episodes()
        finally:
            with self.lock:
                self.editing = False
                self.catalog_note = message
                self.log(message)

    # ---------- camera ----------

    def camera_worker(self, cam, stop):
        try:
            while not stop.is_set():
                # V4L2/OpenCV on this host does not deliver frames through
                # VideoCapture.waitAny()+retrieve(); read() is the proven path.
                ok, img = cam.read()
                if not ok or img is None or img.shape != (480, 640, 3):
                    stop.wait(.01)
                    continue
                t = clock()
                with self.lock:
                    self.camera_frame = img
                    self.cam_id += 1
                    self.captured_at = t
                    self.camera_times.observe(t)
        except Exception as exc:
            with self.lock:
                self.camera_error = f"腕部相机采集失败：{exc}"
                self.log(self.camera_error)

    def preview_worker(self, stop):
        import cv2
        last_id = 0
        try:
            while not stop.wait(1 / 12):
                with self.lock:
                    cid, img, t = self.cam_id, self.camera_frame, self.captured_at
                if cid == last_id or img is None:
                    continue
                last_id = cid
                ok, packed = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if ok:
                    data = packed.tobytes()
                    with self.lock:
                        self.jpeg, self.stamp = data, t
                        self.frame += 1
        except Exception as exc:
            self.log(f"腕相机网页预览失败：{exc}")

    # ---------- main loop ----------

    def loop(self):
        follower = leader = cam = None
        camera_stop = threading.Event()
        camera_thread = preview_thread = None
        camera_settings = ExitStack()
        error = None
        try:
            import cv2
            rate = os.environ.get("SO101_TELEOP_MAX_RATE") or None
            if rate is not None:
                rate = float(rate)
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("SO101_TELEOP_MAX_RATE 必须是正数，或不设置")
            follower = _open_arm(PORT, CAL)
            _configure(follower, follower=True)
            leader = _open_arm(LEADER_PORT, LEADER_CAL)
            _configure(leader, follower=False)
            cam = cv2.VideoCapture(WRIST, cv2.CAP_V4L2)
            if not cam.isOpened():
                raise IOError("无法打开腕部相机")
            mode, nominal, buffers = configure_camera(cam)
            with self.lock:
                self.camera_mode, self.camera_nominal, self.camera_buffers = mode, nominal, buffers
            self.log(f"腕相机协商 {mode} / {nominal:g} fps，采集缓冲 {buffers or '未知'}；以实测为准")
            camera_settings.enter_context(fixed_interval(WRIST, self.log))
            camera_thread = threading.Thread(target=self.camera_worker, args=(cam, camera_stop), daemon=True)
            preview_thread = threading.Thread(target=self.preview_worker, args=(camera_stop,), daemon=True)
            camera_thread.start()
            preview_thread.start()
            deadline = clock() + 3
            while not self.cam_id:
                if self.cancel.wait(.02):
                    return
                if self.camera_error:
                    raise IOError(self.camera_error)
                if clock() > deadline:
                    raise IOError("腕部相机未返回 640×480 图像")
            with self.lock:
                self.phase, self.note = "ready", "设备已连接；先对齐主从臂，再开始跟随"
            self.log("主臂和从臂已连接，从臂 PID 与夹爪力矩限制已写入，六轴力矩关闭")
            ramping, ramp_from, ramp_start = False, None, 0.0
            tick = 0
            hz_count = 0
            hz_mark = time.monotonic()
            next_tick = time.monotonic()
            previous_tick = next_tick
            intervals = collections.deque(maxlen=120)
            previous_target = None
            while not self.cancel.is_set():
                now = time.monotonic()
                dt = now - previous_tick
                if tick:
                    intervals.append(dt)
                previous_tick = now
                if clock() - self.last_seen > 90:
                    self.log("浏览器长时间离线，停止采集")
                    break
                leader_pose = _pose(leader)
                state_norm = _pose(follower)

                if self.want_follow and not self.following:
                    diff = max(abs(leader_pose[n] - state_norm[n]) for n in NAMES)
                    if diff > POS_ALIGN_LIMIT:
                        with self.lock:
                            self.want_follow = False
                            self.phase, self.note = "ready", f"主从差 {diff:.0f}，先把主臂摆到和从臂接近"
                        self.log(self.note)
                    else:
                        state_raw = _pose(follower, normalize=False)
                        if self.cancel.is_set():
                            break
                        _enable(follower, state_raw)
                        ramping, ramp_from, ramp_start = True, dict(state_norm), clock()
                        previous_target = state_norm
                        with self.lock:
                            self.following = True
                            self.phase, self.note = "following", "跟随中"
                        self.log("跟随已使能（0.4 s 缓起）")

                if not self.want_follow and self.following:
                    _disable(follower)
                    with self.lock:
                        self.following = False
                        self.phase, self.note = "ready", "已暂停，六轴力矩关闭"
                    self.log("已暂停跟随")

                target = None
                if self.following:
                    if ramping:
                        k = min(1.0, (clock() - ramp_start) / RAMP_S)
                        target = {n: ramp_from[n] + (leader_pose[n] - ramp_from[n]) * k for n in NAMES}
                        if k >= 1.0:
                            ramping = False
                    else:
                        target = leader_pose
                    target = _rate_limit(target, previous_target, dt, rate)
                    with self.lock:
                        snapshot = (self.cam_id, self.camera_frame, self.captured_at)
                    if self.cancel.is_set():
                        break
                    follower.sync_write("Goal_Position", target, normalize=True)
                    previous_target = target
                    self._sample(state_norm, target, snapshot)

                if tick % 2 == 0:
                    torque = _torque(follower) if tick % 20 == 0 else None
                    with self.lock:
                        self.leader = [leader_pose[n] for n in NAMES]
                        self.action = [target[n] for n in NAMES] if target is not None else None
                        self.state = [state_norm[n] for n in NAMES]
                        if torque is not None:
                            self.torque = list(torque.values())
                tick += 1
                hz_count += 1
                if now - hz_mark >= 1.0:
                    with self.lock:
                        self.loop_hz = round(hz_count / (now - hz_mark), 1)
                        if intervals:
                            self.p95_ms = round(sorted(intervals)[math.ceil(.95 * len(intervals)) - 1] * 1000, 1)
                    hz_count, hz_mark = 0, now
                next_tick += 1.0 / FPS
                delay = next_tick - time.monotonic()
                if delay > 0:
                    self.cancel.wait(delay)
                else:
                    next_tick = time.monotonic()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:400]
            self.log(error)
        finally:
            camera_stop.set()
            try:
                if follower is not None and follower.is_connected:
                    _disable(follower)
            except Exception as exc:
                error = f"断力矩未确认，请现场断电：{exc}"
                self.log(error)
            try:
                with self.lock:
                    self.following = self.want_follow = False
                    if self.rec_state in ("preparing", "recording"):
                        self._end_record(False, "会话中断，未提交的本条已丢弃")
                for bus in (follower, leader):
                    if bus is not None and bus.is_connected:
                        try:
                            bus.disconnect(disable_torque=False)
                        except Exception as exc:
                            error = f"{error or ''} 串口释放失败：{exc}".strip()
                if camera_thread is not None and camera_thread.is_alive():
                    camera_thread.join()  # do not release a camera in the middle of read()
                if preview_thread is not None and preview_thread.is_alive():
                    preview_thread.join()
                camera_settings.close()
                if cam is not None:
                    cam.release()
            finally:
                with self.lock:
                    self.phase = "error" if error else "stopped"
                    self.note = error or "已停止，设备已释放"
                    self.jpeg = self.state = self.action = self.leader = self.torque = None
                    self.camera_frame = None
                    self.camera_times = Cadence()
                    self.stamp = 0
                    self.record_frames = 0
                    self.loop_hz = 0.0
                    self.p95_ms = None
                self.log(self.note)
                try:
                    DEVICE_LOCK.release()
                except RuntimeError:
                    pass
