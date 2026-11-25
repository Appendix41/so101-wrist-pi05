"""No USB devices or production dataset. Use real LeRobot v3 files in temp dirs."""

import json
import queue
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import nullcontext
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import av
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
import teleop_catalog as files
import teleop_camera as camera
import teleop_station as tele


def until(fn, timeout=45):
    end = time.monotonic() + timeout
    while not fn():
        if time.monotonic() >= end:
            raise AssertionError("timed out waiting for worker")
        time.sleep(.01)


def ready(s, task):
    s.command("task", {"task": task})
    s.phase, s.following, s.want_follow = "following", True, True
    s.cam_id += 1
    s.captured_at = tele.clock()
    for i in range(65):
        s.camera_times.observe(s.captured_at - (64 - i) / 30)


def record(s, task, value, count):
    ready(s, task)
    s.command("record_start", {"task": task})
    until(lambda: s.status()["record_state"] != "preparing")
    assert s.rec_state == "recording", s.result
    img = np.full((480, 640, 3), value, dtype=np.uint8)
    start = tele.clock() - count / 30
    for i in range(count):
        s.cam_id += 1
        state = dict.fromkeys(tele.NAMES, float(i))
        action = dict.fromkeys(tele.NAMES, float(value))
        s._sample(state, action, (s.cam_id, img, start + i / 30))
    s.command("record_stop", {})
    until(lambda: s.status()["record_state"] == "idle")


def delete(s, idx):
    s.command("delete_episode", {"episode": idx, "revision": s.status()["revision"]})
    until(lambda: not s.status()["editing"])


class TeleopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "recordings"
        self.station = tele.TeleopStation(self.root, "local/station-test")

    def reopen(self):
        return tele.TeleopStation(self.root, "local/station-test")

    def test_camera_preflight_rejects_23_5_before_writer_and_recovers(self):
        s = self.station
        ready(s, "采集任务")
        s.camera_times = camera.Cadence()
        t = s.captured_at
        for i in range(55):
            s.camera_times.observe(t - (54-i)/23.5)
        with patch.object(s, "make_dataset") as make:
            with self.assertRaisesRegex(ValueError, "23.5 fps"):
                s.command("record_start", {})
            make.assert_not_called()
        self.assertFalse(self.root.exists())
        self.assertFalse(s.status()["camera_timing"]["ready"])
        # A later stable window recovers without a session or process restart.
        for i in range(1, 80):
            s.camera_times.observe(t+i/30)
        s.captured_at = t+79/30
        with patch.object(tele, "clock", return_value=s.captured_at):
            self.assertTrue(s.status()["camera_timing"]["ready"])
            with patch.object(tele.threading.Thread, "start") as start:
                s.command("record_start", {})
                start.assert_called_once()

    def test_cadence_warmup_stale_and_interruption(self):
        c = camera.Cadence()
        for i in range(45):
            c.observe(10+i/30)
        self.assertIsNone(c.rate(10+44/30))
        for i in range(45, 80):
            c.observe(10+i/30)
        self.assertAlmostEqual(c.rate(10+79/30), 30)
        self.assertIsNone(c.rate(14))
        c.observe(14)
        self.assertIsNone(c.rate(14))
        for val in [27, 30, 33]:
            self.assertTrue(camera.fps_ok(val))
        for val in [None, 23.5, 26.99, 33.01]:
            self.assertFalse(camera.fps_ok(val))

    def test_uvc_priority_restored_on_exception_and_optional_if_unsupported(self):
        values = [1]

        def ioctl(_fd, op, data, _mutate):
            cid, value = camera._CONTROL.unpack(data)
            self.assertEqual(cid, camera._EXPOSURE_PRIORITY)
            if op == 0xc008561c:
                values.append(value)
            else:
                self.assertEqual(op, 0xc008561b)
                camera._CONTROL.pack_into(data, 0, cid, values[-1])

        with (patch.object(camera.os, "open", return_value=8),
              patch.object(camera.os, "close") as close,
              patch.object(camera.fcntl, "ioctl", side_effect=ioctl) as io):
            with self.assertRaisesRegex(RuntimeError, "read error"):
                with camera.fixed_interval("/fake-device", Mock()):
                    self.assertEqual(values, [1, 0])
                    raise RuntimeError("read error")
            self.assertEqual(values, [1, 0, 1])
            io.side_effect = OSError("unsupported")
            log = Mock()
            with camera.fixed_interval("/fake-device", log):
                self.assertIn("以实测为准", log.call_args.args[0])
            self.assertEqual(close.call_count, 2)

    def test_negotiated_mode_is_reported_not_assumed(self):
        import cv2
        cam = Mock()
        raw = int.from_bytes(b"YUYV", "little")
        reported = {cv2.CAP_PROP_FOURCC: raw, cv2.CAP_PROP_FPS: 25, cv2.CAP_PROP_BUFFERSIZE: 3}
        cam.get.side_effect = reported.__getitem__
        self.assertEqual(camera.configure_camera(cam), ("YUYV", 25., 3))
        cam.set.assert_any_call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cam.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 4)
        for unknown in (0., float("nan")):
            reported[cv2.CAP_PROP_BUFFERSIZE] = unknown
            self.assertIsNone(camera.configure_camera(cam)[2])

    def check_survivor(self, task, value, count):
        data = pq.read_table(self.root / "data").to_pylist()
        self.assertEqual(len(data), count)
        self.assertEqual([d["index"] for d in data], list(range(count)))
        self.assertEqual([d["frame_index"] for d in data], list(range(count)))
        self.assertEqual({d["episode_index"] for d in data}, {0})
        self.assertEqual({d["task_index"] for d in data}, {0})
        self.assertEqual(data[-1]["action"], [value] * 6)
        self.assertEqual(data[-1]["observation.state"], [count - 1] * 6)
        self.assertEqual(pq.read_table(self.root / "meta/tasks.parquet").to_pandas().index.tolist(), [task])
        episodes = pq.read_table(self.root / "meta/episodes").to_pylist()
        self.assertEqual((episodes[0]["dataset_from_index"], episodes[0]["dataset_to_index"]), (0, count))
        self.assertEqual(episodes[0]["tasks"], [task])
        videos = list(self.root.rglob("*.mp4"))
        self.assertEqual(len(videos), 1)
        with av.open(str(videos[0])) as mp4:
            frames = [f.to_ndarray(format="rgb24") for f in mp4.decode(video=0)]
        self.assertEqual(len(frames), count)
        self.assertEqual(frames[0].shape, (480, 640, 3))
        self.assertLess(abs(frames[-1].mean() - value), 4)

    def test_save_delete_first_last_then_rerecord_real_files(self):
        s = self.station
        self.assertFalse(self.root.exists())  # browsing must not create the dataset
        record(s, "移动木块到方框", 26, 6)
        self.assertEqual(s.status()["episode"], 1, s.result)
        record(s, "将圆柱放在垫子上", 80, 8)
        self.assertEqual(s.status()["episode"], 2, s.result)
        s = self.reopen()  # no init, no follow, just open a fresh web session
        self.assertEqual(s.phase, "idle")
        before = s.status()
        self.assertEqual([(r["index"], r["length"], r["task"]) for r in before["episodes"]],
                         [(1, 8, "将圆柱放在垫子上"), (0, 6, "移动木块到方框")])
        s.reset()
        self.assertEqual(s.status()["episodes"], before["episodes"])
        delete(s, 0)
        self.assertEqual(s.status()["episode"], 1, s.catalog_note)
        self.assertEqual(s.episodes[0]["index"], 0)
        self.check_survivor("将圆柱放在垫子上", 80, 8)
        with self.assertRaisesRegex(ValueError, "列表已变化"):
            s.command("delete_episode", {"episode": 0, "revision": before["revision"]})
        delete(s, 0)
        self.assertEqual(s.status()["episode"], 0, s.catalog_note)
        self.assertEqual(json.loads((self.root / "meta/info.json").read_text())["total_frames"], 0)
        self.assertFalse(list(self.root.rglob("*.mp4")))
        s = self.reopen()
        self.assertFalse(s.catalog_error)
        self.assertEqual(s.status()["episodes"], [])
        record(s, "把零件放进盒子", 52, 5)
        self.assertEqual(s.episodes[0]["index"], 0, s.result)
        self.check_survivor("把零件放进盒子", 52, 5)

    def test_failed_swap_and_unrelated_sidecar_leave_original_intact(self):
        s = self.station
        record(s, "装入盒子", 31, 6)
        before = files.catalog(self.root)
        with patch.object(files, "_exchange", side_effect=OSError("simulated swap failure")):
            delete(s, 0)
        self.assertIn("simulated swap failure", s.catalog_note)
        self.assertEqual(files.catalog(self.root), before)
        sidecar = self.root / "不要删除.txt"
        sidecar.write_text("operator notes")
        delete(s, 0)
        self.assertIn("非标准文件", s.catalog_note)
        self.assertEqual(sidecar.read_text(), "operator notes")
        self.check_survivor("装入盒子", 31, 6)
        self.assertEqual(list(self.root.parent.glob(".recordings.edit-*")), [])

    def test_foreign_directory_is_not_a_blank_catalog(self):
        self.root.mkdir()
        s = self.reopen()
        self.assertIn("缺少", s.status()["catalog_error"])
        ready(s, "采集任务")
        with self.assertRaisesRegex(ValueError, "目录"):
            s.command("record_start", {})
        with self.assertRaisesRegex(ValueError, "目录"):
            s.command("delete_episode", {"episode": 0, "revision": ""})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_legacy_station_files_can_be_listed_and_deleted_but_not_mixed(self):
        from preview_catalog import seed

        specs = files.features()
        for k in ("observation.state", "action"):
            specs[k]["names"] = list(tele.NAMES)
        with patch.object(files, "features", return_value=specs):
            seed(self.root, "local/legacy-test")
        s = self.reopen()
        self.assertEqual(s.status()["episode"], 2, s.catalog_error)
        with self.assertRaisesRegex(ValueError, "旧采集站"):
            s.make_dataset()
        delete(s, 0)
        self.assertEqual(s.status()["episode"], 1, s.catalog_note)
        info = json.loads((self.root / "meta/info.json").read_bytes())
        self.assertEqual(info["features"]["action"]["names"], list(tele.NAMES))
        delete(s, 0)
        record(s, "新格式演示", 72, 6)
        self.assertEqual(s.episodes[0]["index"], 0, s.result)
        info = json.loads((self.root / "meta/info.json").read_bytes())
        self.assertEqual(info["features"]["action"]["names"], [f"{n}.pos" for n in tele.NAMES])

    def test_empty_discard_allows_next_recording(self):
        s = self.station
        record(s, "过短演示", 20, 2)
        self.assertIn("不足", s.result)
        self.assertEqual(s.episodes, [])
        record(s, "正式演示", 20, 6)
        self.assertEqual(s.status()["episode"], 1, s.result)

    def test_record_edit_exclusion_and_cross_process_writer_lease(self):
        s = self.station
        ready(s, "移动物体")
        with files.writable(self.root):
            with self.assertRaisesRegex(ValueError, "另一采集站"):
                with files.writable(self.root):
                    self.fail()
        s.editing = True
        for cmd in ["record_start", "init", "reload_episodes", "delete_episode"]:
            with self.assertRaises(ValueError):
                s.command(cmd, {})
        s.editing = False
        for state in ("preparing", "recording", "saving", "discarding"):
            s.rec_state = state
            for cmd in ("reload_episodes", "delete_episode", "init"):
                with self.assertRaises(ValueError):
                    s.command(cmd, {})

    def test_slow_writer_does_not_hold_control_or_delay_stop(self):
        s = self.station
        inserted, release = threading.Event(), threading.Event()
        fake = Mock()

        def slow(frame):
            inserted.set()
            if not release.wait(3):
                raise TimeoutError("writer never released")

        fake.add_frame.side_effect = slow
        ready(s, "移动零件")
        with patch.object(s, "make_dataset", return_value=fake):
            s.command("record_start", {})
            try:
                until(lambda: s.status()["record_state"] == "recording")
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                for i in range(2):
                    s._sample(dict.fromkeys(tele.NAMES, 1.), dict.fromkeys(tele.NAMES, 2.),
                              (s.cam_id + i + 1, img, tele.clock()))
                    self.assertTrue(inserted.wait(1))
                s.command("stop", {})
                self.assertTrue(s.cancel.is_set())
                self.assertEqual(s.rec_state, "discarding")
                self.assertFalse(fake.finalize.called)
            finally:
                release.set()
                s.dataset_worker.join(5)
        self.assertEqual(s.rec_state, "idle")
        fake.clear_episode_buffer.assert_called_once()
        fake.save_episode.assert_not_called()

    def test_duplicate_frame_not_reused_and_backlog_reserves_finish(self):
        s = self.station
        s.samples = queue.Queue(tele.FRAME_BACKLOG + 1)
        s.rec_state = "recording"
        s.last_cam = 0
        state, action = dict.fromkeys(tele.NAMES, 1), dict.fromkeys(tele.NAMES, 2)
        for i in range(1, tele.FRAME_BACKLOG + 1):
            s._sample(state, action, (i, None, tele.clock()))
            s._sample(state, action, (i, None, tele.clock()))
        self.assertEqual(s.record_frames, tele.FRAME_BACKLOG)
        s._sample(state, action, (tele.FRAME_BACKLOG + 1, None, tele.clock()))
        self.assertEqual(s.rec_state, "discarding")
        self.assertFalse(s.samples.queue[-1].save)

    def test_ramp_labels_match_bus_command_and_stop_disarms(self):
        import cv2

        def arm(measured):
            regs = {"Present_Position": dict.fromkeys(tele.NAMES, measured),
                    "Torque_Enable": dict.fromkeys(tele.NAMES, 0)}
            bus = Mock(is_connected=True)
            bus.sync_read.side_effect = lambda key, **_: regs[key].copy()
            bus.sync_write.side_effect = lambda key, values, **_: regs.update({key: values.copy()})
            return bus, regs

        follower, regs = arm(2.)
        leader, _ = arm(16.)
        s = self.station
        samples = s.samples = queue.Queue(8)
        s.rec_state, s.last_cam, s.want_follow = "recording", 0, True
        img = np.zeros((480, 640, 3), dtype=np.uint8)

        def camera(_cam, stop):
            s.camera_frame, s.captured_at, s.cam_id = img, tele.clock(), 1
            stop.wait(2)

        sample = s._sample

        def once(state, target, snapshot):
            sample(state, target, snapshot)
            s.cancel.set()

        with (patch.object(tele, "_open_arm", side_effect=[follower, leader]),
              patch.object(tele, "_configure"), patch.object(tele, "DEVICE_LOCK"),
              patch.object(tele, "configure_camera", return_value=("MJPG", 30, 4)),
              patch.object(tele, "fixed_interval", return_value=nullcontext()),
              patch.object(cv2, "VideoCapture"), patch.object(s, "camera_worker", side_effect=camera),
              patch.object(s, "_sample", side_effect=once)):
            s.loop()
        _, measured, action, _ = samples.get_nowait()
        self.assertEqual(s.phase, "stopped")
        self.assertEqual(s.status()["camera_timing"]["buffers"], 4)
        self.assertEqual(measured, (2.,) * 6)
        self.assertEqual(action, tuple(regs["Goal_Position"][n] for n in tele.NAMES))
        self.assertLess(action[0], 16)  # not the raw leader pose at ramp start
        self.assertGreaterEqual(action[0], 2)
        self.assertFalse(any(regs["Torque_Enable"].values()))

    def test_http_catalog_edit_with_shared_source_video(self):
        from preview_catalog import Preview, PreviewHandler, seed

        repo = "local/http-test"
        seed(self.root, repo)
        s = Preview(self.root, repo)
        with ThreadingHTTPServer(("127.0.0.1", 0), PreviewHandler) as server:
            server.station = s
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            address = "http://127.0.0.1:" + str(server.server_port)
            try:
                def get():
                    with urllib.request.urlopen(address + "/api/teleop", timeout=5) as res:
                        return json.load(res)

                def post(cmd, req):
                    q = urllib.request.Request(address + "/cmd/teleop/" + cmd, json.dumps(req).encode(),
                                               {"Origin": address, "Content-Type": "application/json",
                                                "X-Console-Key": s.key})
                    with urllib.request.urlopen(q, timeout=5) as res:
                        return res.status

                before = get()
                self.assertTrue(before["catalog_only"])
                self.assertEqual(len(list(self.root.rglob("*.mp4"))), 1)
                self.assertEqual(post("delete_episode", {"episode": 0, "revision": before["revision"]}), 200)
                until(lambda: not get()["editing"])
                self.assertEqual(get()["episodes"], [dict(index=0, task="示例：把圆柱放到垫子上",
                                                          length=8, duration=.3)], s.catalog_note)
                with av.open(str(next(self.root.rglob("*.mp4")))) as v:
                    decoded = [f.to_ndarray(format="rgb24") for f in v.decode(video=0)]
                self.assertEqual(len(decoded), 8)
                self.assertLess(abs(decoded[0].mean() - 82), 4)
                with self.assertRaises(urllib.error.HTTPError) as stale:
                    post("delete_episode", {"episode": 0, "revision": before["revision"]})
                self.assertEqual(stale.exception.code, 409)
                with self.assertRaises(urllib.error.HTTPError) as forbidden:
                    post("init", {})
                self.assertEqual(forbidden.exception.code, 403)
                # Production station can append after reindexing (not only after zero).
                resumed = self.reopen()
                record(resumed, "继续录一条", 45, 6)
                self.assertEqual([e["length"] for e in resumed.episodes], [6, 8], resumed.result)
            finally:
                server.shutdown()
                thread.join()

    def test_register_settings_checked_with_no_auto_torque_on(self):
        class Bus:
            def __init__(self):
                self.reg = {}
                self.energized = False

            def sync_read(self, key, **_):
                return self.reg.setdefault(key, dict.fromkeys(tele.NAMES, 0)).copy()

            def sync_write(self, key, values, **_):
                self.reg[key] = dict(values)
                if key == "Torque_Enable" and any(values.values()):
                    self.energized = True

            def write(self, key, name, value, **_):
                self.reg[key][name] = value

            def configure_motors(self):
                for k in ("Acceleration", "Maximum_Acceleration"):
                    self.reg[k] = dict.fromkeys(tele.NAMES, 254)

        follower, leader = Bus(), Bus()
        tele._configure(follower, follower=True)
        tele._configure(leader, follower=False)
        self.assertFalse(follower.energized or leader.energized)
        self.assertEqual(follower.reg["D_Coefficient"], dict.fromkeys(tele.NAMES, 32))
        self.assertEqual(follower.reg["Max_Torque_Limit"]["gripper"], 500)
        self.assertNotIn("Max_Torque_Limit", leader.reg)
