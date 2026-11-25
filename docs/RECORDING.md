# Record a demonstration · 遥操采集

Use a Linux host, a calibrated SO-101 leader/follower pair, a directly attached V4L2 wrist camera and the [project environment](TRAINING.md#environment). Follow the [official hardware and calibration guide](https://huggingface.co/docs/lerobot/en/so101) for a new arm. Do not reuse another arm's calibration JSON. Stop other processes that hold the serial buses or camera before starting a hardware session.

## 先预览，再接硬件

```bash
python station/preview_catalog.py 8879
```

Open `http://127.0.0.1:8879`. This starts a temporary, two-episode catalog. You can test deletion; motor and recording commands are disabled. Closing the process removes the temporary data. This preview is **not** a policy or simulator.

For the real recorder, set each absolute path in `.env` to your own device or calibration, then:

```bash
cp -n .env.example .env
# Edit .env first: leader/follower ports, their calibrations and the wrist camera.
source .env
python station/server.py --port 8876
```

Open `http://127.0.0.1:8876`. On a remote machine, use a tunnel from your own computer: `ssh -N -L 8876:127.0.0.1:8876 USER@ROBOT_HOST`. The server binds only to loopback; do not expose a robot-control port to the Internet. The default recordings folder is `.local/recordings`; use `LEROBOT_DATASET_ROOT` for another **dedicated** dataset directory.

## 一条示范

1. 摆好物体和容器，对齐主、从臂。点 **初始化** 核对标定，确认腕部画面和状态；此时还不会跟随。
2. 填写本次任务文字并点 **更新**。点 **开始跟随**；两臂最大差值超过 20 个归一化刻度时会拒绝跟随。
3. 等相机测得 27–33 fps、点 **录制**，状态变为“录制中”后再开始动作。按正常节奏完成接近、抓取、移动、释放和退开。
4. 点 **结束保存**，等到列表显示新条目的帧数、时长和任务。失败可用 **丢弃**。下一条从重新摆位开始，复位过程不要录进去。
5. 通过页底 **已录数据** 删除误录；删除会重排后续编号。**停止** 退出跟随、关闭力矩并释放设备。断力矩时臂可能下垂，请预先支撑。

The control loop targets 60 Hz. Only fresh camera frames are recorded; it does not synthesize 30 fps by duplicating frames. Image capture, JPEG preview and dataset writing run independently. The UI reports measured camera cadence and control rate separately. A low measured rate is a reason to check exposure, lighting and USB bandwidth, not to relabel the data.

## Frame contract

| Key | What was recorded |
| :--- | :--- |
| `observation.images.wrist` | RGB, 640 × 480, stored as video at 30 fps |
| `observation.state` | Six measured follower joint positions |
| `action` | Six commanded follower joint positions on that control tick |
| `task` | Instruction text linked through `task_index` |

Joint order: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. Position units are calibrated normalized coordinates: the first five axes range from −100 to 100, the gripper from 0 to 100. They are not degrees or Cartesian offsets.
