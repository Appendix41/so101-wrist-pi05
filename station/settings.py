"""Hardware paths are site-specific. Importing this module does not open devices."""

import os
from pathlib import Path

NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
PORT = os.getenv("SO101_FOLLOWER_PORT")
WRIST = os.getenv("SO101_WRIST_CAMERA")
CAL = os.getenv("SO101_FOLLOWER_CAL")
LEADER_PORT = os.getenv("SO101_LEADER_PORT")
LEADER_CAL = os.getenv("SO101_LEADER_CAL")


def check_hardware_paths():
    config = {"SO101_FOLLOWER_PORT": PORT, "SO101_LEADER_PORT": LEADER_PORT,
              "SO101_WRIST_CAMERA": WRIST, "SO101_FOLLOWER_CAL": CAL, "SO101_LEADER_CAL": LEADER_CAL}
    missing = [key for key, value in config.items() if not value or not Path(value).is_absolute()
               or not Path(value).exists()]
    if missing:
        raise ValueError("Set existing absolute paths in .env: " + ", ".join(missing))
    if Path(PORT).samefile(LEADER_PORT):
        raise ValueError("Leader and follower must use different ports")
