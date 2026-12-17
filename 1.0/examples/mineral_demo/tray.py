"""Offline reachability check for a mineral sample tray, with LeRobot 0.5.2."""
from pathlib import Path

import numpy as np
from lerobot.model.kinematics import RobotKinematics

URDF = (Path(__file__).resolve().parents[4] / "lerobot/examples/phone_to_so100"
        / "SO101/so101_new_calib.urdf")
# Hypothetical sample centers in the URDF base frame (meters).
SAMPLES = {"quartz": (0.27, -0.06, 0.10), "mica": (0.27, 0, 0.10),
           "feldspar": (0.27, 0.06, 0.10)}


def check_sample(arm, xyz):
    """Return position residual in mm. Each check starts independently."""
    q = np.zeros(len(arm.joint_names))
    target = np.eye(4)
    target[:3, 3] = xyz
    for _ in range(60):
        pose = arm.forward_kinematics(q)
        error = 1000 * np.linalg.norm(pose[:3, 3] - target[:3, 3])
        if not np.isfinite(error):
            raise ValueError("Non-finite forward kinematics")
        if error <= 0.1:
            return error
        q = arm.inverse_kinematics(q, target, orientation_weight=0.0)
    raise RuntimeError(f"Position did not converge at {xyz}")


if __name__ == "__main__":
    robot = RobotKinematics(str(URDF))
    for name, center in SAMPLES.items():
        print(f"{name}: {check_sample(robot, center):.5f} mm")
