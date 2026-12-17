"""Configuration dataclasses and presets for RMUL launcher auto-alignment simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass
class CameraConfig:
    """Pinhole camera intrinsics, marker geometry, and detection settings."""

    width: int = 640
    height: int = 480
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0
    pixel_noise_std: float = 0.0
    marker_size: float = 0.06  # meters (60 mm ArUco square)
    marker_id: int = 7
    use_real_aruco: bool = False

    @property
    def K(self) -> np.ndarray:
        """Return 3x3 camera intrinsic matrix."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @property
    def dist_coeffs(self) -> np.ndarray:
        """Return zero distortion coefficients for ideal pinhole camera."""
        return np.zeros((4, 1), dtype=float)


@dataclass
class HandEyeConfig:
    """Rigid extrinsic calibration between TCP {E}, camera {C}, tag {T}, and dock {D}."""

    # Camera frame {C} in TCP frame {E}: default coaxial mounted 30 mm above tool tip
    # Since {E} has +Z_E pointing downward, -0.03 along Z_E means 30 mm behind/above tip.
    t_ee_cam: Tuple[float, float, float] = (0.0, 0.0, -0.03)
    rpy_ee_cam: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Docking center {D} in tag frame {T}: identity when marker sits on dock center
    t_tag_dock: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy_tag_dock: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class TargetConfig:
    """Ground-truth pose of launcher ArUco tag {T} in base frame {B}."""

    position: Tuple[float, float, float] = (0.355, 0.048, 0.04)
    rpy: Tuple[float, float, float] = (0.0, 0.0, float(np.deg2rad(35.0)))
    launcher_size: float = 0.14


@dataclass
class ControllerConfig:
    """Visual servoing, hand-eye compensation, and vertical assembly descent settings."""

    mode: str = "hybrid"  # "hybrid" (IBVS + PnP offset + descent) or "pbvs"
    dt: float = 0.02
    hover_height: float = 0.16  # TCP height above dock/tag plane prior to descent (m)
    dock_height: float = 0.0  # final TCP height above dock plane (m)
    ibvs_gain: float = 1.8
    pbvs_pos_gain: float = 2.5
    pbvs_rot_gain: float = 2.5
    max_lin_vel: float = 0.18
    max_ang_vel: float = 1.2
    pixel_tol: float = 1.5
    pos_tol: float = 0.0015
    rot_tol: float = float(np.deg2rad(0.8))
    settle_steps: int = 6
    descent_duration: float = 2.0
    offset_duration: float = 1.2
    pose_ema_alpha: float = 0.35
    enable_search: bool = True


@dataclass
class SimConfig:
    """Top-level simulation configuration."""

    arm_type: str = "6dof"  # "6dof" or "scara"
    max_steps: int = 600
    seed: int = 42
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand_eye: HandEyeConfig = field(default_factory=HandEyeConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)


def make_offset_handeye_config(arm_type: str = "6dof", mode: str = "hybrid") -> SimConfig:
    """Preset with lateral camera-to-TCP offset and tag-to-dock offset."""
    return SimConfig(
        arm_type=arm_type,
        hand_eye=HandEyeConfig(
            t_ee_cam=(0.05, 0.02, -0.03),
            rpy_ee_cam=(0.0, 0.0, 0.0),
            t_tag_dock=(0.02, -0.01, 0.0),
            rpy_tag_dock=(0.0, 0.0, 0.0),
        ),
        controller=ControllerConfig(mode=mode),
    )


def make_scara_config(mode: str = "hybrid") -> SimConfig:
    """Preset configured for the 4-DOF SCARA arm."""
    return SimConfig(
        arm_type="scara",
        controller=ControllerConfig(mode=mode),
    )
