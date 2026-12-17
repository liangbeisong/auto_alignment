"""Rigid-body SE(3) transforms, twist adjoints, and smooth trajectory utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def rot_x(theta: float) -> np.ndarray:
    """3x3 rotation matrix around X axis."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_y(theta: float) -> np.ndarray:
    """3x3 rotation matrix around Y axis."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rot_z(theta: float) -> np.ndarray:
    """3x3 rotation matrix around Z axis."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rpy_to_rot(rpy: Tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Convert extrinsic XYZ (roll, pitch, yaw) radians to a 3x3 rotation matrix."""
    return Rotation.from_euler("xyz", rpy, degrees=False).as_matrix()


def rot_to_rpy(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to extrinsic XYZ (roll, pitch, yaw) radians."""
    return Rotation.from_matrix(R).as_euler("xyz", degrees=False)


def make_tf(R: np.ndarray, t: Tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Construct a 4x4 homogeneous transform from 3x3 rotation R and 3D translation t."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv_tf(T: np.ndarray) -> np.ndarray:
    """Compute exact inverse of a 4x4 SE(3) transform."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=float)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def skew(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric matrix [v]_x such that [v]_x u = v x u."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=float,
    )


def pose_error(T_curr: np.ndarray, T_des: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 6D pose error (e_p, e_o) expressed in the base frame {B}.

    A proportional spatial velocity command v_b = [kp * e_p, kr * e_o] drives T_curr -> T_des.
    """
    e_p = T_des[:3, 3] - T_curr[:3, 3]
    R_err = T_des[:3, :3] @ T_curr[:3, :3].T
    e_o = Rotation.from_matrix(R_err).as_rotvec()
    return e_p, e_o


def interpolate_tf(T_start: np.ndarray, T_end: np.ndarray, s: float) -> np.ndarray:
    """Geodesic SE(3) interpolation between T_start (s=0) and T_end (s=1)."""
    s = float(np.clip(s, 0.0, 1.0))
    p = (1.0 - s) * T_start[:3, 3] + s * T_end[:3, 3]
    R_rel = T_end[:3, :3] @ T_start[:3, :3].T
    rotvec = Rotation.from_matrix(R_rel).as_rotvec()
    R = Rotation.from_rotvec(s * rotvec).as_matrix() @ T_start[:3, :3]
    return make_tf(R, p)


def blend_tf(T_old: np.ndarray, T_new: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average blend on SE(3): alpha=1 picks T_new, alpha=0 keeps T_old."""
    return interpolate_tf(T_old, T_new, alpha)


def minimum_jerk(tau: float) -> Tuple[float, float]:
    """Return (s, ds_dtau) for a minimum-jerk profile over normalized time tau in [0, 1]."""
    tau = float(np.clip(tau, 0.0, 1.0))
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    ds = 30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
    return float(s), float(ds)


def cam_twist_to_ee_base_twist(
    v_c: np.ndarray, T_base_ee: np.ndarray, T_ee_cam: np.ndarray
) -> np.ndarray:
    """Convert camera-frame spatial twist v_c = [v_cam; omega_cam] into TCP spatial twist
    expressed in the base frame {B}: v_ee_base = [v_ee_in_B; omega_ee_in_B].

    Derivation:
      Since {E} and {C} are rigidly attached, omega_b = R_bc @ omega_c.
      The linear velocity of origin E in {B} is:
        v_ee_b = v_cam_b + omega_b x (p_ee - p_cam)
               = R_bc @ v_c[:3] + (R_be @ p_ec) x omega_b
    """
    R_be = T_base_ee[:3, :3]
    p_ec = T_ee_cam[:3, 3]
    R_bc = R_be @ T_ee_cam[:3, :3]

    v_cam_b = R_bc @ v_c[:3]
    omega_b = R_bc @ v_c[3:]
    r_ec_b = R_be @ p_ec
    v_ee_b = v_cam_b + np.cross(r_ec_b, omega_b)
    return np.concatenate([v_ee_b, omega_b])


def dock_ee_tf(height: float) -> np.ndarray:
    """Desired TCP frame {E} expressed in docking frame {D} at height `height` above dock.

    {D} has +Z_D pointing upward (outward normal); {E} has +Z_E pointing downward
    (Rx(pi): diag(1, -1, -1)) and lies at +height along +Z_D.
    """
    R_dock_ee = np.diag([1.0, -1.0, -1.0])
    return make_tf(R_dock_ee, [0.0, 0.0, float(height)])
