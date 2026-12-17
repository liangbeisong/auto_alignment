"""Forward kinematics, geometric Jacobians, and DLS inverse kinematics for 6-DOF and SCARA arms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np

from transforms import make_tf, pose_error, rot_x, rot_y, rot_z, wrap_angle


class RobotArm(ABC):
    """Base class for simulated robotic arms with geometric Jacobian and DLS IK."""

    name: str
    n_dof: int
    q_min: np.ndarray
    q_max: np.ndarray
    q_dot_max: np.ndarray
    q_home: np.ndarray
    task_mask: np.ndarray  # indices of controllable 6D spatial twist rows

    @abstractmethod
    def fk(
        self, q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[str]]:
        """Compute forward kinematics.

        Returns:
            T_ee: 4x4 TCP transform in base frame {B}
            link_points: (M, 3) polyline points for 3D link visualization
            joint_origins: list of length n_dof with joint origins p_i in {B}
            joint_axes: list of length n_dof with unit joint axes z_i in {B}
            joint_types: list of length n_dof, each 'R' (revolute) or 'P' (prismatic)
        """

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Compute exact 6 x n_dof geometric Jacobian J(q) in base frame {B}.

        v_ee_base = [v_ee_in_B; omega_ee_in_B] = J(q) @ q_dot
        """
        T_ee, _, origins, axes, jtypes = self.fk(q)
        p_ee = T_ee[:3, 3]
        J = np.zeros((6, self.n_dof), dtype=float)
        for i in range(self.n_dof):
            z_i = axes[i]
            if jtypes[i] == "R":
                J[:3, i] = np.cross(z_i, p_ee - origins[i])
                J[3:, i] = z_i
            elif jtypes[i] == "P":
                J[:3, i] = z_i
                J[3:, i] = 0.0
            else:
                raise ValueError(f"Unknown joint type: {jtypes[i]}")
        return J

    def velocity_ik(
        self,
        v_spatial_6d: np.ndarray,
        q: np.ndarray,
        damping: float = 0.02,
        nullspace_gain: float = 0.15,
    ) -> np.ndarray:
        """Compute joint velocities q_dot using Damped Least Squares (DLS) with soft joint-limit avoidance."""
        q = np.asarray(q, dtype=float)
        J_full = self.jacobian(q)
        mask = self.task_mask
        J = J_full[mask, :]
        v = np.asarray(v_spatial_6d, dtype=float)[mask]

        # Adaptive damping near singularities
        svals = np.linalg.svd(J, compute_uv=False)
        min_sv = float(svals[-1]) if len(svals) > 0 else 0.0
        lam = damping
        if min_sv < 0.04:
            lam = max(damping, 0.06 * (1.0 - (min_sv / 0.04) ** 2) + damping)

        m = J.shape[0]
        JJt = J @ J.T + (lam**2) * np.eye(m, dtype=float)
        J_pinv = J.T @ np.linalg.inv(JJt)
        q_dot = J_pinv @ v

        # Nullspace / joint-centering term for redundant DOFs or away from limits
        if nullspace_gain > 0.0:
            q_mid = 0.5 * (self.q_min + self.q_max)
            q_span = np.maximum(0.5 * (self.q_max - self.q_min), 1e-3)
            grad_limit = -(q - q_mid) / (q_span**2)
            N = np.eye(self.n_dof, dtype=float) - J_pinv @ J
            q_dot = q_dot + nullspace_gain * (N @ grad_limit)

        # Prevent driving deeper into saturated joint limits
        for i in range(self.n_dof):
            if q[i] <= self.q_min[i] + 1e-4 and q_dot[i] < 0.0:
                q_dot[i] = 0.0
            elif q[i] >= self.q_max[i] - 1e-4 and q_dot[i] > 0.0:
                q_dot[i] = 0.0

        # Uniform velocity scaling if any joint exceeds q_dot_max
        ratios = np.abs(q_dot) / self.q_dot_max
        max_ratio = float(np.max(ratios))
        if max_ratio > 1.0:
            q_dot = q_dot / max_ratio
        return q_dot

    def ik_dls(
        self,
        T_des: np.ndarray,
        q_init: np.ndarray | None = None,
        max_iter: int = 180,
        pos_tol: float = 1e-5,
        rot_tol: float = 1e-4,
    ) -> Tuple[np.ndarray, bool, float, float]:
        """Iterative DLS numerical IK solver."""
        q = np.array(self.q_home if q_init is None else q_init, dtype=float)
        q = np.clip(q, self.q_min, self.q_max)
        mask = self.task_mask

        pos_err = float("inf")
        rot_err = float("inf")
        for _ in range(max_iter):
            T_curr, _, _, _, _ = self.fk(q)
            e_p, e_o = pose_error(T_curr, T_des)
            e_full = np.concatenate([e_p, e_o])

            # Check convergence on controllable task rows
            pos_mask = [i for i in (0, 1, 2) if i in mask]
            rot_mask = [i for i in (3, 4, 5) if i in mask]
            pos_err = float(np.linalg.norm(e_full[pos_mask])) if pos_mask else 0.0
            rot_err = float(np.linalg.norm(e_full[rot_mask])) if rot_mask else 0.0
            if pos_err < pos_tol and rot_err < rot_tol:
                return q, True, pos_err, rot_err

            J = self.jacobian(q)[mask, :]
            e = e_full[mask]
            lam = 0.015
            dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(len(mask)), e)
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.25:
                dq = dq * (0.25 / max_step)
            q = np.clip(q + dq, self.q_min, self.q_max)

        T_curr, _, _, _, _ = self.fk(q)
        e_p, e_o = pose_error(T_curr, T_des)
        e_full = np.concatenate([e_p, e_o])
        pos_mask = [i for i in (0, 1, 2) if i in mask]
        rot_mask = [i for i in (3, 4, 5) if i in mask]
        pos_err = float(np.linalg.norm(e_full[pos_mask])) if pos_mask else 0.0
        rot_err = float(np.linalg.norm(e_full[rot_mask])) if rot_mask else 0.0
        return q, (pos_err < pos_tol and rot_err < rot_tol), pos_err, rot_err

    def step(self, q: np.ndarray, q_dot: np.ndarray, dt: float) -> np.ndarray:
        """Integrate joint state forward by dt with joint limit clamping."""
        q_next = np.asarray(q, dtype=float) + np.asarray(q_dot, dtype=float) * float(dt)
        return np.clip(q_next, self.q_min, self.q_max)


class SixDofArm(RobotArm):
    """6-DOF articulated arm with Y-X-Z spherical wrist tailored for top-down assembly."""

    def __init__(self) -> None:
        self.name = "6dof"
        self.n_dof = 6
        self.d1 = 0.20
        self.L2 = 0.28
        self.L3 = 0.26
        self.L_tool = 0.10

        self.q_min = np.array(
            [-np.pi, -1.6, -0.3, -2.5, -1.4, -2.0 * np.pi], dtype=float
        )
        self.q_max = np.array(
            [np.pi, 1.8, 2.7, 2.5, 1.4, 2.0 * np.pi], dtype=float
        )
        self.q_dot_max = np.array([2.5, 2.2, 2.5, 3.0, 3.0, 3.5], dtype=float)
        # Home pose places TCP near (0.30, 0.0, 0.34) pointing straight down
        self.q_home = np.array([0.0, 0.16, 1.44, np.pi - 1.60, 0.0, 0.0], dtype=float)
        self.task_mask = np.array([0, 1, 2, 3, 4, 5], dtype=int)

    def fk(
        self, q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[str]]:
        q1, q2, q3, q4, q5, q6 = [float(x) for x in q]

        origins: List[np.ndarray] = []
        axes: List[np.ndarray] = []
        jtypes: List[str] = ["R"] * 6

        # Joint 1: base Z rotation at origin
        T = np.eye(4, dtype=float)
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 2].copy())
        T = T @ make_tf(rot_z(q1), [0.0, 0.0, 0.0])

        # Link 1 -> Shoulder (0, 0, d1)
        p_shoulder = (T @ np.array([0.0, 0.0, self.d1, 1.0]))[:3]
        T = T @ make_tf(np.eye(3), [0.0, 0.0, self.d1])

        # Joint 2: shoulder Y pitch
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 1].copy())
        T = T @ make_tf(rot_y(q2), [0.0, 0.0, 0.0])

        # Link 2 -> Elbow (0, 0, L2)
        T = T @ make_tf(np.eye(3), [0.0, 0.0, self.L2])
        p_elbow = T[:3, 3].copy()

        # Joint 3: elbow Y pitch
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 1].copy())
        T = T @ make_tf(rot_y(q3), [0.0, 0.0, 0.0])

        # Link 3 -> Wrist (0, 0, L3)
        T = T @ make_tf(np.eye(3), [0.0, 0.0, self.L3])
        p_wrist = T[:3, 3].copy()

        # Joint 4: wrist Y pitch
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 1].copy())
        T = T @ make_tf(rot_y(q4), [0.0, 0.0, 0.0])

        # Joint 5: wrist X roll
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 0].copy())
        T = T @ make_tf(rot_x(q5), [0.0, 0.0, 0.0])

        # Joint 6: wrist Z yaw
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 2].copy())
        T = T @ make_tf(rot_z(q6), [0.0, 0.0, 0.0])

        # Fixed tool flange: Rz(pi) so at q1=0, q2+q3+q4=pi, q5=0, q6=0 -> diag(1,-1,-1)
        # Then translate along local +Z (which points downward in world) by L_tool
        T_ee = T @ make_tf(rot_z(np.pi), [0.0, 0.0, 0.0]) @ make_tf(np.eye(3), [0.0, 0.0, self.L_tool])
        p_ee = T_ee[:3, 3].copy()

        link_points = np.vstack(
            [
                np.array([0.0, 0.0, 0.0]),
                p_shoulder,
                p_elbow,
                p_wrist,
                p_ee,
            ]
        )
        return T_ee, link_points, origins, axes, jtypes


class ScaraArm(RobotArm):
    """4-DOF SCARA arm (X, Y, Z, Yaw) common in RoboMaster heavy/engineering robots."""

    def __init__(self) -> None:
        self.name = "scara"
        self.n_dof = 4
        self.z_base = 0.44
        self.L1 = 0.26
        self.L2 = 0.24

        self.q_min = np.array([-2.6, -2.7, 0.0, -2.0 * np.pi], dtype=float)
        self.q_max = np.array([2.6, 2.7, 0.42, 2.0 * np.pi], dtype=float)
        self.q_dot_max = np.array([3.0, 3.0, 0.35, 3.5], dtype=float)
        # Home places TCP near (0.356, -0.031, 0.32), yaw=0
        self.q_home = np.array([0.65, -1.55, 0.12, 0.90], dtype=float)
        self.task_mask = np.array([0, 1, 2, 5], dtype=int)

    def fk(
        self, q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[str]]:
        q1, q2, q3, q4 = [float(x) for x in q]

        origins: List[np.ndarray] = []
        axes: List[np.ndarray] = []
        jtypes: List[str] = ["R", "R", "P", "R"]

        p0 = np.array([0.0, 0.0, 0.0], dtype=float)
        T = make_tf(np.eye(3), [0.0, 0.0, self.z_base])
        p_j1 = T[:3, 3].copy()

        # Joint 1: +Z rotation
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 2].copy())
        T = T @ make_tf(rot_z(q1), [0.0, 0.0, 0.0]) @ make_tf(np.eye(3), [self.L1, 0.0, 0.0])
        p_j2 = T[:3, 3].copy()

        # Joint 2: +Z rotation
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 2].copy())
        T = T @ make_tf(rot_z(q2), [0.0, 0.0, 0.0]) @ make_tf(np.eye(3), [self.L2, 0.0, 0.0])
        p_j3_top = T[:3, 3].copy()

        # Joint 3: Prismatic along -Z in base frame (extension downward)
        origins.append(T[:3, 3].copy())
        axes.append(np.array([0.0, 0.0, -1.0], dtype=float))
        T = T @ make_tf(np.eye(3), [0.0, 0.0, -q3])

        # Joint 4: +Z wrist yaw
        origins.append(T[:3, 3].copy())
        axes.append(T[:3, 2].copy())
        T = T @ make_tf(rot_z(q4), [0.0, 0.0, 0.0])

        # Fixed tool flip Rx(pi) so +Z_E points straight down
        T_ee = T @ make_tf(rot_x(np.pi), [0.0, 0.0, 0.0])
        p_ee = T_ee[:3, 3].copy()

        link_points = np.vstack([p0, p_j1, p_j2, p_j3_top, p_ee])
        return T_ee, link_points, origins, axes, jtypes

    def ik_analytical(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        q_curr: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, bool]:
        """Closed-form analytical IK for 4-DOF SCARA arm.

        Note on yaw: R_base_ee = Rz(q1 + q2 + q4) @ Rx(pi), which matches target yaw
        phi = q1 + q2 + q4 when R_des = Rz(phi) @ Rx(pi).
        """
        r2 = x * x + y * y
        cos_q2 = (r2 - self.L1**2 - self.L2**2) / (2.0 * self.L1 * self.L2)
        if cos_q2 < -1.0 - 1e-6 or cos_q2 > 1.0 + 1e-6:
            return self.q_home.copy(), False
        cos_q2 = float(np.clip(cos_q2, -1.0, 1.0))

        q3 = self.z_base - z
        if q3 < self.q_min[2] - 1e-5 or q3 > self.q_max[2] + 1e-5:
            return self.q_home.copy(), False
        q3 = float(np.clip(q3, self.q_min[2], self.q_max[2]))

        candidates = []
        for sign in (1.0, -1.0):
            q2 = sign * np.arccos(cos_q2)
            k1 = self.L1 + self.L2 * np.cos(q2)
            k2 = self.L2 * np.sin(q2)
            q1 = np.arctan2(y, x) - np.arctan2(k2, k1)
            q4 = wrap_angle(yaw - (q1 + q2))
            if q_curr is not None:
                # Keep continuous wrist angle near q_curr[3]
                q4 = q_curr[3] + wrap_angle(q4 - q_curr[3])
            q_cand = np.array([wrap_angle(q1), q2, q3, q4], dtype=float)
            if np.all(q_cand >= self.q_min - 1e-5) and np.all(q_cand <= self.q_max + 1e-5):
                candidates.append(np.clip(q_cand, self.q_min, self.q_max))

        if not candidates:
            return self.q_home.copy(), False
        if q_curr is None:
            return candidates[0], True
        best = min(candidates, key=lambda qc: float(np.linalg.norm(qc - q_curr)))
        return best, True


def create_arm(arm_type: str) -> RobotArm:
    """Factory function returning SixDofArm or ScaraArm."""
    key = arm_type.strip().lower()
    if key == "6dof":
        return SixDofArm()
    if key == "scara":
        return ScaraArm()
    raise ValueError(f"Unsupported arm_type: {arm_type!r} (expected '6dof' or 'scara')")
