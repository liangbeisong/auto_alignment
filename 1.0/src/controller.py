"""Visual servoing (IBVS + PBVS) and vertical assembly descent state machine."""

from __future__ import annotations

from enum import Enum
from typing import Optional

import numpy as np

from config import CameraConfig, ControllerConfig, HandEyeConfig
from kinematics import RobotArm
from transforms import (
    blend_tf,
    cam_twist_to_ee_base_twist,
    dock_ee_tf,
    interpolate_tf,
    make_tf,
    minimum_jerk,
    pose_error,
    rpy_to_rot,
)
from vision import VirtualCamera, VisionObservation


class AlignState(str, Enum):
    """Finite-state machine phases for RMUL launcher auto-alignment."""

    SEARCH = "SEARCH"
    VISUAL_ALIGN = "VISUAL_ALIGN"
    OFFSET_COMPENSATE = "OFFSET_COMPENSATE"
    DESCEND_ASSEMBLE = "DESCEND_ASSEMBLE"
    DONE = "DONE"
    FAILED = "FAILED"


def compute_ibvs_interaction_matrix(
    corners_norm: np.ndarray, depths: np.ndarray
) -> np.ndarray:
    """Compute 8x6 Chaumette image interaction matrix L_s for 4 normalized image points.

    Args:
        corners_norm: (4, 2) normalized coordinates (x, y) = ((u-cx)/fx, (v-cy)/fy)
        depths: (4,) positive Z_c depths of each corner in camera frame
    Returns:
        L_s: (8, 6) matrix satisfying s_dot = L_s @ v_cam
    """
    L = np.zeros((8, 6), dtype=float)
    for i in range(4):
        x, y = float(corners_norm[i, 0]), float(corners_norm[i, 1])
        z = max(float(depths[i]), 0.03)
        r = 2 * i
        L[r, :] = [-1.0 / z, 0.0, x / z, x * y, -(1.0 + x * x), y]
        L[r + 1, :] = [0.0, -1.0 / z, y / z, 1.0 + y * y, -x * y, -x]
    return L


class AutoAlignController:
    """State-machine controller combining IBVS/PBVS alignment, hand-eye compensation, and descent."""

    def __init__(
        self,
        arm: RobotArm,
        camera: VirtualCamera,
        cam_cfg: CameraConfig,
        hand_eye_cfg: HandEyeConfig,
        ctrl_cfg: ControllerConfig,
    ) -> None:
        self.arm = arm
        self.camera = camera
        self.cam_cfg = cam_cfg
        self.hand_eye_cfg = hand_eye_cfg
        self.ctrl_cfg = ctrl_cfg

        self.T_ee_cam = make_tf(
            rpy_to_rot(hand_eye_cfg.rpy_ee_cam), hand_eye_cfg.t_ee_cam
        )
        self.T_tag_dock = make_tf(
            rpy_to_rot(hand_eye_cfg.rpy_tag_dock), hand_eye_cfg.t_tag_dock
        )

        # Hover height of camera optical center when TCP is coaxial or centered over tag
        self.hover_height_cam = max(
            0.12, float(ctrl_cfg.hover_height - self.T_ee_cam[2, 3])
        )
        self.s_star = self.camera.desired_corners_normalized(self.hover_height_cam).reshape(-1)
        self.L_star = compute_ibvs_interaction_matrix(
            self.s_star.reshape(4, 2),
            np.full(4, self.hover_height_cam, dtype=float),
        )

        # Home pose for search reference
        T_home, _, _, _, _ = self.arm.fk(self.arm.q_home)
        self.T_home = T_home

        # Runtime state
        self.state = AlignState.SEARCH
        self.T_base_tag_est: Optional[np.ndarray] = None
        self.T_base_tag_locked: Optional[np.ndarray] = None
        self.meas_count = 0
        self.detect_streak = 0
        self.lost_streak = 0
        self.settle_count = 0
        self.search_time = 0.0

        self.T_offset_start: Optional[np.ndarray] = None
        self.T_offset_goal: Optional[np.ndarray] = None
        self.offset_elapsed = 0.0

        self.T_desc_start: Optional[np.ndarray] = None
        self.T_desc_goal: Optional[np.ndarray] = None
        self.desc_elapsed = 0.0

    def _clamp_spatial_twist(self, v_6d: np.ndarray) -> np.ndarray:
        """Clamp linear and angular norms of a 6D spatial twist."""
        out = v_6d.copy()
        v_norm = float(np.linalg.norm(out[:3]))
        if v_norm > self.ctrl_cfg.max_lin_vel:
            out[:3] *= self.ctrl_cfg.max_lin_vel / v_norm
        w_norm = float(np.linalg.norm(out[3:]))
        if w_norm > self.ctrl_cfg.max_ang_vel:
            out[3:] *= self.ctrl_cfg.max_ang_vel / w_norm
        return out

    def _controllable_error_norms(self, T_curr: np.ndarray, T_des: np.ndarray) -> tuple[float, float]:
        """Return (pos_err_norm, rot_err_norm) restricted to the arm's controllable DOFs."""
        e_p, e_o = pose_error(T_curr, T_des)
        e_full = np.concatenate([e_p, e_o])
        mask = set(int(i) for i in self.arm.task_mask)
        pos_idx = [i for i in (0, 1, 2) if i in mask]
        rot_idx = [i for i in (3, 4, 5) if i in mask]
        pos_err = float(np.linalg.norm(e_full[pos_idx])) if pos_idx else 0.0
        rot_err = float(np.linalg.norm(e_full[rot_idx])) if rot_idx else 0.0
        return pos_err, rot_err

    def _update_tag_estimate(self, T_base_ee: np.ndarray, obs: VisionObservation) -> None:
        """Update base-frame SE(3) progressive filter of stationary launcher tag pose."""
        if not obs.detected or obs.T_cam_tag is None:
            return
        self.meas_count += 1
        T_base_tag_meas = T_base_ee @ self.T_ee_cam @ obs.T_cam_tag
        if self.T_base_tag_est is None:
            self.T_base_tag_est = T_base_tag_meas
        else:
            alpha = max(0.03, min(self.ctrl_cfg.pose_ema_alpha, 1.0 / self.meas_count))
            self.T_base_tag_est = blend_tf(self.T_base_tag_est, T_base_tag_meas, alpha)

    def _search_twist(self, T_base_ee: np.ndarray) -> np.ndarray:
        """Generate planar Lissajous sweep around home pose when marker is outside FOV."""
        self.search_time += self.ctrl_cfg.dt
        t = self.search_time
        amp_x = 0.08 * min(1.0, 0.35 + 0.15 * t)
        amp_y = 0.09 * min(1.0, 0.35 + 0.15 * t)
        dx = amp_x * np.sin(1.1 * t)
        dy = amp_y * np.sin(1.7 * t)
        p_des = self.T_home[:3, 3] + np.array([dx, dy, 0.0], dtype=float)
        T_des = make_tf(self.T_home[:3, :3], p_des)
        e_p, e_o = pose_error(T_base_ee, T_des)
        return self._clamp_spatial_twist(np.concatenate([2.5 * e_p, 2.5 * e_o]))

    def _ibvs_camera_twist(self, obs: VisionObservation) -> np.ndarray:
        """Compute 6D camera-frame velocity v_c = [vx, vy, vz, wx, wy, wz] for IBVS centering."""
        assert obs.corners_px is not None
        corners_norm = np.column_stack(
            [
                (obs.corners_px[:, 0] - self.cam_cfg.cx) / self.cam_cfg.fx,
                (obs.corners_px[:, 1] - self.cam_cfg.cy) / self.cam_cfg.fy,
            ]
        )

        # Estimate corner depths in camera frame from PnP if available, else fallback to hover height
        if obs.T_cam_tag is not None:
            obj_pts = self.camera.marker_object_points(self.cam_cfg.marker_size)
            pts_h = np.hstack([obj_pts, np.ones((4, 1), dtype=float)])
            depths = (obs.T_cam_tag @ pts_h.T).T[:, 2]
            depths = np.maximum(depths, 0.04)
            z_center = float(np.mean(depths))
        else:
            depths = np.full(4, self.hover_height_cam, dtype=float)
            z_center = self.hover_height_cam

        # Chaumette large-yaw safeguard: decouple yaw & center when yaw > 35 deg
        if abs(obs.yaw_img_rad) > np.deg2rad(35.0):
            c_norm = np.mean(corners_norm, axis=0)
            g = self.ctrl_cfg.ibvs_gain
            vx = g * float(c_norm[0]) * z_center
            vy = g * float(c_norm[1]) * z_center
            vz = g * (z_center - self.hover_height_cam)
            wz = 1.6 * float(obs.yaw_img_rad)
            return np.array([vx, vy, vz, 0.0, 0.0, wz], dtype=float)

        s = corners_norm.reshape(-1)
        L_curr = compute_ibvs_interaction_matrix(corners_norm, depths)
        L_eff = 0.5 * (L_curr + self.L_star)

        if self.arm.n_dof == 4:
            # Restrict camera twist to controllable [vx, vy, vz, wz] BEFORE pseudo-inverse
            cols = [0, 1, 2, 5]
            L_sub = L_eff[:, cols]
            v_sub = -self.ctrl_cfg.ibvs_gain * (np.linalg.pinv(L_sub, rcond=1e-3) @ (s - self.s_star))
            v_c = np.array([v_sub[0], v_sub[1], v_sub[2], 0.0, 0.0, v_sub[3]], dtype=float)
        else:
            v_c = -self.ctrl_cfg.ibvs_gain * (np.linalg.pinv(L_eff, rcond=1e-3) @ (s - self.s_star))
        return v_c

    def _track_trajectory_twist(
        self,
        T_base_ee: np.ndarray,
        T_start: np.ndarray,
        T_goal: np.ndarray,
        elapsed: float,
        duration: float,
        kp: float,
        kr: float,
    ) -> tuple[np.ndarray, float]:
        """Compute minimum-jerk feedforward + closed-loop Cartesian feedback twist."""
        tau = min(1.0, elapsed / max(duration, 1e-3))
        s, ds = minimum_jerk(tau)
        T_des = interpolate_tf(T_start, T_goal, s)
        e_p_tot, e_o_tot = pose_error(T_start, T_goal)
        v_ff = np.concatenate([e_p_tot, e_o_tot]) * (ds / max(duration, 1e-3))
        e_p, e_o = pose_error(T_base_ee, T_des)
        v_fb = np.concatenate([kp * e_p, kr * e_o])
        return self._clamp_spatial_twist(v_ff + v_fb), tau

    def compute_control(
        self, q: np.ndarray, T_base_ee: np.ndarray, obs: VisionObservation
    ) -> np.ndarray:
        """Advance state machine by one control step and return joint velocity command q_dot."""
        if obs.detected:
            self.detect_streak += 1
            self.lost_streak = 0
            self._update_tag_estimate(T_base_ee, obs)
        else:
            self.detect_streak = 0
            self.lost_streak += 1

        if self.state == AlignState.DONE or self.state == AlignState.FAILED:
            return np.zeros(self.arm.n_dof, dtype=float)

        # 1. SEARCH: Wait for marker lock or sweep planar search pattern
        if self.state == AlignState.SEARCH:
            if self.detect_streak >= 2 and self.T_base_tag_est is not None:
                self.state = AlignState.VISUAL_ALIGN
                self.settle_count = 0
            else:
                if not self.ctrl_cfg.enable_search:
                    return np.zeros(self.arm.n_dof, dtype=float)
                v_ee = self._search_twist(T_base_ee)
                return self.arm.velocity_ik(v_ee, q)

        # 2. VISUAL_ALIGN: Either IBVS centering ("hybrid") or closed-loop PnP hover ("pbvs")
        if self.state == AlignState.VISUAL_ALIGN:
            if not obs.detected:
                if self.lost_streak > 25:
                    self.state = AlignState.SEARCH if self.ctrl_cfg.enable_search else AlignState.FAILED
                return np.zeros(self.arm.n_dof, dtype=float)

            if self.ctrl_cfg.mode == "pbvs":
                assert self.T_base_tag_est is not None
                T_pre = (
                    self.T_base_tag_est
                    @ self.T_tag_dock
                    @ dock_ee_tf(self.ctrl_cfg.hover_height)
                )
                e_p, e_o = pose_error(T_base_ee, T_pre)
                v_ee = self._clamp_spatial_twist(
                    np.concatenate(
                        [self.ctrl_cfg.pbvs_pos_gain * e_p, self.ctrl_cfg.pbvs_rot_gain * e_o]
                    )
                )
                pos_err, rot_err = self._controllable_error_norms(T_base_ee, T_pre)
                if pos_err < self.ctrl_cfg.pos_tol and rot_err < self.ctrl_cfg.rot_tol:
                    self.settle_count += 1
                else:
                    self.settle_count = 0

                if self.settle_count >= self.ctrl_cfg.settle_steps:
                    self.T_base_tag_locked = self.T_base_tag_est.copy()
                    self.T_desc_start = T_base_ee.copy()
                    self.T_desc_goal = (
                        self.T_base_tag_locked
                        @ self.T_tag_dock
                        @ dock_ee_tf(self.ctrl_cfg.dock_height)
                    )
                    self.desc_elapsed = 0.0
                    self.state = AlignState.DESCEND_ASSEMBLE
                    return np.zeros(self.arm.n_dof, dtype=float)
                return self.arm.velocity_ik(v_ee, q)

            # Hybrid mode: IBVS camera centering
            assert obs.corners_px is not None and obs.center_px is not None
            v_c = self._ibvs_camera_twist(obs)
            v_ee = self._clamp_spatial_twist(
                cam_twist_to_ee_base_twist(v_c, T_base_ee, self.T_ee_cam)
            )

            # Check convergence in image space
            des_px = np.column_stack(
                [
                    self.s_star.reshape(4, 2)[:, 0] * self.cam_cfg.fx + self.cam_cfg.cx,
                    self.s_star.reshape(4, 2)[:, 1] * self.cam_cfg.fy + self.cam_cfg.cy,
                ]
            )
            mean_corner_err = float(np.mean(np.linalg.norm(obs.corners_px - des_px, axis=1)))
            center_err = float(
                np.linalg.norm(obs.center_px - np.array([self.cam_cfg.cx, self.cam_cfg.cy]))
            )

            if self.arm.n_dof == 4:
                # 4-DOF SCARA cannot pitch/roll camera; converge on center + yaw (+ scale)
                aligned = (
                    center_err < self.ctrl_cfg.pixel_tol
                    and abs(obs.yaw_img_rad) < self.ctrl_cfg.rot_tol
                    and mean_corner_err < max(2.5 * self.ctrl_cfg.pixel_tol, 3.0)
                )
            else:
                aligned = mean_corner_err < self.ctrl_cfg.pixel_tol

            if aligned and self.T_base_tag_est is not None:
                self.settle_count += 1
            else:
                self.settle_count = 0

            if self.settle_count >= self.ctrl_cfg.settle_steps:
                assert self.T_base_tag_est is not None
                self.T_base_tag_locked = self.T_base_tag_est.copy()
                self.T_offset_goal = (
                    self.T_base_tag_locked
                    @ self.T_tag_dock
                    @ dock_ee_tf(self.ctrl_cfg.hover_height)
                )
                pos_err, rot_err = self._controllable_error_norms(
                    T_base_ee, self.T_offset_goal
                )
                if pos_err < self.ctrl_cfg.pos_tol and rot_err < self.ctrl_cfg.rot_tol:
                    # Coaxial camera already aligned TCP over dock
                    self.T_desc_start = T_base_ee.copy()
                    self.T_desc_goal = (
                        self.T_base_tag_locked
                        @ self.T_tag_dock
                        @ dock_ee_tf(self.ctrl_cfg.dock_height)
                    )
                    self.desc_elapsed = 0.0
                    self.state = AlignState.DESCEND_ASSEMBLE
                else:
                    self.T_offset_start = T_base_ee.copy()
                    self.offset_elapsed = 0.0
                    self.state = AlignState.OFFSET_COMPENSATE
                return np.zeros(self.arm.n_dof, dtype=float)

            return self.arm.velocity_ik(v_ee, q)

        # 3. OFFSET_COMPENSATE: Move smoothly from camera-centered pose to TCP-over-dock hover pose
        if self.state == AlignState.OFFSET_COMPENSATE:
            assert self.T_offset_start is not None and self.T_offset_goal is not None
            self.offset_elapsed += self.ctrl_cfg.dt
            v_ee, tau = self._track_trajectory_twist(
                T_base_ee,
                self.T_offset_start,
                self.T_offset_goal,
                self.offset_elapsed,
                self.ctrl_cfg.offset_duration,
                kp=6.0,
                kr=6.0,
            )
            pos_err, rot_err = self._controllable_error_norms(T_base_ee, self.T_offset_goal)
            if tau >= 1.0 and (
                (pos_err < self.ctrl_cfg.pos_tol and rot_err < self.ctrl_cfg.rot_tol)
                or self.offset_elapsed >= self.ctrl_cfg.offset_duration + 0.3
            ):
                assert self.T_base_tag_locked is not None
                self.T_desc_start = T_base_ee.copy()
                self.T_desc_goal = (
                    self.T_base_tag_locked
                    @ self.T_tag_dock
                    @ dock_ee_tf(self.ctrl_cfg.dock_height)
                )
                self.desc_elapsed = 0.0
                self.state = AlignState.DESCEND_ASSEMBLE
                return np.zeros(self.arm.n_dof, dtype=float)
            return self.arm.velocity_ik(v_ee, q)

        # 4. DESCEND_ASSEMBLE: Smooth vertical descent along docking normal onto launcher
        if self.state == AlignState.DESCEND_ASSEMBLE:
            assert self.T_desc_start is not None and self.T_desc_goal is not None
            self.desc_elapsed += self.ctrl_cfg.dt
            v_ee, tau = self._track_trajectory_twist(
                T_base_ee,
                self.T_desc_start,
                self.T_desc_goal,
                self.desc_elapsed,
                self.ctrl_cfg.descent_duration,
                kp=7.5,
                kr=7.5,
            )
            pos_err, rot_err = self._controllable_error_norms(T_base_ee, self.T_desc_goal)
            if tau >= 1.0 and (
                (pos_err < 0.0008 and rot_err < np.deg2rad(0.5))
                or self.desc_elapsed >= self.ctrl_cfg.descent_duration + 0.4
            ):
                self.state = AlignState.DONE
                return np.zeros(self.arm.n_dof, dtype=float)
            return self.arm.velocity_ik(v_ee, q)

        return np.zeros(self.arm.n_dof, dtype=float)
