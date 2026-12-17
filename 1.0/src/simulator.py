"""Closed-loop simulation runner and ground-truth docking metric evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from config import SimConfig
from controller import AlignState, AutoAlignController
from kinematics import RobotArm, create_arm
from transforms import inv_tf, make_tf, rpy_to_rot, wrap_angle
from vision import VirtualCamera


@dataclass
class StepRecord:
    """Logged telemetry for a single simulation step."""

    t: float
    state: AlignState
    q: np.ndarray
    link_points: np.ndarray
    T_base_ee: np.ndarray
    T_base_cam: np.ndarray
    detected: bool
    center_err_px: float
    mean_corner_err_px: float
    dock_xy_err_m: float
    dock_z_err_m: float
    dock_yaw_err_rad: float
    dock_tilt_err_rad: float
    frame_bgr: Optional[np.ndarray] = None


@dataclass
class SimResult:
    """Complete simulation trajectory, rendered frames, and summary metrics."""

    config: SimConfig
    arm: RobotArm
    T_base_tag_gt: np.ndarray
    T_base_dock_gt: np.ndarray
    records: List[StepRecord]
    success: bool
    phase_times: Dict[str, float]
    final_metrics: Dict[str, float]


class AssemblySimulator:
    """Runs the closed-loop kinematics + vision + visual-servoing assembly simulation."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.arm = create_arm(config.arm_type)
        self.camera = VirtualCamera(config.camera)
        self.controller = AutoAlignController(
            self.arm,
            self.camera,
            config.camera,
            config.hand_eye,
            config.controller,
        )
        self.T_ee_cam = self.controller.T_ee_cam
        self.T_tag_dock = self.controller.T_tag_dock
        self.T_base_tag_gt = make_tf(
            rpy_to_rot(config.target.rpy), config.target.position
        )
        self.T_base_dock_gt = self.T_base_tag_gt @ self.T_tag_dock
        self.rng = np.random.default_rng(config.seed)

    def _evaluate_dock_errors(self, T_base_ee: np.ndarray) -> tuple[float, float, float, float]:
        """Compute ground-truth TCP errors in the launcher docking frame {D}."""
        T_dock_ee = inv_tf(self.T_base_dock_gt) @ T_base_ee
        xy_err = float(np.hypot(T_dock_ee[0, 3], T_dock_ee[1, 3]))
        z_err = float(abs(T_dock_ee[2, 3] - self.config.controller.dock_height))

        # +Z_E should point opposite +Z_D (along -Z_D = [0, 0, -1] in {D})
        cos_tilt = float(np.clip(-T_dock_ee[2, 2], -1.0, 1.0))
        tilt_err = float(np.arccos(cos_tilt))

        # +X_E aligns with +X_D when yaw error is zero
        yaw_err = float(abs(wrap_angle(np.arctan2(T_dock_ee[1, 0], T_dock_ee[0, 0]))))
        return xy_err, z_err, yaw_err, tilt_err

    def run(
        self,
        q_init: Optional[np.ndarray] = None,
        render_frames: bool = False,
        render_stride: int = 2,
    ) -> SimResult:
        """Execute simulation until DONE, FAILED, or max_steps."""
        q = (
            self.arm.q_home.copy()
            if q_init is None
            else np.clip(np.asarray(q_init, dtype=float), self.arm.q_min, self.arm.q_max)
        )
        dt = self.config.controller.dt
        des_norm = self.controller.s_star.reshape(4, 2)
        des_px = np.column_stack(
            [
                des_norm[:, 0] * self.config.camera.fx + self.config.camera.cx,
                des_norm[:, 1] * self.config.camera.fy + self.config.camera.cy,
            ]
        )
        img_center = np.array([self.config.camera.cx, self.config.camera.cy], dtype=float)

        records: List[StepRecord] = []
        phase_times: Dict[str, float] = {}
        prev_state: Optional[AlignState] = None

        for step_idx in range(self.config.max_steps):
            t = step_idx * dt
            T_base_ee, link_pts, _, _, _ = self.arm.fk(q)
            T_base_cam = T_base_ee @ self.T_ee_cam

            should_render = render_frames and (step_idx % max(1, render_stride) == 0)
            obs = self.camera.observe(
                T_base_ee=T_base_ee,
                T_ee_cam=self.T_ee_cam,
                T_base_tag_gt=self.T_base_tag_gt,
                T_tag_dock=self.T_tag_dock,
                T_base_tag_prior=self.controller.T_base_tag_est,
                launcher_size=self.config.target.launcher_size,
                hover_height_cam=self.controller.hover_height_cam,
                state_label=self.controller.state.value,
                render=should_render,
                rng=self.rng,
            )

            if obs.detected and obs.corners_px is not None and obs.center_px is not None:
                center_err_px = float(np.linalg.norm(obs.center_px - img_center))
                mean_corner_err_px = float(np.mean(np.linalg.norm(obs.corners_px - des_px, axis=1)))
            else:
                center_err_px = float("nan")
                mean_corner_err_px = float("nan")

            q_dot = self.controller.compute_control(q, T_base_ee, obs)
            cur_state = self.controller.state
            if cur_state != prev_state:
                phase_times.setdefault(cur_state.value, t)
                prev_state = cur_state

            xy_err, z_err, yaw_err, tilt_err = self._evaluate_dock_errors(T_base_ee)
            records.append(
                StepRecord(
                    t=t,
                    state=cur_state,
                    q=q.copy(),
                    link_points=link_pts.copy(),
                    T_base_ee=T_base_ee.copy(),
                    T_base_cam=T_base_cam.copy(),
                    detected=obs.detected,
                    center_err_px=center_err_px,
                    mean_corner_err_px=mean_corner_err_px,
                    dock_xy_err_m=xy_err,
                    dock_z_err_m=z_err,
                    dock_yaw_err_rad=yaw_err,
                    dock_tilt_err_rad=tilt_err,
                    frame_bgr=obs.image_bgr,
                )
            )

            if cur_state == AlignState.DONE:
                if render_frames and obs.image_bgr is None:
                    obs_final = self.camera.observe(
                        T_base_ee=T_base_ee,
                        T_ee_cam=self.T_ee_cam,
                        T_base_tag_gt=self.T_base_tag_gt,
                        T_tag_dock=self.T_tag_dock,
                        T_base_tag_prior=self.controller.T_base_tag_est,
                        launcher_size=self.config.target.launcher_size,
                        hover_height_cam=self.controller.hover_height_cam,
                        state_label=cur_state.value,
                        render=True,
                        rng=self.rng,
                    )
                    records[-1].frame_bgr = obs_final.image_bgr
                break
            if cur_state == AlignState.FAILED:
                break

            q = self.arm.step(q, q_dot, dt)

        last = records[-1]
        success = last.state == AlignState.DONE
        final_metrics = {
            "total_time_s": float(last.t),
            "steps": float(len(records)),
            "dock_xy_err_mm": float(last.dock_xy_err_m * 1000.0),
            "dock_z_err_mm": float(last.dock_z_err_m * 1000.0),
            "dock_yaw_err_deg": float(np.rad2deg(last.dock_yaw_err_rad)),
            "dock_tilt_err_deg": float(np.rad2deg(last.dock_tilt_err_rad)),
        }
        return SimResult(
            config=self.config,
            arm=self.arm,
            T_base_tag_gt=self.T_base_tag_gt,
            T_base_dock_gt=self.T_base_dock_gt,
            records=records,
            success=success,
            phase_times=phase_times,
            final_metrics=final_metrics,
        )
