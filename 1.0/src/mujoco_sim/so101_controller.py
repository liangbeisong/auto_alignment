"""MuJoCo SO-101 vision (ArUco + IPPE PnP), Jacobian DLS IK, and auto-align/descent FSM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys
from typing import Optional, Tuple

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

# Reuse SE(3), trajectory, and Chaumette IBVS utilities from parent workspace
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from controller import compute_ibvs_interaction_matrix  # noqa: E402
from transforms import blend_tf, inv_tf, make_tf, minimum_jerk, wrap_angle  # noqa: E402


class MJAlignState(str, Enum):
    """Finite-state machine phases for SO-101 MuJoCo visual alignment & assembly."""

    SEARCH = "SEARCH"
    VISUAL_ALIGN = "VISUAL_ALIGN"
    DESCEND = "DESCEND"
    DONE = "DONE"
    RETRACT = "RETRACT"


@dataclass
class MJVisionObs:
    """Detection and PnP estimation from a rendered MuJoCo gripper_cam image."""

    detected: bool
    corners_px: Optional[np.ndarray] = None  # (4, 2) TL, TR, BR, BL
    center_px: Optional[np.ndarray] = None  # (2,)
    yaw_img_rad: float = 0.0
    T_cam_tag: Optional[np.ndarray] = None  # 4x4 in OpenCV camera frame
    reproj_err: float = float("inf")
    hud_bgr: Optional[np.ndarray] = None


class MuJoCoArucoDetector:
    """Extracts ArUco marker corners & 6D PnP pose from MuJoCo RGB camera frames."""

    def __init__(
        self,
        model: mujoco.MjModel,
        cam_name: str = "gripper_cam",
        width: int = 640,
        height: int = 480,
        marker_id: int = 7,
        marker_size: float = 0.042,
    ) -> None:
        self.width = width
        self.height = height
        self.marker_id = marker_id
        self.marker_size = marker_size

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            raise ValueError(f"Camera {cam_name!r} not found in MuJoCo model")
        self.cam_id = cam_id

        fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
        self.fy = height / (2.0 * np.tan(0.5 * fovy_rad))
        self.fx = self.fy
        self.cx = 0.5 * width
        self.cy = 0.5 * height
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.dist = np.zeros((4, 1), dtype=np.float64)

        if hasattr(cv2.aruco, "getPredefinedDictionary"):
            self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._detector = cv2.aruco.ArucoDetector(self._aruco_dict, params)
        else:
            self._aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
            self._detector = None

        h = 0.5 * marker_size
        self.obj_pts = np.array(
            [[-h, +h, 0.0], [+h, +h, 0.0], [+h, -h, 0.0], [-h, -h, 0.0]],
            dtype=np.float64,
        )

    def desired_corners_normalized(self, hover_height: float) -> np.ndarray:
        """Normalized image coordinates (4, 2) when camera is centered at `hover_height`."""
        xn = 0.5 * self.marker_size / max(float(hover_height), 0.05)
        return np.array([[-xn, -xn], [+xn, -xn], [+xn, +xn], [-xn, +xn]], dtype=float)

    def _detect_corners(self, gray: np.ndarray) -> Optional[np.ndarray]:
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            params = cv2.aruco.DetectorParameters_create()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._aruco_dict, parameters=params)
        if ids is None:
            return None
        for c_arr, mid in zip(corners, ids.flatten()):
            if int(mid) == self.marker_id:
                return np.asarray(c_arr, dtype=np.float64).reshape(4, 2)
        return None

    def _solve_pnp(
        self, corners_px: np.ndarray, T_world_cam_cv: np.ndarray
    ) -> Tuple[Optional[np.ndarray], float]:
        ok, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
            self.obj_pts, corners_px, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        candidates = []
        ref_normal = np.array([0.0, 0.0, 1.0], dtype=float)

        if ok and len(rvecs) > 0:
            for idx in range(len(rvecs)):
                rvec = np.asarray(rvecs[idx], dtype=float).reshape(3)
                tvec = np.asarray(tvecs[idx], dtype=float).reshape(3)
                if (
                    not np.all(np.isfinite(rvec))
                    or not np.all(np.isfinite(tvec))
                    or np.linalg.norm(rvec) > 2.0 * np.pi + 0.1
                    or tvec[2] <= 0.01
                ):
                    continue
                R, _ = cv2.Rodrigues(rvec)
                if not np.all(np.isfinite(R)):
                    continue
                T_c_t = make_tf(R, tvec)
                T_w_t = T_world_cam_cv @ T_c_t
                err = float(reproj[idx][0]) if reproj is not None else 0.0
                if not np.isfinite(err):
                    continue
                candidates.append((err, float(np.dot(T_w_t[:3, 2], ref_normal)), T_c_t))

        if not candidates or min(c[0] for c in candidates) > 0.5:
            ok_it, rvecs_it, tvecs_it, reproj_it = cv2.solvePnPGeneric(
                self.obj_pts, corners_px, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok_it and len(rvecs_it) > 0:
                for idx in range(len(rvecs_it)):
                    rvec = np.asarray(rvecs_it[idx], dtype=float).reshape(3)
                    tvec = np.asarray(tvecs_it[idx], dtype=float).reshape(3)
                    if (
                        not np.all(np.isfinite(rvec))
                        or not np.all(np.isfinite(tvec))
                        or np.linalg.norm(rvec) > 2.0 * np.pi + 0.1
                        or tvec[2] <= 0.01
                    ):
                        continue
                    R, _ = cv2.Rodrigues(rvec)
                    if not np.all(np.isfinite(R)):
                        continue
                    T_c_t = make_tf(R, tvec)
                    T_w_t = T_world_cam_cv @ T_c_t
                    err = float(reproj_it[idx][0]) if reproj_it is not None else 0.0
                    candidates.append((err, float(np.dot(T_w_t[:3, 2], ref_normal)), T_c_t))

        if not candidates:
            return None, float("inf")

        candidates.sort(key=lambda item: item[0])
        best = candidates[0]
        if (
            len(candidates) >= 2
            and best[1] < 0.75
            and candidates[1][1] > 0.85
            and candidates[1][0] < 3.0 * max(best[0], 1e-6)
        ):
            best = candidates[1]
        return best[2], best[0]

    def process(
        self,
        rgb: np.ndarray,
        T_world_cam_cv: np.ndarray,
        hover_height: float,
        state_label: str,
        draw_hud: bool = True,
    ) -> MJVisionObs:
        """Detect ArUco ID, estimate PnP pose, and optionally render HUD overlay."""
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners_px = self._detect_corners(gray)

        if corners_px is None:
            obs = MJVisionObs(detected=False)
        else:
            center_px = np.mean(corners_px, axis=0)
            top_edge = corners_px[1] - corners_px[0]
            yaw_img_rad = float(np.arctan2(top_edge[1], top_edge[0]))
            T_cam_tag, reproj_err = self._solve_pnp(corners_px, T_world_cam_cv)
            obs = MJVisionObs(
                detected=True,
                corners_px=corners_px,
                center_px=center_px,
                yaw_img_rad=yaw_img_rad,
                T_cam_tag=T_cam_tag,
                reproj_err=reproj_err,
            )

        if draw_hud:
            out = bgr.copy()
            cx, cy = int(round(self.cx)), int(round(self.cy))
            cv2.line(out, (cx - 18, cy), (cx + 18, cy), (220, 220, 220), 1, cv2.LINE_AA)
            cv2.line(out, (cx, cy - 18), (cx, cy + 18), (220, 220, 220), 1, cv2.LINE_AA)

            des_norm = self.desired_corners_normalized(hover_height)
            des_px = np.column_stack(
                [des_norm[:, 0] * self.fx + self.cx, des_norm[:, 1] * self.fy + self.cy]
            )
            cv2.polylines(out, [np.round(des_px).astype(np.int32)], True, (0, 220, 120), 2, cv2.LINE_AA)

            if obs.detected and obs.corners_px is not None and obs.center_px is not None:
                pts = np.round(obs.corners_px).astype(np.int32)
                cv2.polylines(out, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(out, tuple(pts[0]), 5, (0, 0, 255), -1)
                c_int = tuple(np.round(obs.center_px).astype(np.int32))
                cv2.circle(out, c_int, 4, (255, 180, 0), -1)
                cv2.arrowedLine(out, c_int, (cx, cy), (0, 165, 255), 2, cv2.LINE_AA, tipLength=0.2)

                if obs.T_cam_tag is not None:
                    rvec, _ = cv2.Rodrigues(obs.T_cam_tag[:3, :3])
                    tvec = obs.T_cam_tag[:3, 3].reshape(3, 1)
                    cv2.drawFrameAxes(out, self.K, self.dist, rvec, tvec, 0.55 * self.marker_size, 2)

                err_px = float(np.linalg.norm(obs.center_px - np.array([self.cx, self.cy])))
                z_cm = 100.0 * obs.T_cam_tag[2, 3] if obs.T_cam_tag is not None else 0.0
                hud2 = f"Err:{err_px:5.1f}px | Yaw:{np.rad2deg(obs.yaw_img_rad):+5.1f}deg | Z:{z_cm:4.1f}cm"
            else:
                hud2 = "MARKER NOT IN FOV (SEARCHING)"

            cv2.rectangle(out, (8, 8), (430, 64), (18, 20, 24), -1)
            cv2.putText(out, f"SO-101 | STATE: {state_label}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 180), 2)
            cv2.putText(out, hud2, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
            obs.hud_bgr = out

        return obs


class SO101Kinematics:
    """MuJoCo Jacobian & weighted DLS velocity IK for the 5-DOF SO-101 arm."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "gripper_cam")
        if self.tcp_sid < 0 or self.cam_id < 0:
            raise ValueError("Expected 'gripperframe' site and 'gripper_cam' camera in MuJoCo model")

        self.q_min = model.jnt_range[:5, 0].copy()
        self.q_max = model.jnt_range[:5, 1].copy()
        self.max_qdot = np.array([1.6, 1.5, 1.6, 1.8, 2.2], dtype=float)
        # Top-down hover home pose (~[0.21, 0.0, 0.178 m] above ground)
        self.q_home = np.array([0.0, -0.35, 0.30, np.pi / 2.0 + 0.05, 0.0, 0.55], dtype=float)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def get_tcp_pose(self, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_tcp, R_tcp) of gripperframe in world coordinates."""
        return data.site_xpos[self.tcp_sid].copy(), data.site_xmat[self.tcp_sid].reshape(3, 3).copy()

    def get_cam_pose_cv(self, data: mujoco.MjData) -> np.ndarray:
        """Return 4x4 T_world_cam_cv in OpenCV camera convention (+X right, +Y down, +Z forward)."""
        p_cam = data.cam_xpos[self.cam_id].copy()
        R_mj = data.cam_xmat[self.cam_id].reshape(3, 3)
        R_cv = R_mj @ np.diag([1.0, -1.0, -1.0])
        return make_tf(R_cv, p_cam)

    def get_arm_jacobian(self, data: mujoco.MjData) -> np.ndarray:
        """Return 6x5 geometric Jacobian of gripperframe in world coordinates."""
        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.tcp_sid)
        return np.vstack([self._jacp[:, :5], self._jacr[:, :5]])

    def velocity_ik(
        self,
        data: mujoco.MjData,
        v_6d: np.ndarray,
        q_curr_5: np.ndarray,
        damping: float = 0.025,
        rot_weight: float = 0.65,
    ) -> np.ndarray:
        """Compute joint velocities q_dot (5,) via weighted Damped Least Squares."""
        J = self.get_arm_jacobian(data)
        W = np.diag([1.0, 1.0, 1.0, rot_weight**2, rot_weight**2, rot_weight**2])

        svals = np.linalg.svd(J, compute_uv=False)
        min_sv = float(svals[-1]) if len(svals) > 0 else 0.0
        lam = damping
        if min_sv < 0.03:
            lam = max(damping, 0.07 * (1.0 - (min_sv / 0.03) ** 2) + damping)

        A = J.T @ W @ J + (lam**2) * np.eye(5, dtype=float)
        b = J.T @ W @ np.asarray(v_6d, dtype=float)
        q_dot = np.linalg.solve(A, b)

        # Prevent pushing into saturated joint limits
        for i in range(5):
            if q_curr_5[i] <= self.q_min[i] + 0.01 and q_dot[i] < 0.0:
                q_dot[i] = 0.0
            elif q_curr_5[i] >= self.q_max[i] - 0.01 and q_dot[i] > 0.0:
                q_dot[i] = 0.0

        ratios = np.abs(q_dot) / self.max_qdot
        max_r = float(np.max(ratios))
        if max_r > 1.0:
            q_dot = q_dot / max_r
        return q_dot


class SO101AutoAlignFSM:
    """Closed-loop visual servoing & automatic descent controller for movable QR in MuJoCo."""

    def __init__(
        self,
        kin: SO101Kinematics,
        detector: MuJoCoArucoDetector,
        hover_height: float = 0.145,
        dock_clearance: float = 0.008,
        auto_realign: bool = True,
    ) -> None:
        self.kin = kin
        self.detector = detector
        self.hover_height = hover_height
        self.dock_clearance = dock_clearance
        self.auto_realign = auto_realign

        self.s_star = detector.desired_corners_normalized(hover_height).reshape(-1)
        self.L_star = compute_ibvs_interaction_matrix(
            self.s_star.reshape(4, 2), np.full(4, hover_height, dtype=float)
        )

        self.state = MJAlignState.SEARCH
        self.detect_streak = 0
        self.lost_streak = 0
        self.settle_count = 0
        self.meas_count = 0
        self.search_time = 0.0

        self.T_world_tag_est: Optional[np.ndarray] = None
        self.p_dock_target: Optional[np.ndarray] = None
        self.x_dir_target: Optional[np.ndarray] = None  # horizontal +X_tag direction in world
        self.p_desc_start: Optional[np.ndarray] = None
        self.desc_elapsed = 0.0
        self.desc_duration = 1.8

        self.retract_start_p: Optional[np.ndarray] = None
        self.retract_goal_p: Optional[np.ndarray] = None
        self.retract_elapsed = 0.0
        self.retract_duration = 0.9

        self.locked_mocap_pos: Optional[np.ndarray] = None
        self.locked_mocap_quat: Optional[np.ndarray] = None
        self.done_count = 0

    def trigger_retract(self, p_tcp_curr: np.ndarray) -> None:
        """Retract vertically back to safe hover height and restart search/alignment."""
        self.state = MJAlignState.RETRACT
        self.retract_start_p = p_tcp_curr.copy()
        self.retract_goal_p = np.array(
            [
                float(np.clip(p_tcp_curr[0], 0.15, 0.25)),
                float(np.clip(p_tcp_curr[1], -0.10, 0.10)),
                0.185,
            ],
            dtype=float,
        )
        self.retract_elapsed = 0.0
        self.detect_streak = 0
        self.lost_streak = 0
        self.settle_count = 0
        self.meas_count = 0
        self.T_world_tag_est = None
        self.locked_mocap_pos = None
        self.locked_mocap_quat = None

    def _mocap_moved_significantly(self, data: mujoco.MjData) -> bool:
        if self.locked_mocap_pos is None or self.locked_mocap_quat is None:
            return False
        dp = float(np.linalg.norm(data.mocap_pos[0] - self.locked_mocap_pos))
        R_old = Rotation.from_quat(
            [self.locked_mocap_quat[1], self.locked_mocap_quat[2], self.locked_mocap_quat[3], self.locked_mocap_quat[0]]
        ).as_matrix()
        q_new = data.mocap_quat[0]
        R_new = Rotation.from_quat([q_new[1], q_new[2], q_new[3], q_new[0]]).as_matrix()
        drot = float(np.linalg.norm(Rotation.from_matrix(R_new @ R_old.T).as_rotvec()))
        return dp > 0.012 or drot > np.deg2rad(8.0)

    def _vertical_level_omega(self, T_world_cam_cv: np.ndarray, gain: float = 4.2) -> np.ndarray:
        """Angular velocity keeping optical axis +Z_cam_cv pointing strictly downward [0,0,-1]."""
        z_cam = T_world_cam_cv[:3, 2]
        z_down = np.array([0.0, 0.0, -1.0], dtype=float)
        return gain * np.cross(z_cam, z_down)

    def _ibvs_world_twist(self, obs: MJVisionObs, T_world_cam_cv: np.ndarray) -> np.ndarray:
        assert obs.corners_px is not None
        corners_norm = np.column_stack(
            [
                (obs.corners_px[:, 0] - self.detector.cx) / self.detector.fx,
                (obs.corners_px[:, 1] - self.detector.cy) / self.detector.fy,
            ]
        )
        if obs.T_cam_tag is not None:
            pts_h = np.hstack([self.detector.obj_pts, np.ones((4, 1), dtype=float)])
            depths = np.maximum((obs.T_cam_tag @ pts_h.T).T[:, 2], 0.05)
            z_c = float(np.mean(depths))
        else:
            depths = np.full(4, self.hover_height, dtype=float)
            z_c = self.hover_height

        # Large-yaw safeguard: decouple centering and yaw when |yaw| > 35 deg
        if abs(obs.yaw_img_rad) > np.deg2rad(35.0):
            c_norm = np.mean(corners_norm, axis=0)
            vx = 2.0 * float(c_norm[0]) * z_c
            vy = 2.0 * float(c_norm[1]) * z_c
            vz = 1.8 * (z_c - self.hover_height)
            wz = 1.8 * float(obs.yaw_img_rad)
        else:
            s = corners_norm.reshape(-1)
            L_curr = compute_ibvs_interaction_matrix(corners_norm, depths)
            L_eff = 0.5 * (L_curr + self.L_star)
            # Restrict to controllable 4D camera DOFs [vx, vy, vz, wz] before pseudo-inverse
            L_4 = L_eff[:, [0, 1, 2, 5]]
            v_4 = -2.2 * (np.linalg.pinv(L_4, rcond=1e-3) @ (s - self.s_star))
            vx, vy, vz, wz = float(v_4[0]), float(v_4[1]), float(v_4[2]), float(v_4[3])

        R_wc = T_world_cam_cv[:3, :3]
        v_world = R_wc @ np.array([vx, vy, vz], dtype=float)
        w_yaw_world = R_wc @ np.array([0.0, 0.0, wz], dtype=float)
        w_level = self._vertical_level_omega(T_world_cam_cv)

        v_norm = float(np.linalg.norm(v_world))
        if v_norm > 0.16:
            v_world *= 0.16 / v_norm
        w_world = w_yaw_world + w_level
        w_norm = float(np.linalg.norm(w_world))
        if w_norm > 1.3:
            w_world *= 1.3 / w_norm
        return np.concatenate([v_world, w_world])

    def _update_tag_est(self, obs: MJVisionObs, T_world_cam_cv: np.ndarray) -> None:
        if not obs.detected or obs.T_cam_tag is None:
            return
        self.meas_count += 1
        T_meas = T_world_cam_cv @ obs.T_cam_tag
        if self.T_world_tag_est is None:
            self.T_world_tag_est = T_meas
        else:
            alpha = max(0.06, min(0.35, 1.0 / self.meas_count))
            self.T_world_tag_est = blend_tf(self.T_world_tag_est, T_meas, alpha)

    def step_control(
        self,
        data: mujoco.MjData,
        q_cmd: np.ndarray,
        obs: MJVisionObs,
        dt_ctrl: float,
    ) -> np.ndarray:
        """Advance FSM by one control step and return updated 6D joint position command."""
        q_next = q_cmd.copy()
        p_tcp, _ = self.kin.get_tcp_pose(data)
        T_wc = self.kin.get_cam_pose_cv(data)

        if obs.detected:
            self.detect_streak += 1
            self.lost_streak = 0
            self._update_tag_est(obs, T_wc)
        else:
            self.detect_streak = 0
            self.lost_streak += 1

        # Auto-realign if user moves mocap QR block while DONE or DESCENDING
        if (
            self.auto_realign
            and self.state in (MJAlignState.DONE, MJAlignState.DESCEND)
            and self._mocap_moved_significantly(data)
        ):
            self.trigger_retract(p_tcp)

        if self.state == MJAlignState.RETRACT:
            assert self.retract_start_p is not None and self.retract_goal_p is not None
            self.retract_elapsed += dt_ctrl
            tau = min(1.0, self.retract_elapsed / self.retract_duration)
            s, ds = minimum_jerk(tau)
            p_des = (1.0 - s) * self.retract_start_p + s * self.retract_goal_p
            v_ff = (self.retract_goal_p - self.retract_start_p) * (ds / self.retract_duration)
            v_world = v_ff + 6.0 * (p_des - p_tcp)
            w_world = self._vertical_level_omega(T_wc)
            q_dot = self.kin.velocity_ik(data, np.concatenate([v_world, w_world]), q_next[:5])
            q_next[:5] = np.clip(q_next[:5] + q_dot * dt_ctrl, self.kin.q_min, self.kin.q_max)
            q_next[5] = 0.55
            if tau >= 1.0 and float(np.linalg.norm(self.retract_goal_p - p_tcp)) < 0.015:
                self.state = MJAlignState.SEARCH
                self.search_time = 0.0
                self.detect_streak = 0
            return q_next

        if self.state == MJAlignState.DONE:
            q_next[5] = 0.35
            return q_next

        if self.state == MJAlignState.SEARCH:
            q_next[5] = 0.55
            if self.detect_streak >= 2 and self.T_world_tag_est is not None:
                self.state = MJAlignState.VISUAL_ALIGN
                self.settle_count = 0
                return q_next

            # Smooth pan/radial search pattern at safe hover height
            self.search_time += dt_ctrl
            t = self.search_time
            p_home = np.array([0.21, 0.0, 0.175], dtype=float)
            p_des = p_home + np.array(
                [0.03 * np.sin(1.2 * t), 0.075 * np.sin(0.85 * t), 0.0], dtype=float
            )
            v_world = 4.0 * (p_des - p_tcp)
            v_norm = float(np.linalg.norm(v_world))
            if v_norm > 0.16:
                v_world *= 0.16 / v_norm
            w_world = self._vertical_level_omega(T_wc)
            # Keep camera +X aligned gently with world +X during search
            x_cam = T_wc[:3, 0]
            yaw_err = float(np.arctan2(x_cam[1], x_cam[0]))
            w_world = w_world + np.array([0.0, 0.0, -1.8 * yaw_err], dtype=float)
            q_dot = self.kin.velocity_ik(data, np.concatenate([v_world, w_world]), q_next[:5])
            q_next[:5] = np.clip(q_next[:5] + q_dot * dt_ctrl, self.kin.q_min, self.kin.q_max)
            return q_next

        if self.state == MJAlignState.VISUAL_ALIGN:
            q_next[5] = 0.55
            if not obs.detected:
                if self.lost_streak > 20:
                    self.state = MJAlignState.SEARCH
                return q_next

            assert obs.corners_px is not None and obs.center_px is not None
            v_6d = self._ibvs_world_twist(obs, T_wc)
            q_dot = self.kin.velocity_ik(data, v_6d, q_next[:5])
            q_next[:5] = np.clip(q_next[:5] + q_dot * dt_ctrl, self.kin.q_min, self.kin.q_max)

            des_px = np.column_stack(
                [
                    self.s_star.reshape(4, 2)[:, 0] * self.detector.fx + self.detector.cx,
                    self.s_star.reshape(4, 2)[:, 1] * self.detector.fy + self.detector.cy,
                ]
            )
            center_err = float(
                np.linalg.norm(obs.center_px - np.array([self.detector.cx, self.detector.cy]))
            )
            mean_corner_err = float(np.mean(np.linalg.norm(obs.corners_px - des_px, axis=1)))
            if (
                center_err < 2.2
                and abs(obs.yaw_img_rad) < np.deg2rad(1.5)
                and mean_corner_err < 3.5
                and self.T_world_tag_est is not None
            ):
                self.settle_count += 1
            else:
                self.settle_count = 0

            if self.settle_count >= 5 and self.T_world_tag_est is not None:
                self.p_dock_target = self.T_world_tag_est[:3, 3] + np.array(
                    [0.0, 0.0, self.dock_clearance], dtype=float
                )
                x_proj = self.T_world_tag_est[:2, 0]
                nrm = float(np.linalg.norm(x_proj))
                self.x_dir_target = (
                    np.array([x_proj[0] / nrm, x_proj[1] / nrm, 0.0], dtype=float)
                    if nrm > 1e-4
                    else np.array([1.0, 0.0, 0.0], dtype=float)
                )
                self.p_desc_start = p_tcp.copy()
                self.desc_elapsed = 0.0
                self.locked_mocap_pos = data.mocap_pos[0].copy()
                self.locked_mocap_quat = data.mocap_quat[0].copy()
                self.state = MJAlignState.DESCEND
            return q_next

        if self.state == MJAlignState.DESCEND:
            assert (
                self.p_desc_start is not None
                and self.p_dock_target is not None
                and self.x_dir_target is not None
            )
            self.desc_elapsed += dt_ctrl
            tau = min(1.0, self.desc_elapsed / self.desc_duration)
            s, ds = minimum_jerk(tau)
            p_des = (1.0 - s) * self.p_desc_start + s * self.p_dock_target
            v_ff = (self.p_dock_target - self.p_desc_start) * (ds / self.desc_duration)
            v_world = v_ff + 8.0 * (p_des - p_tcp)

            # Maintain vertical downward orientation + target yaw during descent
            x_cam = T_wc[:3, 0]
            yaw_curr = float(np.arctan2(x_cam[1], x_cam[0]))
            yaw_des = float(np.arctan2(self.x_dir_target[1], self.x_dir_target[0]))
            yaw_err = wrap_angle(yaw_des - yaw_curr)
            w_world = self._vertical_level_omega(T_wc, gain=5.0) + np.array(
                [0.0, 0.0, 5.0 * yaw_err], dtype=float
            )

            q_dot = self.kin.velocity_ik(data, np.concatenate([v_world, w_world]), q_next[:5])
            q_next[:5] = np.clip(q_next[:5] + q_dot * dt_ctrl, self.kin.q_min, self.kin.q_max)
            q_next[5] = 0.55

            pos_err = float(np.linalg.norm(self.p_dock_target - p_tcp))
            if tau >= 1.0 and (pos_err < 0.0018 or self.desc_elapsed >= self.desc_duration + 0.35):
                self.state = MJAlignState.DONE
                self.done_count += 1
            return q_next

        return q_next
