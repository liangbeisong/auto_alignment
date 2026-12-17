"""Virtual pinhole camera, perspective ArUco renderer, and IPPE_SQUARE PnP pose estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config import CameraConfig
from transforms import inv_tf, make_tf


def _get_aruco_dict():
    """OpenCV 4.6 / 4.7+ compatible ArUco dictionary getter."""
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)


def _generate_aruco_image(aruco_dict, marker_id: int, size_px: int) -> np.ndarray:
    """OpenCV 4.6 / 4.7+ compatible ArUco marker bitmap generator."""
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    img = np.zeros((size_px, size_px), dtype=np.uint8)
    cv2.aruco.drawMarker(aruco_dict, marker_id, size_px, img, 1)
    return img


def _detect_aruco_markers(gray: np.ndarray, aruco_dict):
    """OpenCV 4.6 / 4.7+ compatible ArUco detector wrapper."""
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector.detectMarkers(gray)
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)


@dataclass
class VisionObservation:
    """Output of a single camera observation & PnP solve."""

    detected: bool
    corners_px: Optional[np.ndarray] = None  # (4, 2) TL, TR, BR, BL in pixels
    center_px: Optional[np.ndarray] = None  # (2,)
    yaw_img_rad: float = 0.0
    T_cam_tag: Optional[np.ndarray] = None  # 4x4 pose of {T} in {C}
    reproj_err: float = float("inf")
    image_bgr: Optional[np.ndarray] = None


class VirtualCamera:
    """Simulated pinhole camera with perspective ArUco rendering and IPPE PnP estimation."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.K = cfg.K
        self.dist = cfg.dist_coeffs
        self.aruco_dict = _get_aruco_dict()

        # Build a 200x200 marker card with 30px white quiet zone around 140x140 ArUco pattern
        self._tex_size = 200
        self._quiet_px = 30
        inner_px = self._tex_size - 2 * self._quiet_px
        marker_gray = _generate_aruco_image(self.aruco_dict, cfg.marker_id, inner_px)
        card = np.full((self._tex_size, self._tex_size), 245, dtype=np.uint8)
        card[
            self._quiet_px : self._quiet_px + inner_px,
            self._quiet_px : self._quiet_px + inner_px,
        ] = marker_gray
        self._card_bgr = cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)
        self._card_scale = self._tex_size / float(inner_px)

    @staticmethod
    def marker_object_points(size: float) -> np.ndarray:
        """Return 4 square corner coordinates (4, 3) in tag frame {T}: TL, TR, BR, BL."""
        h = 0.5 * float(size)
        return np.array(
            [
                [-h, +h, 0.0],
                [+h, +h, 0.0],
                [+h, -h, 0.0],
                [-h, -h, 0.0],
            ],
            dtype=np.float64,
        )

    def desired_corners_normalized(self, hover_height_cam: float) -> np.ndarray:
        """Normalized (x*, y*) coordinates (4, 2) when camera is centered at hover_height_cam."""
        s = self.cfg.marker_size
        h = max(float(hover_height_cam), 0.04)
        xn = 0.5 * s / h
        return np.array(
            [
                [-xn, -xn],
                [+xn, -xn],
                [+xn, +xn],
                [-xn, +xn],
            ],
            dtype=float,
        )

    def _project_points(self, pts_tag: np.ndarray, T_cam_tag: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D points in {T} into image pixels via T_cam_tag."""
        pts_h = np.hstack([pts_tag, np.ones((len(pts_tag), 1), dtype=float)])
        pts_cam = (T_cam_tag @ pts_h.T).T[:, :3]
        z = pts_cam[:, 2]
        safe_z = np.where(z > 1e-4, z, 1e-4)
        u = self.cfg.fx * (pts_cam[:, 0] / safe_z) + self.cfg.cx
        v = self.cfg.fy * (pts_cam[:, 1] / safe_z) + self.cfg.cy
        return np.column_stack([u, v]), z

    def render_image(
        self,
        T_base_cam: np.ndarray,
        T_base_tag_gt: np.ndarray,
        T_tag_dock: Optional[np.ndarray] = None,
        launcher_size: float = 0.14,
    ) -> np.ndarray:
        """Render a synthetic 640x480 BGR camera frame looking at the workbench and launcher."""
        W, H = self.cfg.width, self.cfg.height
        img = np.full((H, W, 3), (42, 45, 50), dtype=np.uint8)
        T_cam_base = inv_tf(T_base_cam)
        T_cam_tag = T_cam_base @ T_base_tag_gt

        # Draw subtle workbench grid on z_base = 0
        grid_pts = []
        vals = np.linspace(-0.2, 0.7, 10)
        for g in vals:
            grid_pts.append(([vals[0], g, 0.0], [vals[-1], g, 0.0]))
            grid_pts.append(([g, vals[0], 0.0], [g, vals[-1], 0.0]))
        for p0, p1 in grid_pts:
            p0_c = (T_cam_base @ np.array([*p0, 1.0]))[:3]
            p1_c = (T_cam_base @ np.array([*p1, 1.0]))[:3]
            if p0_c[2] > 0.05 and p1_c[2] > 0.05:
                u0 = int(round(self.cfg.fx * p0_c[0] / p0_c[2] + self.cfg.cx))
                v0 = int(round(self.cfg.fy * p0_c[1] / p0_c[2] + self.cfg.cy))
                u1 = int(round(self.cfg.fx * p1_c[0] / p1_c[2] + self.cfg.cx))
                v1 = int(round(self.cfg.fy * p1_c[1] / p1_c[2] + self.cfg.cy))
                cv2.line(img, (u0, v0), (u1, v1), (62, 66, 72), 1, cv2.LINE_AA)

        # Draw launcher top housing quad in {T}
        lh = 0.5 * launcher_size
        launcher_pts = np.array(
            [[-lh, lh, -0.002], [lh, lh, -0.002], [lh, -lh, -0.002], [-lh, -lh, -0.002]],
            dtype=float,
        )
        l_px, l_z = self._project_points(launcher_pts, T_cam_tag)
        if np.all(l_z > 0.03):
            poly = np.round(l_px).astype(np.int32)
            cv2.fillConvexPoly(img, poly, (78, 86, 98), cv2.LINE_AA)
            cv2.polylines(img, [poly], True, (150, 165, 180), 2, cv2.LINE_AA)

        # Draw dock target ring if T_tag_dock is offset or centered
        if T_tag_dock is not None:
            dock_pts_d = np.array(
                [
                    [0.018 * np.cos(a), 0.018 * np.sin(a), 0.0005]
                    for a in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
                ],
                dtype=float,
            )
            dock_pts_t = (T_tag_dock @ np.hstack([dock_pts_d, np.ones((len(dock_pts_d), 1))]).T).T[:, :3]
            d_px, d_z = self._project_points(dock_pts_t, T_cam_tag)
            if np.all(d_z > 0.03):
                cv2.polylines(img, [np.round(d_px).astype(np.int32)], True, (0, 180, 255), 2, cv2.LINE_AA)

        # Perspective-warp the ArUco card (with white quiet zone) so inner marker aligns to marker_size
        card_pts = self.marker_object_points(self.cfg.marker_size * self._card_scale)
        card_px, card_z = self._project_points(card_pts, T_cam_tag)
        if np.all(card_z > 0.03):
            src = np.array(
                [
                    [0.0, 0.0],
                    [self._tex_size - 1.0, 0.0],
                    [self._tex_size - 1.0, self._tex_size - 1.0],
                    [0.0, self._tex_size - 1.0],
                ],
                dtype=np.float32,
            )
            dst = card_px.astype(np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(
                self._card_bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 255)
            img[mask > 0] = warped[mask > 0]

        return img

    def _solve_pnp_ippe(
        self,
        corners_px: np.ndarray,
        T_base_cam: np.ndarray,
        T_base_tag_prior: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], float]:
        """Solve planar square PnP and disambiguate IPPE candidates using base-frame normal prior."""
        obj_pts = self.marker_object_points(self.cfg.marker_size)
        img_pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)

        ok, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
            obj_pts, img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or len(rvecs) == 0:
            return None, float("inf")

        ref_normal = np.array([0.0, 0.0, 1.0], dtype=float)
        if T_base_tag_prior is not None:
            ref_normal = T_base_tag_prior[:3, 2]

        candidates = []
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
            T_b_t = T_base_cam @ T_c_t
            err = float(reproj[idx][0]) if reproj is not None else 0.0
            if not np.isfinite(err):
                continue
            normal_dot = float(np.dot(T_b_t[:3, 2], ref_normal))
            candidates.append((err, normal_dot, T_c_t))

        # Safeguard against OpenCV 4.6 IPPE_SQUARE fronto-parallel numerical degeneracy
        if not candidates or min(c[0] for c in candidates) > 0.5:
            ok_it, rvecs_it, tvecs_it, reproj_it = cv2.solvePnPGeneric(
                obj_pts, img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE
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
                    T_b_t = T_base_cam @ T_c_t
                    err = float(reproj_it[idx][0]) if reproj_it is not None else 0.0
                    normal_dot = float(np.dot(T_b_t[:3, 2], ref_normal))
                    candidates.append((err, normal_dot, T_c_t))

        if not candidates:
            return None, float("inf")

        candidates.sort(key=lambda item: item[0])
        best = candidates[0]
        # Only override lowest-reprojection candidate if it is severely flipped away from
        # the expected upward normal while the second candidate agrees with ref_normal.
        if (
            len(candidates) >= 2
            and best[1] < 0.75
            and candidates[1][1] > 0.85
            and candidates[1][0] < 3.0 * max(best[0], 1e-6)
        ):
            best = candidates[1]
        return best[2], best[0]

    def _annotate_image(
        self,
        img: np.ndarray,
        obs: VisionObservation,
        hover_height_cam: float,
        state_label: str,
    ) -> np.ndarray:
        """Draw target crosshair, desired marker footprint, detected corners, and HUD."""
        out = img.copy()
        cx, cy = int(round(self.cfg.cx)), int(round(self.cfg.cy))

        # Camera center crosshair
        cv2.line(out, (cx - 18, cy), (cx + 18, cy), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.line(out, (cx, cy - 18), (cx, cy + 18), (200, 200, 200), 1, cv2.LINE_AA)

        # Desired ArUco square at hover height
        des_norm = self.desired_corners_normalized(hover_height_cam)
        des_px = np.column_stack(
            [
                des_norm[:, 0] * self.cfg.fx + self.cfg.cx,
                des_norm[:, 1] * self.cfg.fy + self.cfg.cy,
            ]
        )
        cv2.polylines(out, [np.round(des_px).astype(np.int32)], True, (0, 220, 120), 2, cv2.LINE_AA)

        if obs.detected and obs.corners_px is not None and obs.center_px is not None:
            pts = np.round(obs.corners_px).astype(np.int32)
            cv2.polylines(out, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(out, tuple(pts[0]), 5, (0, 0, 255), -1)  # TL corner in red
            c_int = tuple(np.round(obs.center_px).astype(np.int32))
            cv2.circle(out, c_int, 4, (255, 180, 0), -1)
            cv2.arrowedLine(out, c_int, (cx, cy), (0, 165, 255), 2, cv2.LINE_AA, tipLength=0.2)

            if obs.T_cam_tag is not None:
                rvec, _ = cv2.Rodrigues(obs.T_cam_tag[:3, :3])
                tvec = obs.T_cam_tag[:3, 3].reshape(3, 1)
                cv2.drawFrameAxes(
                    out, self.K, self.dist, rvec, tvec, 0.55 * self.cfg.marker_size, 2
                )

            err_px = float(np.linalg.norm(obs.center_px - np.array([self.cfg.cx, self.cfg.cy])))
            hud2 = f"Err: {err_px:5.1f} px | Yaw: {np.rad2deg(obs.yaw_img_rad):+6.1f} deg"
        else:
            hud2 = "MARKER NOT IN FOV"

        cv2.rectangle(out, (8, 8), (365, 62), (20, 22, 26), -1)
        cv2.putText(out, f"STATE: {state_label}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 180), 2)
        cv2.putText(out, hud2, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
        return out

    def observe(
        self,
        T_base_ee: np.ndarray,
        T_ee_cam: np.ndarray,
        T_base_tag_gt: np.ndarray,
        T_tag_dock: Optional[np.ndarray] = None,
        T_base_tag_prior: Optional[np.ndarray] = None,
        launcher_size: float = 0.14,
        hover_height_cam: float = 0.19,
        state_label: str = "",
        render: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> VisionObservation:
        """Simulate camera acquisition, marker corner extraction, and PnP pose estimation."""
        T_base_cam = T_base_ee @ T_ee_cam
        T_cam_tag_gt = inv_tf(T_base_cam) @ T_base_tag_gt

        obj_pts = self.marker_object_points(self.cfg.marker_size)
        proj_px, proj_z = self._project_points(obj_pts, T_cam_tag_gt)
        in_front = bool(np.all(proj_z > 0.03))
        margin = 4.0
        in_fov = bool(
            in_front
            and np.all(proj_px[:, 0] >= margin)
            and np.all(proj_px[:, 0] <= self.cfg.width - margin)
            and np.all(proj_px[:, 1] >= margin)
            and np.all(proj_px[:, 1] <= self.cfg.height - margin)
        )

        img = None
        if render or (self.cfg.use_real_aruco and in_fov):
            img = self.render_image(
                T_base_cam, T_base_tag_gt, T_tag_dock=T_tag_dock, launcher_size=launcher_size
            )

        corners_px = None
        if in_fov:
            if self.cfg.use_real_aruco and img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                det_corners, det_ids, _ = _detect_aruco_markers(gray, self.aruco_dict)
                if det_ids is not None:
                    for c_arr, mid in zip(det_corners, det_ids.flatten()):
                        if int(mid) == self.cfg.marker_id:
                            corners_px = np.asarray(c_arr, dtype=float).reshape(4, 2)
                            break
            else:
                corners_px = proj_px.copy()

            if corners_px is not None and self.cfg.pixel_noise_std > 0.0:
                gen = rng if rng is not None else np.random.default_rng()
                corners_px = corners_px + gen.normal(0.0, self.cfg.pixel_noise_std, size=(4, 2))

        if corners_px is None:
            obs = VisionObservation(detected=False)
            if render and img is not None:
                obs.image_bgr = self._annotate_image(img, obs, hover_height_cam, state_label)
            return obs

        center_px = np.mean(corners_px, axis=0)
        top_edge = corners_px[1] - corners_px[0]
        yaw_img_rad = float(np.arctan2(top_edge[1], top_edge[0]))

        T_cam_tag, reproj_err = self._solve_pnp_ippe(corners_px, T_base_cam, T_base_tag_prior)
        obs = VisionObservation(
            detected=True,
            corners_px=corners_px,
            center_px=center_px,
            yaw_img_rad=yaw_img_rad,
            T_cam_tag=T_cam_tag,
            reproj_err=reproj_err,
        )
        if render and img is not None:
            obs.image_bgr = self._annotate_image(img, obs, hover_height_cam, state_label)
        return obs
