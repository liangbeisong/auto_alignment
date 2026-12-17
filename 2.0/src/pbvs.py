"""Eye-in-hand PBVS for a stationary dock. All twists are at the TCP in base axes."""
import json
from pathlib import Path
import numpy as np
from config import CameraConfig, HandEyeConfig
from transforms import (blend_tf, dock_ee_tf, interpolate_tf, make_tf, minimum_jerk,
                        pose_error, rpy_to_rot)
from vision import VirtualCamera, _detect_aruco_markers


def limit(x, maximum):
    return x * min(1., maximum / max(1e-12, np.linalg.norm(x)))


def load(path=Path(__file__).resolve().parents[1] / "config/settings.json"):
    cfg = json.loads(Path(path).read_text())
    for key in ("hover_m","max_speed","max_omega","max_accel","max_alpha",
                "filter_s","max_gap_s","descent_s"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key)
    return cfg


class PBVS:
    def __init__(self, cfg, descend=False):
        self.cfg = cfg
        self.cam = VirtualCamera(CameraConfig(**cfg["camera"]))
        self.cam.dist = np.asarray(cfg["distortion"], dtype=float)
        h = HandEyeConfig(**cfg["hand_eye"])
        self.tool_cam = make_tf(rpy_to_rot(h.rpy_ee_cam), h.t_ee_cam)
        self.tag_dock = make_tf(rpy_to_rot(h.rpy_tag_dock), h.t_tag_dock)
        self.descend = descend
        self.state = "ACQUIRE"
        self.last = self.start = self.tag = None
        self.good = self.stable = 0.
        self.velocity = np.zeros(6)

    def detect(self, gray):
        c = self.cam.cfg
        if gray.shape != (c.height, c.width):
            raise ValueError("Image size differs from calibration")
        corners, ids, _ = _detect_aruco_markers(gray, self.cam.aruco_dict)
        if ids is not None:
            hit = np.flatnonzero(ids.ravel() == c.marker_id)
            if len(hit) == 1:
                return corners[hit[0]].reshape(4, 2)
        return None

    def stop(self, state="FAULT"):
        self.state = state
        self.velocity.fill(0)
        self.good = self.stable = 0.
        self.tag = None
        return self.velocity.copy()

    def observe(self, ee, uv, dt):
        if uv is None:
            return False
        uv = np.asarray(uv, float)
        c = self.cam.cfg
        if (uv.shape != (4,2) or not np.isfinite(uv).all() or (uv < 0).any()
                or (uv >= [c.width,c.height]).any()):
            return False
        base_cam = ee @ self.tool_cam
        pose, err = self.cam._solve_pnp_ippe(uv, base_cam, self.tag)
        if pose is None or err > 1.5 or pose[2,3] < .06 or pose[2,3] > 1.2:
            return False
        measurement = base_cam @ pose
        if self.tag is None:
            self.tag = measurement
        else:
            dp, dr = pose_error(self.tag, measurement)
            if np.linalg.norm(dp) > .025 or np.linalg.norm(dr) > np.deg2rad(18):
                return False
            self.tag = blend_tf(self.tag, measurement, -np.expm1(-dt/self.cfg["filter_s"]))
        return True

    def update(self, t, ee, uv):
        if self.state in ("FAULT","DONE","HOLD"):
            return self.velocity.copy()
        cfg = self.cfg
        if self.last is None:
            self.start = self.last = t
        dt = t - self.last
        if (not np.isfinite(t) or dt < 0 or dt > cfg["max_gap_s"] or t-self.start > 20
                or ee.shape != (4,4) or not np.isfinite(ee).all()
                or not np.allclose(ee[3], [0,0,0,1])
                or not np.allclose(ee[:3,:3].T @ ee[:3,:3], np.eye(3), atol=1e-4)
                or np.linalg.det(ee[:3,:3]) < .999):
            return self.stop()
        self.last = t
        if self.state != "DESCEND":
            if not self.observe(ee, uv, dt):
                return self.stop("ACQUIRE")
            self.good += dt
            if self.good < .2:
                return self.velocity.copy()
            self.state = "ALIGN"
            dock = self.tag @ self.tag_dock
            goal = dock @ dock_ee_tf(cfg["hover_m"])
            dp, dr = pose_error(ee, goal)
            close = np.linalg.norm(dp)<.0015 and np.linalg.norm(dr)<np.deg2rad(.8)
            self.stable = self.stable+dt if close else 0.
            if self.stable >= .20:
                if not self.descend:
                    return self.stop("HOLD")
                self.state = "DESCEND"
                self.origin, self.end, self.begin = ee.copy(), dock @ dock_ee_tf(0), t
                self.stable = 0.
            command = np.zeros(6) if close else 2.5*np.r_[dp,dr]
        else:
            tau = (t-self.begin)/cfg["descent_s"]
            if tau > 1.5:
                return self.stop()
            s, ds = minimum_jerk(tau)
            goal = interpolate_tf(self.origin, self.end, s)
            dp, dr = pose_error(ee, goal)
            if np.linalg.norm(dp) > .01 or np.linalg.norm(dr) > .05:
                return self.stop()
            if tau >= 1 and np.linalg.norm(dp)<.0008 and np.linalg.norm(dr)<.009:
                return self.stop("DONE")
            ff = np.concatenate(pose_error(self.origin,self.end))
            command = ds/cfg["descent_s"]*ff + 6*np.r_[dp,dr]

        for sl, vmax, amax in [(slice(3),"max_speed","max_accel"),
                               (slice(3,6),"max_omega","max_alpha")]:
            v = self.velocity[sl]
            v += limit(limit(command[sl],cfg[vmax])-v, cfg[amax]*dt)
        return self.velocity.copy()
