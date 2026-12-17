"""Paired alignment trials on the project's 6-DOF kinematic simulator."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from config import HandEyeConfig, SimConfig
from controller import AlignState, compute_ibvs_interaction_matrix
from simulator import AssemblySimulator
from transforms import (cam_twist_to_ee_base_twist, dock_ee_tf, inv_tf, make_tf,
                        pose_error, rpy_to_rot)
from vision import VisionObservation

METHODS = ("single", "pbvs", "pnp_ibvs")
# Corner noise per coordinate (px), fixed camera mounting error norm (mm, deg)
CASES = {"ideal": (0, 0, 0), "noise": (.5, 0, 0),
         "mount": (0, 2, .5), "both": (.5, 2, .5)}


def perturbation(seed, mm, deg):
    rng = np.random.default_rng(seed)
    def direction():
        v = rng.normal(size=3)
        return v / np.linalg.norm(v)
    return direction() * mm, direction() * deg


def trial(job):
    case, seed, method, gain = job
    sigma, mm, deg = CASES[case]
    cfg = SimConfig(hand_eye=HandEyeConfig(t_ee_cam=(.03, .01, -.03),
                                           t_tag_dock=(.02, -.01, 0)))
    cfg.controller.mode = "pbvs"
    sim = AssemblySimulator(cfg)
    c, arm, cam = sim.controller, sim.arm, sim.camera
    p = cfg.controller
    p.ibvs_gain = gain
    delta, angles = perturbation(seed, mm, deg)
    actual = make_tf(rpy_to_rot(np.deg2rad(angles)), delta / 1000 + c.T_ee_cam[:3, 3])
    noise = np.random.default_rng([seed, 1]).normal(0, sigma, (cfg.max_steps, 4, 2))
    points = cam.marker_object_points(cfg.camera.marker_size)
    # Nominal view from the desired TCP hover pose, including both CAD offsets.
    tag_cam = c.T_tag_dock @ dock_ee_tf(p.hover_height) @ c.T_ee_cam
    template, depth = cam._project_points(points, inv_tf(tag_cam))
    normalized = (template - [cfg.camera.cx, cfg.camera.cy]) / [cfg.camera.fx, cfg.camera.fy]
    c.s_star = normalized.ravel()
    c.L_star = compute_ibvs_interaction_matrix(normalized, depth)
    q = arm.q_home.copy()
    fine_s = align_s = np.nan
    frames = 0
    c.state = AlignState.VISUAL_ALIGN
    for i in range(cfg.max_steps + 1):
        t = i * p.dt
        ee = arm.fk(q)[0]
        if c.state == AlignState.DONE or i == cfg.max_steps:
            break
        if c.state == AlignState.DESCEND_ASSEMBLE:
            dq = c.compute_control(q, ee, VisionObservation(False))
            if c.state == AlignState.DONE:
                break
            q = arm.step(q, dq, p.dt)
            continue

        fine = np.isfinite(fine_s)
        if i == 0 or method == "pbvs" or fine:
            # Only image generation sees the actual mount. PnP uses nominal extrinsics.
            uv, z = cam._project_points(points, inv_tf(ee @ actual) @ sim.T_base_tag_gt)
            if (z <= .03).any() or (uv < 2).any() or (uv > [cfg.camera.width-2, cfg.camera.height-2]).any():
                c.state = AlignState.FAILED
                break
            uv += noise[i]
            frames += 1
            edge = uv[1] - uv[0]
            obs = VisionObservation(True, uv, uv.mean(axis=0), np.arctan2(edge[1], edge[0]))
            if not fine:
                obs.T_cam_tag, _ = cam._solve_pnp_ippe(uv, ee @ c.T_ee_cam, c.T_base_tag_est)
                if obs.T_cam_tag is None:
                    c.state = AlignState.FAILED
                    break
                c._update_tag_estimate(ee, obs)
                dock = c.T_base_tag_est @ c.T_tag_dock
                pre = dock @ dock_ee_tf(p.hover_height)

        if fine:
            # Local IBVS uses the desired depth approximation, no new pose estimate.
            vc = c._ibvs_camera_twist(obs)
            twist = cam_twist_to_ee_base_twist(vc, ee, c.T_ee_cam)
            ready = np.linalg.norm(uv - template, axis=1).mean() < p.pixel_tol
        else:
            ep, er = pose_error(ee, pre)
            dist, rot = np.linalg.norm(ep), np.linalg.norm(er)
            twist = np.r_[p.pbvs_pos_gain * ep, p.pbvs_rot_gain * er]
            ready = dist < p.pos_tol and rot < p.rot_tol
            if method == "pnp_ibvs":
                ready = False
                if dist < .020 and rot < np.deg2rad(5):
                    fine_s = t + p.dt

        c.settle_count = c.settle_count + 1 if ready else 0
        if c.settle_count >= p.settle_steps:
            align_s = t
            c.T_desc_start = ee.copy()
            # IBVS infers the dock from the aligned tool, not the stale first PnP.
            if fine:
                dock = ee @ inv_tf(dock_ee_tf(p.hover_height))
            c.T_desc_goal = dock @ dock_ee_tf(p.dock_height)
            c.state = AlignState.DESCEND_ASSEMBLE
            # Match the original FSM transition tick before starting descent.
            dq = np.zeros_like(q)
        else:
            dq = arm.velocity_ik(c._clamp_spatial_twist(twist), q)
        q = arm.step(q, dq, p.dt)

    xy, zerr, yaw, tilt = sim._evaluate_dock_errors(ee)
    done = c.state == AlignState.DONE
    passed = done and xy <= .002 and zerr <= .002 and max(yaw, tilt) <= np.deg2rad(1)
    status = c.state.value if done or c.state == AlignState.FAILED else "TIMEOUT"
    return dict(case=case, seed=seed, method=method, status=status, ibvs_gain=gain,
                passed=int(passed), frames=frames, fine_s=fine_s, align_s=align_s, total_s=t,
                xy_mm=xy*1000, z_mm=zerr*1000, yaw_deg=np.degrees(yaw), tilt_deg=np.degrees(tilt),
                **dict(zip(("dx_mm","dy_mm","dz_mm","rx_deg","ry_deg","rz_deg"), [*delta,*angles])))


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    for case in CASES:
        for method in METHODS:
            group = [r for r in rows if r["case"] == case and r["method"] == method]
            done = [r for r in group if r["status"] == "DONE"]
            result = dict(case=case, method=method, trials=len(group), done=len(done),
                          passed=sum(r["passed"] for r in group))
            for k in ("xy_mm","z_mm","yaw_deg","tilt_deg","align_s","total_s"):
                values = [r[k] for r in done]
                result[k], result[k+"_p95"] = np.percentile(values, [50,95]) if done else (np.nan,np.nan)
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--ibvs-gain", type=float, default=1.8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("outputs/comparison"))
    args = parser.parse_args()
    jobs = [(case, seed, method, args.ibvs_gain) for case in CASES
            for seed in range(42, 42 + (1 if case == "ideal" else args.trials))
            for method in METHODS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, jobs, chunksize=3))
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out/"trials.csv", rows)
    save(args.out/"summary.csv", list(summarize(rows)))
