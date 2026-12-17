"""Automated end-to-end verification tests for MuJoCo SO-101 QR auto-alignment."""

from __future__ import annotations

import os
from pathlib import Path

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

import sys

SRC = Path(__file__).resolve().parents[1] / "src"
SRC = SRC / "mujoco_sim"
sys.path.insert(0, str(SRC))

from run_mujoco import evaluate_dock_error, set_qr_pose
from so101_controller import MJAlignState, MuJoCoArucoDetector, SO101AutoAlignFSM, SO101Kinematics


_SCENE_XML = SRC / "scene_qr_align.xml"


def test_aruco_uv_and_pnp() -> None:
    """Verify MuJoCo gripper_cam sees ArUco ID 7 with correct UV orientation & PnP pose."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    kin = SO101Kinematics(model)
    detector = MuJoCoArucoDetector(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    data.qpos[:6] = kin.q_home
    mujoco.mj_forward(model, data)
    p_tcp, _ = kin.get_tcp_pose(data)
    set_qr_pose(data, float(p_tcp[0]), float(p_tcp[1]), 0.0)
    mujoco.mj_forward(model, data)

    T_wc = kin.get_cam_pose_cv(data)
    renderer.update_scene(data, camera="gripper_cam")
    rgb = renderer.render()
    renderer.close()

    obs = detector.process(rgb, T_wc, hover_height=0.145, state_label="TEST", draw_hud=False)
    assert obs.detected and obs.T_cam_tag is not None, "ArUco ID 7 not detected in gripper_cam!"
    assert abs(np.rad2deg(obs.yaw_img_rad)) < 5.0, f"Unexpected UV yaw: {np.rad2deg(obs.yaw_img_rad)}"

    T_world_tag_est = T_wc @ obs.T_cam_tag
    p_true = data.mocap_pos[0] + np.array([0.0, 0.0, 0.0108])
    pos_err_mm = float(np.linalg.norm(T_world_tag_est[:3, 3] - p_true) * 1000.0)
    assert pos_err_mm < 2.5, f"MuJoCo PnP 3D error too high: {pos_err_mm:.2f} mm"
    print(f"[PASS] test_aruco_uv_and_pnp: pos_err={pos_err_mm:.2f}mm, yaw_img={np.rad2deg(obs.yaw_img_rad):.2f}deg")


def test_single_target_align_and_descend() -> None:
    """Verify closed-loop MuJoCo simulation aligns & descends onto an off-center rotated QR."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    kin = SO101Kinematics(model)
    detector = MuJoCoArucoDetector(model)
    fsm = SO101AutoAlignFSM(kin, detector, auto_realign=False)
    renderer = mujoco.Renderer(model, height=480, width=640)

    q_cmd = kin.q_home.copy()
    data.qpos[:6] = q_cmd
    data.ctrl[:6] = q_cmd
    set_qr_pose(data, 0.23, 0.045, 35.0)
    mujoco.mj_forward(model, data)

    dt_ctrl = float(model.opt.timestep) * 20
    for _ in range(280):
        for _ in range(20):
            data.ctrl[:6] = q_cmd
            mujoco.mj_step(model, data)
        T_wc = kin.get_cam_pose_cv(data)
        renderer.update_scene(data, camera="gripper_cam")
        obs = detector.process(renderer.render(), T_wc, fsm.hover_height, fsm.state.value, draw_hud=False)
        q_cmd = fsm.step_control(data, q_cmd, obs, dt_ctrl)
        if fsm.state == MJAlignState.DONE:
            break

    renderer.close()
    assert fsm.state == MJAlignState.DONE, f"Did not reach DONE (state={fsm.state})"
    xy_mm, z_mm, yaw_deg, tilt_deg = evaluate_dock_error(data, kin, fsm.dock_clearance)
    assert xy_mm < 2.5 and z_mm < 2.5 and yaw_deg < 2.0 and tilt_deg < 1.5, (
        f"Errors out of tolerance: xy={xy_mm:.2f}, z={z_mm:.2f}, yaw={yaw_deg:.2f}, tilt={tilt_deg:.2f}"
    )
    print(
        f"[PASS] test_single_target_align_and_descend: XY={xy_mm:.2f}mm | Z={z_mm:.2f}mm | "
        f"Yaw={yaw_deg:.2f}deg | Tilt={tilt_deg:.2f}deg"
    )


def test_dynamic_movable_qr_3_targets() -> None:
    """Verify automatic retraction, re-detection, alignment, and descent across 3 moved QR poses."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    kin = SO101Kinematics(model)
    detector = MuJoCoArucoDetector(model)
    fsm = SO101AutoAlignFSM(kin, detector, auto_realign=True)
    renderer = mujoco.Renderer(model, height=480, width=640)

    q_cmd = kin.q_home.copy()
    data.qpos[:6] = q_cmd
    data.ctrl[:6] = q_cmd

    targets = [
        (0.22, 0.05, 30.0),
        (0.19, -0.06, -40.0),
        (0.24, 0.01, 75.0),
    ]
    dt_ctrl = float(model.opt.timestep) * 20

    for idx, tgt in enumerate(targets):
        set_qr_pose(data, *tgt)
        mujoco.mj_forward(model, data)
        reached = False
        for _ in range(260):
            for _ in range(20):
                data.ctrl[:6] = q_cmd
                mujoco.mj_step(model, data)
            T_wc = kin.get_cam_pose_cv(data)
            renderer.update_scene(data, camera="gripper_cam")
            obs = detector.process(renderer.render(), T_wc, fsm.hover_height, fsm.state.value, draw_hud=False)
            q_cmd = fsm.step_control(data, q_cmd, obs, dt_ctrl)
            if fsm.state == MJAlignState.DONE:
                reached = True
                break
        assert reached, f"Failed to reach DONE for moved QR target #{idx + 1}: {tgt} (state={fsm.state})"
        xy_mm, z_mm, yaw_deg, tilt_deg = evaluate_dock_error(data, kin, fsm.dock_clearance)
        assert xy_mm < 3.0 and z_mm < 3.0 and yaw_deg < 2.5 and tilt_deg < 2.0, (
            f"Target #{idx + 1} error too large: xy={xy_mm:.2f}, z={z_mm:.2f}, yaw={yaw_deg:.2f}, tilt={tilt_deg:.2f}"
        )
        print(
            f"[PASS] Target #{idx + 1} {tgt}: XY={xy_mm:.2f}mm | Z={z_mm:.2f}mm | "
            f"Yaw={yaw_deg:.2f}deg | Tilt={tilt_deg:.2f}deg"
        )

    renderer.close()


def main() -> int:
    test_aruco_uv_and_pnp()
    test_single_target_align_and_descend()
    test_dynamic_movable_qr_3_targets()
    print("\nALL MUJOCO SO-101 VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
