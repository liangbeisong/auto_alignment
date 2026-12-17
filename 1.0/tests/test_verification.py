"""Verification test suite for kinematics, vision PnP, IBVS signs, and closed-loop assembly."""

from __future__ import annotations

import numpy as np

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from config import CameraConfig, ControllerConfig, HandEyeConfig, SimConfig, TargetConfig
from controller import AutoAlignController
from kinematics import ScaraArm, create_arm
from simulator import AssemblySimulator
from transforms import cam_twist_to_ee_base_twist, inv_tf, make_tf, pose_error, rot_z, rpy_to_rot
from vision import VirtualCamera


def test_jacobian_finite_diff() -> None:
    """Verify exact geometric Jacobian against central finite differences for 6-DOF and SCARA."""
    rng = np.random.default_rng(123)
    eps = 1e-6

    for arm_type in ("6dof", "scara"):
        arm = create_arm(arm_type)
        max_err = 0.0
        for _ in range(10):
            q = rng.uniform(arm.q_min + 0.1, arm.q_max - 0.1)
            J = arm.jacobian(q)
            J_fd = np.zeros_like(J)
            for i in range(arm.n_dof):
                dq = np.zeros(arm.n_dof, dtype=float)
                dq[i] = eps
                T_plus, _, _, _, _ = arm.fk(q + dq)
                T_minus, _, _, _, _ = arm.fk(q - dq)
                J_fd[:3, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2.0 * eps)
                # Spatial angular velocity via R_plus @ R_minus.T
                _, rotvec = pose_error(T_minus, T_plus)
                J_fd[3:, i] = rotvec / (2.0 * eps)
            max_err = max(max_err, float(np.max(np.abs(J - J_fd))))

        assert max_err < 1e-6, f"{arm_type} Jacobian finite-diff error too high: {max_err}"
        print(f"[PASS] test_jacobian_finite_diff ({arm_type}): max_abs_err={max_err:.2e}")


def test_ik_accuracy() -> None:
    """Verify 6-DOF DLS IK and SCARA analytical/DLS IK accuracy."""
    rng = np.random.default_rng(456)

    arm6 = create_arm("6dof")
    worst_p, worst_r = 0.0, 0.0
    for _ in range(20):
        # Sample near top-down workspace away from boundaries
        q_gt = np.array(
            [
                rng.uniform(-0.8, 0.8),
                rng.uniform(-0.1, 0.7),
                rng.uniform(0.7, 1.9),
                rng.uniform(-0.4, 2.0),
                rng.uniform(-0.4, 0.4),
                rng.uniform(-1.5, 1.5),
            ],
            dtype=float,
        )
        T_des, _, _, _, _ = arm6.fk(q_gt)
        q_init = q_gt + rng.normal(0.0, 0.12, size=6)
        q_sol, conv, pe, re = arm6.ik_dls(T_des, q_init=q_init)
        assert conv, f"6dof IK did not converge: pos_err={pe}, rot_err={re}"
        worst_p = max(worst_p, pe)
        worst_r = max(worst_r, re)
    assert worst_p < 1e-5 and worst_r < 1e-4
    print(f"[PASS] test_ik_accuracy (6dof DLS): worst_pos={worst_p:.2e}m, worst_rot={worst_r:.2e}rad")

    scara = ScaraArm()
    worst_scara = 0.0
    for _ in range(15):
        q_gt = np.array(
            [
                rng.uniform(-1.2, 1.2),
                rng.uniform(-2.2, -0.4),
                rng.uniform(0.05, 0.38),
                rng.uniform(-1.5, 1.5),
            ],
            dtype=float,
        )
        T_des, _, _, _, _ = scara.fk(q_gt)
        yaw = float(np.arctan2(T_des[1, 0], T_des[0, 0]))
        q_ana, ok = scara.ik_analytical(
            T_des[0, 3], T_des[1, 3], T_des[2, 3], yaw, q_curr=q_gt + 0.05
        )
        assert ok, "SCARA analytical IK failed"
        T_ana, _, _, _, _ = scara.fk(q_ana)
        err_ana = float(np.linalg.norm(T_ana[:3, 3] - T_des[:3, 3]))
        q_dls, conv, pe, _ = scara.ik_dls(T_des, q_init=q_gt + rng.normal(0.0, 0.1, size=4))
        assert conv
        worst_scara = max(worst_scara, err_ana, pe)
    assert worst_scara < 1e-5
    print(f"[PASS] test_ik_accuracy (scara analytical & DLS): worst_pos={worst_scara:.2e}m")


def test_vision_pnp_and_real_aruco() -> None:
    """Verify VirtualCamera projection + IPPE_SQUARE PnP in both analytical and real ArUco modes."""
    arm = create_arm("6dof")
    T_ee, _, _, _, _ = arm.fk(arm.q_home)
    T_ee_cam = make_tf(np.eye(3), [0.0, 0.0, -0.03])
    T_base_tag_gt = make_tf(rpy_to_rot((0.08, -0.06, np.deg2rad(40.0))), (0.34, 0.03, 0.04))

    for use_aruco, tol_mm, tol_deg in [(False, 0.1, 0.1), (True, 2.0, 1.0)]:
        cam_cfg = CameraConfig(use_real_aruco=use_aruco)
        cam = VirtualCamera(cam_cfg)
        obs = cam.observe(T_ee, T_ee_cam, T_base_tag_gt, render=use_aruco)
        assert obs.detected and obs.T_cam_tag is not None, f"Detection failed (use_aruco={use_aruco})"

        T_base_tag_est = T_ee @ T_ee_cam @ obs.T_cam_tag
        e_p, e_o = pose_error(T_base_tag_est, T_base_tag_gt)
        pos_mm = float(np.linalg.norm(e_p) * 1000.0)
        rot_deg = float(np.rad2deg(np.linalg.norm(e_o)))
        assert pos_mm < tol_mm and rot_deg < tol_deg, (
            f"PnP error too large (aruco={use_aruco}): {pos_mm:.3f}mm, {rot_deg:.3f}deg"
        )
        print(
            f"[PASS] test_vision_pnp (real_aruco={use_aruco}): pos_err={pos_mm:.3f}mm, rot_err={rot_deg:.3f}deg"
        )


def test_ibvs_sign_sanity() -> None:
    """Verify IBVS camera twist signs and adjoint transformation reduce pixel error."""
    arm = create_arm("6dof")
    cam_cfg = CameraConfig()
    cam = VirtualCamera(cam_cfg)
    hand_eye = HandEyeConfig(t_ee_cam=(0.05, 0.02, -0.03))
    ctrl = AutoAlignController(arm, cam, cam_cfg, hand_eye, ControllerConfig(mode="hybrid"))

    # Off-center, rotated, higher-than-hover marker
    T_base_tag_gt = make_tf(rpy_to_rot((0.0, 0.0, np.deg2rad(25.0))), (0.37, 0.06, 0.04))
    T_ee, _, _, _, _ = arm.fk(arm.q_home)
    obs0 = cam.observe(T_ee, ctrl.T_ee_cam, T_base_tag_gt)
    assert obs0.detected and obs0.corners_px is not None

    des_px = np.column_stack(
        [
            ctrl.s_star.reshape(4, 2)[:, 0] * cam_cfg.fx + cam_cfg.cx,
            ctrl.s_star.reshape(4, 2)[:, 1] * cam_cfg.fy + cam_cfg.cy,
        ]
    )
    err0 = float(np.mean(np.linalg.norm(obs0.corners_px - des_px, axis=1)))

    v_c = ctrl._ibvs_camera_twist(obs0)
    v_ee = cam_twist_to_ee_base_twist(v_c, T_ee, ctrl.T_ee_cam)
    q_dot = arm.velocity_ik(v_ee, arm.q_home)
    q_next = arm.step(arm.q_home, q_dot, 0.04)
    T_ee_next, _, _, _, _ = arm.fk(q_next)
    obs1 = cam.observe(T_ee_next, ctrl.T_ee_cam, T_base_tag_gt)
    assert obs1.detected and obs1.corners_px is not None
    err1 = float(np.mean(np.linalg.norm(obs1.corners_px - des_px, axis=1)))

    assert err1 < err0, f"IBVS step did not reduce pixel error: {err0:.2f} -> {err1:.2f}"
    print(f"[PASS] test_ibvs_sign_sanity: corner pixel error {err0:.2f}px -> {err1:.2f}px in 1 step")


def test_closed_loop_scenarios() -> None:
    """Run all 9 closed-loop scenarios and assert strict docking accuracy."""
    scenarios = [
        (
            "6dof_hybrid_coaxial",
            SimConfig(arm_type="6dof", controller=ControllerConfig(mode="hybrid")),
            None,
            0.5,
            0.5,
            0.5,
            0.5,
        ),
        (
            "6dof_hybrid_offset_handeye",
            SimConfig(
                arm_type="6dof",
                hand_eye=HandEyeConfig(
                    t_ee_cam=(0.05, 0.02, -0.03),
                    t_tag_dock=(0.02, -0.01, 0.0),
                ),
                controller=ControllerConfig(mode="hybrid"),
            ),
            None,
            1.0,
            1.0,
            0.8,
            0.8,
        ),
        (
            "6dof_pbvs_offset_handeye",
            SimConfig(
                arm_type="6dof",
                hand_eye=HandEyeConfig(
                    t_ee_cam=(0.05, 0.02, -0.03),
                    t_tag_dock=(0.02, -0.01, 0.0),
                ),
                controller=ControllerConfig(mode="pbvs"),
            ),
            None,
            1.0,
            1.0,
            0.8,
            0.8,
        ),
        (
            "6dof_hybrid_real_aruco",
            SimConfig(
                arm_type="6dof",
                camera=CameraConfig(use_real_aruco=True),
                controller=ControllerConfig(mode="hybrid"),
            ),
            None,
            2.0,
            2.0,
            1.5,
            1.5,
        ),
        (
            "6dof_hybrid_large_yaw_135deg",
            SimConfig(
                arm_type="6dof",
                target=TargetConfig(position=(0.355, 0.048, 0.04), rpy=(0.0, 0.0, float(np.deg2rad(135.0)))),
                controller=ControllerConfig(mode="hybrid"),
            ),
            None,
            1.0,
            1.0,
            0.8,
            0.8,
        ),
        (
            "6dof_hybrid_tilted_launcher",
            SimConfig(
                arm_type="6dof",
                target=TargetConfig(
                    position=(0.355, 0.048, 0.04),
                    rpy=(float(np.deg2rad(7.0)), float(np.deg2rad(-6.0)), float(np.deg2rad(30.0))),
                ),
                controller=ControllerConfig(mode="hybrid"),
            ),
            None,
            1.0,
            1.0,
            0.8,
            1.0,
        ),
        (
            "6dof_hybrid_noise_and_search",
            SimConfig(
                arm_type="6dof",
                max_steps=800,
                camera=CameraConfig(pixel_noise_std=0.6),
                target=TargetConfig(position=(0.37, 0.09, 0.04), rpy=(0.0, 0.0, float(np.deg2rad(35.0)))),
                controller=ControllerConfig(mode="hybrid", enable_search=True),
            ),
            # Start rotated away from target so marker is outside initial FOV
            np.array([-0.42, 0.16, 1.44, np.pi - 1.60, 0.0, 0.0], dtype=float),
            2.5,
            2.5,
            1.5,
            1.5,
        ),
        (
            "scara_hybrid",
            SimConfig(arm_type="scara", controller=ControllerConfig(mode="hybrid")),
            None,
            0.8,
            0.8,
            0.8,
            0.5,
        ),
        (
            "scara_pbvs",
            SimConfig(arm_type="scara", controller=ControllerConfig(mode="pbvs")),
            None,
            0.8,
            0.8,
            0.8,
            0.5,
        ),
    ]

    for name, cfg, q_init, max_xy, max_z, max_yaw, max_tilt in scenarios:
        sim = AssemblySimulator(cfg)
        res = sim.run(q_init=q_init, render_frames=False)
        m = res.final_metrics
        assert res.success, f"Scenario {name} did not reach DONE (last state={res.records[-1].state})"
        assert m["dock_xy_err_mm"] < max_xy, f"{name} xy_err={m['dock_xy_err_mm']:.3f} >= {max_xy}"
        assert m["dock_z_err_mm"] < max_z, f"{name} z_err={m['dock_z_err_mm']:.3f} >= {max_z}"
        assert m["dock_yaw_err_deg"] < max_yaw, f"{name} yaw_err={m['dock_yaw_err_deg']:.3f} >= {max_yaw}"
        assert m["dock_tilt_err_deg"] < max_tilt, f"{name} tilt_err={m['dock_tilt_err_deg']:.3f} >= {max_tilt}"
        print(
            f"[PASS] {name:<30s} | t={m['total_time_s']:4.2f}s | "
            f"XY={m['dock_xy_err_mm']:.3f}mm | Z={m['dock_z_err_mm']:.3f}mm | "
            f"Yaw={m['dock_yaw_err_deg']:.3f}deg | Tilt={m['dock_tilt_err_deg']:.3f}deg"
        )


def main() -> int:
    test_jacobian_finite_diff()
    test_ik_accuracy()
    test_vision_pnp_and_real_aruco()
    test_ibvs_sign_sanity()
    test_closed_loop_scenarios()
    print("\nALL VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
