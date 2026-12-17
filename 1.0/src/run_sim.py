"""CLI entry point for running RMUL launcher auto-alignment & assembly simulations."""

from __future__ import annotations

import argparse
from pathlib import Path
import os

import numpy as np

from config import CameraConfig, ControllerConfig, HandEyeConfig, SimConfig, TargetConfig
from simulator import AssemblySimulator
from visualizer import save_analysis_plot, save_simulation_gif, show_live_simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RMUL Heavy Robot Launcher Auto-Alignment & Assembly Arm Simulation"
    )
    parser.add_argument("--arm", choices=["6dof", "scara"], default="6dof", help="Arm kinematics type")
    parser.add_argument(
        "--mode", choices=["hybrid", "pbvs"], default="hybrid", help="Visual servoing mode"
    )
    parser.add_argument(
        "--offset-camera",
        action="store_true",
        help="Use non-coaxial camera-to-TCP and tag-to-dock offsets",
    )
    parser.add_argument(
        "--real-aruco",
        action="store_true",
        help="Use real cv2.aruco.detectMarkers on perspective-warped images",
    )
    parser.add_argument(
        "--tilt",
        action="store_true",
        help="Tilt the launcher target (roll=7 deg, pitch=-6 deg)",
    )
    parser.add_argument(
        "--noise", type=float, default=0.0, help="Gaussian pixel noise std in pixels"
    )
    parser.add_argument(
        "--target-yaw", type=float, default=35.0, help="Launcher yaw angle in degrees"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without interactive GUI window",
    )
    parser.add_argument("--save-gif", type=str, default="", help="Path to export dual-panel GIF")
    parser.add_argument("--save-plot", type=str, default="", help="Path to export 2x2 summary PNG")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Default output directory")
    return parser.parse_args()


def build_config_from_args(args: argparse.Namespace) -> SimConfig:
    hand_eye = (
        HandEyeConfig(
            t_ee_cam=(0.05, 0.02, -0.03),
            rpy_ee_cam=(0.0, 0.0, 0.0),
            t_tag_dock=(0.02, -0.01, 0.0),
            rpy_tag_dock=(0.0, 0.0, 0.0),
        )
        if args.offset_camera
        else HandEyeConfig()
    )
    roll = np.deg2rad(7.0) if args.tilt else 0.0
    pitch = np.deg2rad(-6.0) if args.tilt else 0.0
    yaw = np.deg2rad(args.target_yaw)

    return SimConfig(
        arm_type=args.arm,
        camera=CameraConfig(
            pixel_noise_std=float(args.noise),
            use_real_aruco=bool(args.real_aruco),
        ),
        hand_eye=hand_eye,
        target=TargetConfig(
            position=(0.355, 0.048, 0.04),
            rpy=(float(roll), float(pitch), float(yaw)),
        ),
        controller=ControllerConfig(mode=args.mode),
    )


def main() -> int:
    args = parse_args()
    cfg = build_config_from_args(args)
    need_frames = bool(args.save_gif) or (not args.headless and bool(os.environ.get("DISPLAY")))

    sim = AssemblySimulator(cfg)
    result = sim.run(render_frames=need_frames, render_stride=3)

    print("=" * 72)
    print(f"RMUL 自动对准与下放仿真结果 | Arm={cfg.arm_type.upper()} | Mode={cfg.controller.mode.upper()}")
    print(f"Real ArUco: {cfg.camera.use_real_aruco} | Offset Hand-Eye: {args.offset_camera} | Tilt: {args.tilt}")
    print("-" * 72)
    print("阶段切换时间 (Phase Times):")
    for phase, t_val in result.phase_times.items():
        print(f"  - {phase:<20s}: {t_val:6.2f} s")
    print("-" * 72)
    m = result.final_metrics
    print(f"最终状态: {'DONE (PASS)' if result.success else 'NOT DONE (FAIL)'}")
    print(f"  总耗时 (Total Time)     : {m['total_time_s']:.2f} s ({int(m['steps'])} steps)")
    print(f"  横向 XY 误差 (Dock XY)  : {m['dock_xy_err_mm']:.3f} mm")
    print(f"  高度 Z 误差 (Dock Z)    : {m['dock_z_err_mm']:.3f} mm")
    print(f"  偏航 Yaw 误差           : {m['dock_yaw_err_deg']:.3f} deg")
    print(f"  姿态倾斜误差 (Tilt)     : {m['dock_tilt_err_deg']:.3f} deg")
    print("=" * 72)

    out_dir = Path(args.output_dir)
    if args.save_plot:
        plot_path = save_analysis_plot(result, args.save_plot)
        print(f"已保存分析图: {plot_path}")
    elif args.headless and not args.save_gif:
        plot_path = save_analysis_plot(result, out_dir / f"{cfg.arm_type}_{cfg.controller.mode}_curves.png")
        print(f"已保存分析图: {plot_path}")

    if args.save_gif:
        gif_path = save_simulation_gif(result, args.save_gif)
        print(f"已保存仿真动画: {gif_path}")

    if not args.headless and os.environ.get("DISPLAY"):
        show_live_simulation(result)

    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
