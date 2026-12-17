"""Interactive & headless MuJoCo SO-101 movable-QR auto-alignment and descent runner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import List, Tuple

import cv2
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from so101_controller import MJAlignState, MuJoCoArucoDetector, SO101AutoAlignFSM, SO101Kinematics


_SCENE_XML = Path(__file__).resolve().parent / "scene_qr_align.xml"

_STATE_BG = {
    MJAlignState.SEARCH: "#E6E6FA",
    MJAlignState.VISUAL_ALIGN: "#DCEEFB",
    MJAlignState.DESCEND: "#E2F0D9",
    MJAlignState.DONE: "#D5E8D4",
    MJAlignState.RETRACT: "#FFF2CC",
}


def set_qr_pose(data: mujoco.MjData, x: float, y: float, yaw_deg: float, z: float = 0.010) -> None:
    """Set mocap QR target world pose (x, y, z) and yaw in degrees."""
    data.mocap_pos[0] = np.array([x, y, z], dtype=float)
    r = Rotation.from_euler("z", np.deg2rad(yaw_deg), degrees=False).as_quat()  # xyzw
    data.mocap_quat[0] = np.array([r[3], r[0], r[1], r[2]], dtype=float)  # MuJoCo wxyz


def evaluate_dock_error(
    data: mujoco.MjData, kin: SO101Kinematics, dock_clearance: float
) -> Tuple[float, float, float, float]:
    """Return (xy_mm, z_mm, yaw_deg, tilt_deg) relative to true mocap QR top center."""
    p_tcp, _ = kin.get_tcp_pose(data)
    T_wc = kin.get_cam_pose_cv(data)

    # QR top surface center is +0.0108 m above mocap body origin
    q_m = data.mocap_quat[0]
    R_tag = Rotation.from_quat([q_m[1], q_m[2], q_m[3], q_m[0]]).as_matrix()
    p_tag_top = data.mocap_pos[0] + R_tag @ np.array([0.0, 0.0, 0.0108], dtype=float)

    xy_mm = float(np.hypot(p_tcp[0] - p_tag_top[0], p_tcp[1] - p_tag_top[1]) * 1000.0)
    z_mm = float(abs(p_tcp[2] - (p_tag_top[2] + dock_clearance)) * 1000.0)

    # Optical axis +Z_cam_cv should point straight down [0, 0, -1]
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(-T_wc[2, 2], -1.0, 1.0))))
    yaw_cam = float(np.arctan2(T_wc[1, 0], T_wc[0, 0]))
    yaw_tag = float(np.arctan2(R_tag[1, 0], R_tag[0, 0]))
    yaw_diff = float((yaw_cam - yaw_tag + np.pi) % (2.0 * np.pi) - np.pi)
    yaw_deg = float(abs(np.rad2deg(yaw_diff)))
    return xy_mm, z_mm, yaw_deg, tilt_deg


@dataclass
class MJRecord:
    t: float
    state: MJAlignState
    q: np.ndarray
    xy_mm: float
    z_mm: float
    yaw_deg: float
    tilt_deg: float
    center_err_px: float


def _save_analysis_plot(records: List[MJRecord], out_path: Path) -> None:
    matplotlib.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "AR PL UKai CN",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False

    t = np.array([r.t for r in records])
    xy = np.array([r.xy_mm for r in records])
    z = np.array([r.z_mm for r in records])
    yaw = np.array([r.yaw_deg for r in records])
    px = np.array([r.center_err_px for r in records])
    q_hist = np.rad2deg(np.array([r.q for r in records]))

    fig = Figure(figsize=(13.0, 8.2), dpi=150)
    FigureCanvasAgg(fig)

    def _shade(ax):
        s0 = 0
        for i in range(1, len(records) + 1):
            if i == len(records) or records[i].state != records[s0].state:
                ax.axvspan(
                    t[s0],
                    t[i - 1] if i < len(records) else t[-1],
                    color=_STATE_BG.get(records[s0].state, "#EEEEEE"),
                    alpha=0.55,
                    zorder=0,
                )
                s0 = i

    ax1 = fig.add_subplot(2, 2, 1)
    _shade(ax1)
    ax1.plot(t, px, lw=1.8, color="#1D3557", label="二维码中心像素误差 (px)")
    ax1.axhline(2.2, color="#2A9D8F", ls=":", lw=1.3, label="对准阈值")
    ax1.set_title("1. 夹爪相机 ArUco 居中误差")
    ax1.set_xlabel("时间 (s)")
    ax1.set_ylabel("像素误差 (px)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2 = fig.add_subplot(2, 2, 2)
    _shade(ax2)
    ax2.plot(t, xy, lw=1.8, color="#264653", label="横向 XY 误差 (mm)")
    ax2.plot(t, z, lw=1.8, color="#E76F51", label="高度 Z 误差 (mm)")
    ax2.set_title("2. SO-101 末端与二维码空间误差")
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("位置误差 (mm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    ax3 = fig.add_subplot(2, 2, 3)
    _shade(ax3)
    ax3.plot(t, yaw, lw=1.8, color="#2A9D8F", label="偏航 Yaw 误差 (deg)")
    ax3.plot(t, [r.tilt_deg for r in records], lw=1.5, ls="--", color="#E63946", label="竖直倾斜误差 (deg)")
    ax3.set_title("3. 偏航与垂直姿态误差")
    ax3.set_xlabel("时间 (s)")
    ax3.set_ylabel("角度误差 (deg)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5)

    ax4 = fig.add_subplot(2, 2, 4)
    _shade(ax4)
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    for j, nm in enumerate(names):
        ax4.plot(t, q_hist[:, j], lw=1.4, label=nm)
    ax4.set_title("4. SO-101 五轴关节角度变化")
    ax4.set_xlabel("时间 (s)")
    ax4.set_ylabel("关节角 (deg)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="best", fontsize=7.5, ncol=2)

    last = records[-1]
    fig.suptitle(
        f"MuJoCo SO-101 移动二维码自动对准与下放仿真 | 最终误差: XY={last.xy_mm:.2f}mm, Z={last.z_mm:.2f}mm, Yaw={last.yaw_deg:.2f}°",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)


def run_headless(args: argparse.Namespace) -> int:
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    kin = SO101Kinematics(model)
    detector = MuJoCoArucoDetector(model)
    fsm = SO101AutoAlignFSM(kin, detector, auto_realign=True)
    renderer = mujoco.Renderer(model, height=480, width=640)

    # Initialize robot at hover pose
    q_cmd = kin.q_home.copy()
    data.qpos[:6] = q_cmd
    data.ctrl[:6] = q_cmd

    if args.demo_multi:
        targets = [
            (0.22, 0.05, 30.0),
            (0.19, -0.06, -40.0),
            (0.24, 0.01, 75.0),
        ]
    else:
        targets = [(args.target_x, args.target_y, args.target_yaw)]

    target_idx = 0
    set_qr_pose(data, *targets[0])
    mujoco.mj_forward(model, data)

    dt_phys = float(model.opt.timestep)
    substeps = 20  # 25 Hz control loop (dt_ctrl = 0.04 s)
    dt_ctrl = dt_phys * substeps
    max_ctrl_steps = 520 if args.demo_multi else 260

    records: List[MJRecord] = []
    frames_pil: List[Image.Image] = []
    done_hold = 0

    for c_step in range(max_ctrl_steps):
        for _ in range(substeps):
            data.ctrl[:6] = q_cmd
            mujoco.mj_step(model, data)

        T_wc = kin.get_cam_pose_cv(data)
        renderer.update_scene(data, camera="gripper_cam")
        rgb_grip = renderer.render()
        obs = detector.process(
            rgb_grip, T_wc, fsm.hover_height, fsm.state.value, draw_hud=bool(args.save_gif)
        )

        q_cmd = fsm.step_control(data, q_cmd, obs, dt_ctrl)
        xy_mm, z_mm, yaw_deg, tilt_deg = evaluate_dock_error(data, kin, fsm.dock_clearance)
        center_err_px = (
            float(np.linalg.norm(obs.center_px - np.array([detector.cx, detector.cy])))
            if obs.detected and obs.center_px is not None
            else float("nan")
        )
        records.append(
            MJRecord(
                t=c_step * dt_ctrl,
                state=fsm.state,
                q=data.qpos[:5].copy(),
                xy_mm=xy_mm,
                z_mm=z_mm,
                yaw_deg=yaw_deg,
                tilt_deg=tilt_deg,
                center_err_px=center_err_px,
            )
        )

        if args.save_gif and (c_step % 2 == 0 or fsm.state == MJAlignState.DONE):
            renderer.update_scene(data, camera="overview_cam")
            rgb_over = renderer.render()
            assert obs.hud_bgr is not None
            hud_rgb = cv2.cvtColor(obs.hud_bgr, cv2.COLOR_BGR2RGB)
            combined = np.hstack([rgb_over, hud_rgb])
            frames_pil.append(Image.fromarray(combined))

        if fsm.state == MJAlignState.DONE:
            done_hold += 1
            if done_hold == 1:
                print(
                    f"[Target {target_idx + 1}/{len(targets)} DONE @ t={c_step * dt_ctrl:.2f}s] "
                    f"XY={xy_mm:.2f}mm | Z={z_mm:.2f}mm | Yaw={yaw_deg:.2f}deg | Tilt={tilt_deg:.2f}deg"
                )
            if done_hold >= 12:
                done_hold = 0
                if target_idx + 1 < len(targets):
                    target_idx += 1
                    set_qr_pose(data, *targets[target_idx])
                    mujoco.mj_forward(model, data)
                    print(f"--> 移动二维码到目标 {target_idx + 1}: {targets[target_idx]}")
                else:
                    break

    renderer.close()

    if args.save_plot:
        out_plot = Path(args.save_plot)
        _save_analysis_plot(records, out_plot)
        print(f"已保存分析图: {out_plot}")

    if args.save_gif and frames_pil:
        out_gif = Path(args.save_gif)
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        frames_pil.extend([frames_pil[-1]] * 6)
        frames_pil[0].save(
            out_gif,
            save_all=True,
            append_images=frames_pil[1:],
            duration=80,
            loop=0,
            optimize=False,
        )
        print(f"已保存双栏仿真动画: {out_gif}")

    return 0 if fsm.state == MJAlignState.DONE else 1


def run_interactive(args: argparse.Namespace) -> int:
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    kin = SO101Kinematics(model)
    detector = MuJoCoArucoDetector(model)
    fsm = SO101AutoAlignFSM(kin, detector, auto_realign=True)

    q_cmd = kin.q_home.copy()
    data.qpos[:6] = q_cmd
    data.ctrl[:6] = q_cmd
    set_qr_pose(data, args.target_x, args.target_y, args.target_yaw)
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(7)
    manual_retract = {"flag": False}

    def on_key(keycode: int) -> None:
        pos = data.mocap_pos[0].copy()
        q_m = data.mocap_quat[0]
        yaw_rad = float(
            Rotation.from_quat([q_m[1], q_m[2], q_m[3], q_m[0]]).as_euler("xyz")[2]
        )
        step_xy = 0.015
        step_yaw = np.deg2rad(10.0)
        moved = False

        if keycode == ord("I"):
            pos[0] = float(np.clip(pos[0] + step_xy, 0.14, 0.27))
            moved = True
        elif keycode == ord("K"):
            pos[0] = float(np.clip(pos[0] - step_xy, 0.14, 0.27))
            moved = True
        elif keycode == ord("J"):
            pos[1] = float(np.clip(pos[1] + step_xy, -0.11, 0.11))
            moved = True
        elif keycode == ord("L"):
            pos[1] = float(np.clip(pos[1] - step_xy, -0.11, 0.11))
            moved = True
        elif keycode == ord("U"):
            yaw_rad += step_yaw
            moved = True
        elif keycode == ord("O"):
            yaw_rad -= step_yaw
            moved = True
        elif keycode == ord("R"):
            pos[0] = float(rng.uniform(0.16, 0.25))
            pos[1] = float(rng.uniform(-0.08, 0.08))
            yaw_rad = float(np.deg2rad(rng.uniform(-65.0, 65.0)))
            moved = True
        elif keycode == ord(" "):
            manual_retract["flag"] = True

        if moved:
            set_qr_pose(data, pos[0], pos[1], float(np.rad2deg(yaw_rad)), z=pos[2])

    print("=" * 72)
    print("MuJoCo SO-101 交互式移动二维码自动对准与下放仿真已启动")
    print("  [鼠标拖拽二维码] : 双击二维码底座 -> 按住 Ctrl + 右键拖动平移 / 左键拖动旋转")
    print("  [键盘移动二维码] : I/K 前后, J/L 左右, U/O 旋转偏航, R 随机移动")
    print("  [重新抬起对准]   : Space 空格键")
    print("=" * 72)

    renderer = mujoco.Renderer(model, height=480, width=640)
    dt_phys = float(model.opt.timestep)
    substeps = 20
    dt_ctrl = dt_phys * substeps

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            while viewer.is_running():
                t0 = time.perf_counter()
                if manual_retract["flag"]:
                    manual_retract["flag"] = False
                    p_tcp, _ = kin.get_tcp_pose(data)
                    fsm.trigger_retract(p_tcp)

                for _ in range(substeps):
                    data.ctrl[:6] = q_cmd
                    mujoco.mj_step(model, data)

                T_wc = kin.get_cam_pose_cv(data)
                renderer.update_scene(data, camera="gripper_cam")
                rgb_grip = renderer.render()
                obs = detector.process(
                    rgb_grip,
                    T_wc,
                    fsm.hover_height,
                    fsm.state.value,
                    draw_hud=not args.no_cam_window,
                )
                q_cmd = fsm.step_control(data, q_cmd, obs, dt_ctrl)
                viewer.sync()

                if not args.no_cam_window and obs.hud_bgr is not None:
                    cv2.imshow("SO-101 Gripper Camera (Coaxial)", obs.hud_bgr)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                elapsed = time.perf_counter() - t0
                if elapsed < dt_ctrl:
                    time.sleep(dt_ctrl - elapsed)
    finally:
        renderer.close()
        if not args.no_cam_window:
            cv2.destroyAllWindows()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MuJoCo SO-101 movable QR code auto-alignment and descent"
    )
    parser.add_argument("--headless", action="store_true", help="Run offscreen without GUI")
    parser.add_argument(
        "--demo-multi",
        action="store_true",
        help="Move QR code across 3 positions/orientations sequentially",
    )
    parser.add_argument("--target-x", type=float, default=0.22, help="Initial QR X (m)")
    parser.add_argument("--target-y", type=float, default=0.04, help="Initial QR Y (m)")
    parser.add_argument("--target-yaw", type=float, default=35.0, help="Initial QR Yaw (deg)")
    parser.add_argument("--no-cam-window", action="store_true", help="Hide OpenCV camera window")
    parser.add_argument("--save-gif", type=str, default="", help="Output path for dual-panel GIF")
    parser.add_argument("--save-plot", type=str, default="", help="Output path for curves PNG")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.headless or not os.environ.get("DISPLAY"):
        return run_headless(args)
    return run_interactive(args)


if __name__ == "__main__":
    raise SystemExit(main())
