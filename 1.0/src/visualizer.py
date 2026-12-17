"""3D trajectory plotting, dual-panel animation GIF export, and optional live preview."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import cv2
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from controller import AlignState
from simulator import SimResult, StepRecord


def _configure_matplotlib_fonts() -> None:
    """Configure CJK-capable sans-serif fonts and clean minus sign rendering."""
    matplotlib.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "WenQuanYi Micro Hei",
        "AR PL UKai CN",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


_STATE_COLORS = {
    AlignState.SEARCH: "#E6E6FA",
    AlignState.VISUAL_ALIGN: "#DCEEFB",
    AlignState.OFFSET_COMPENSATE: "#FFF2CC",
    AlignState.DESCEND_ASSEMBLE: "#E2F0D9",
    AlignState.DONE: "#D5E8D4",
    AlignState.FAILED: "#F8CECC",
}


def _draw_3d_scene(ax, result: SimResult, rec: StepRecord, trail_xyz: np.ndarray) -> None:
    """Render robot arm, workbench, launcher housing, ArUco marker, and TCP trail in 3D."""
    ax.cla()
    ax.set_xlim(-0.15, 0.65)
    ax.set_ylim(-0.35, 0.35)
    ax.set_zlim(0.0, 0.55)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=28, azim=-50)
    ax.set_title(
        f"{result.arm.name.upper()} | {rec.state.value} | t={rec.t:.2f}s",
        fontsize=11,
        fontweight="bold",
    )

    # Workbench floor
    gx, gy = np.meshgrid([-0.1, 0.6], [-0.3, 0.3])
    ax.plot_surface(gx, gy, np.zeros_like(gx), alpha=0.12, color="#708090", shade=False)

    # Launcher housing top plate and ArUco marker quad in world {B}
    ls = 0.5 * result.config.target.launcher_size
    l_corners_t = np.array(
        [[-ls, ls, -0.002, 1], [ls, ls, -0.002, 1], [ls, -ls, -0.002, 1], [-ls, -ls, -0.002, 1]]
    )
    l_world = (result.T_base_tag_gt @ l_corners_t.T).T[:, :3]
    ax.add_collection3d(
        Poly3DCollection([l_world], facecolors="#4F5D75", edgecolors="#2D3142", alpha=0.75, linewidths=1.2)
    )

    ms = 0.5 * result.config.camera.marker_size
    m_corners_t = np.array(
        [[-ms, ms, 0.0, 1], [ms, ms, 0.0, 1], [ms, -ms, 0.0, 1], [-ms, -ms, 0.0, 1]]
    )
    m_world = (result.T_base_tag_gt @ m_corners_t.T).T[:, :3]
    ax.add_collection3d(
        Poly3DCollection([m_world], facecolors="#F4F4F4", edgecolors="#111111", alpha=0.95, linewidths=1.5)
    )

    # Docking center marker
    p_dock = result.T_base_dock_gt[:3, 3]
    ax.scatter([p_dock[0]], [p_dock[1]], [p_dock[2]], color="#FF8C00", s=55, zorder=5, label="Dock")

    # Arm links & joints
    pts = rec.link_points
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color="#1F77B4", linewidth=4.0, markersize=6)
    ax.scatter([0.0], [0.0], [0.0], color="#222222", s=80, marker="^")

    # TCP & Camera frame axes
    p_ee = rec.T_base_ee[:3, 3]
    R_ee = rec.T_base_ee[:3, :3]
    axis_len = 0.045
    for idx, col in enumerate(["#E63946", "#2A9D8F", "#264653"]):
        vec = R_ee[:, idx] * axis_len
        ax.plot([p_ee[0], p_ee[0] + vec[0]], [p_ee[1], p_ee[1] + vec[1]], [p_ee[2], p_ee[2] + vec[2]], color=col, lw=2.0)

    p_cam = rec.T_base_cam[:3, 3]
    ax.scatter([p_cam[0]], [p_cam[1]], [p_cam[2]], color="#00B4D8", s=35)

    if len(trail_xyz) > 1:
        ax.plot(trail_xyz[:, 0], trail_xyz[:, 1], trail_xyz[:, 2], "--", color="#E76F51", lw=1.4, alpha=0.85)


def save_analysis_plot(result: SimResult, out_path: str | Path) -> Path:
    """Save 2x2 summary figure with pixel error, 3D docking error, joint angles, and 3D path."""
    _configure_matplotlib_fonts()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    recs = result.records
    t = np.array([r.t for r in recs], dtype=float)
    center_px = np.array([r.center_err_px for r in recs], dtype=float)
    corner_px = np.array([r.mean_corner_err_px for r in recs], dtype=float)
    xy_mm = np.array([r.dock_xy_err_m * 1000.0 for r in recs], dtype=float)
    z_mm = np.array([r.dock_z_err_m * 1000.0 for r in recs], dtype=float)
    yaw_deg = np.array([np.rad2deg(r.dock_yaw_err_rad) for r in recs], dtype=float)
    q_hist = np.array([r.q for r in recs], dtype=float)
    ee_xyz = np.array([r.T_base_ee[:3, 3] for r in recs], dtype=float)

    fig = Figure(figsize=(13.5, 9.2), dpi=150)
    FigureCanvasAgg(fig)

    # Shade background by FSM state on time-series axes
    def _shade_states(ax) -> None:
        start_i = 0
        for i in range(1, len(recs) + 1):
            if i == len(recs) or recs[i].state != recs[start_i].state:
                col = _STATE_COLORS.get(recs[start_i].state, "#EEEEEE")
                t0 = t[start_i]
                t1 = t[i - 1] if i < len(recs) else t[-1]
                ax.axvspan(t0, t1, color=col, alpha=0.55, zorder=0)
                start_i = i

    # 1. Image pixel error
    ax1 = fig.add_subplot(2, 2, 1)
    _shade_states(ax1)
    ax1.plot(t, center_px, label="中心像素误差 (px)", lw=2.0, color="#1D3557")
    ax1.plot(t, corner_px, label="四角点均值误差 (px)", lw=1.8, linestyle="--", color="#E63946")
    ax1.axhline(result.config.controller.pixel_tol, color="#2A9D8F", ls=":", lw=1.3, label="对准阈值")
    ax1.set_title("1. 相机图像对准误差曲线 (IBVS/特征跟踪)")
    ax1.set_xlabel("时间 (s)")
    ax1.set_ylabel("像素误差 (px)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    # 2. Ground-truth 3D docking error
    ax2 = fig.add_subplot(2, 2, 2)
    _shade_states(ax2)
    ax2.plot(t, xy_mm, label="横向 XY 误差 (mm)", lw=2.0, color="#264653")
    ax2.plot(t, z_mm, label="高度 Z 误差 (mm)", lw=2.0, color="#E76F51")
    ax2.plot(t, yaw_deg, label="偏航 Yaw 误差 (deg)", lw=1.8, linestyle="-.", color="#2A9D8F")
    ax2.set_title("2. 末端装配体与靶标真值误差收敛过程")
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("误差 (mm / deg)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    # 3. Joint trajectories
    ax3 = fig.add_subplot(2, 2, 3)
    _shade_states(ax3)
    for j in range(q_hist.shape[1]):
        if result.arm.name == "scara" and j == 2:
            ax3.plot(t, q_hist[:, j] * 1000.0, label="q3 Z丝杠 (mm)", lw=1.8)
        else:
            ax3.plot(t, np.rad2deg(q_hist[:, j]), label=f"q{j+1} (deg)", lw=1.6)
    ax3.set_title(f"3. {result.arm.name.upper()} 关节空间运动轨迹")
    ax3.set_xlabel("时间 (s)")
    ax3.set_ylabel("关节位置 (deg / mm)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best", fontsize=8, ncol=2)

    # 4. 3D trajectory & final arm configuration
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    _draw_3d_scene(ax4, result, recs[-1], ee_xyz)
    ax4.set_title("4. 末端三维轨迹与最终装配姿态", fontsize=11)

    m = result.final_metrics
    status_str = "成功" if result.success else "未完成"
    fig.suptitle(
        f"RMUL 发射机构视觉自动对准与下放仿真 ({result.arm.name.upper()} | {result.config.controller.mode.upper()}) — "
        f"{status_str} | XY={m['dock_xy_err_mm']:.2f}mm, Z={m['dock_z_err_mm']:.2f}mm, Yaw={m['dock_yaw_err_deg']:.2f}°",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    return out_path


def save_simulation_gif(result: SimResult, out_path: str | Path, fps: int = 18) -> Path:
    """Export dual-panel (3D arm + simulated camera HUD) animated GIF."""
    _configure_matplotlib_fonts()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames_pil: List[Image.Image] = []
    trail: List[np.ndarray] = []

    fig = Figure(figsize=(6.4, 4.8), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")

    for rec in result.records:
        trail.append(rec.T_base_ee[:3, 3])
        if rec.frame_bgr is None:
            continue
        _draw_3d_scene(ax, result, rec, np.array(trail, dtype=float))
        fig.tight_layout()
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        left_rgb = cv2.resize(rgba[:, :, :3], (640, 480), interpolation=cv2.INTER_AREA)
        right_rgb = cv2.cvtColor(rec.frame_bgr, cv2.COLOR_BGR2RGB)
        if right_rgb.shape[:2] != (480, 640):
            right_rgb = cv2.resize(right_rgb, (640, 480), interpolation=cv2.INTER_AREA)
        combined = np.hstack([left_rgb, right_rgb])
        frames_pil.append(Image.fromarray(combined))

    if not frames_pil:
        raise RuntimeError("No rendered camera frames available; run simulator with render_frames=True.")

    # Hold final frame briefly at the end
    frames_pil.extend([frames_pil[-1]] * max(1, fps // 2))
    duration_ms = max(20, int(round(1000.0 / fps)))
    frames_pil[0].save(
        out_path,
        save_all=True,
        append_images=frames_pil[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out_path


def show_live_simulation(result: SimResult) -> None:
    """Display interactive live animation when a display server is available."""
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("No DISPLAY found; pass --headless to run without GUI.")
    _configure_matplotlib_fonts()
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 5.2))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    axcam = fig.add_subplot(1, 2, 2)
    trail: List[np.ndarray] = []

    for rec in result.records:
        trail.append(rec.T_base_ee[:3, 3])
        if rec.frame_bgr is None:
            continue
        _draw_3d_scene(ax3d, result, rec, np.array(trail, dtype=float))
        axcam.cla()
        axcam.imshow(cv2.cvtColor(rec.frame_bgr, cv2.COLOR_BGR2RGB))
        axcam.set_axis_off()
        axcam.set_title("Camera Feed & PnP / IBVS Overlay")
        plt.pause(0.03)
    plt.show()
