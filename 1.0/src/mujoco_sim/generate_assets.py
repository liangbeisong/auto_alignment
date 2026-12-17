"""Generate high-contrast ArUco texture PNG for MuJoCo movable QR target."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_aruco_texture(
    out_path: Path,
    marker_id: int = 7,
    tex_size: int = 256,
    quiet_px: int = 32,
) -> Path:
    """Create a square RGB PNG with white quiet-zone border around an ArUco marker."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    else:
        aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)

    inner_px = tex_size - 2 * quiet_px
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, inner_px)
    else:
        marker = np.zeros((inner_px, inner_px), dtype=np.uint8)
        cv2.aruco.drawMarker(aruco_dict, marker_id, inner_px, marker, 1)

    canvas = np.full((tex_size, tex_size), 245, dtype=np.uint8)
    canvas[quiet_px : quiet_px + inner_px, quiet_px : quiet_px + inner_px] = marker
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    cv2.imwrite(str(out_path), rgb)
    return out_path


if __name__ == "__main__":
    p = generate_aruco_texture(Path(__file__).resolve().parent / "textures" / "aruco_id7.png")
    print("Generated:", p)
