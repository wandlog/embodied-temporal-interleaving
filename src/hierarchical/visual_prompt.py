"""Pure-RGB 2D visual tracker & reticle overlay (Visual Prompting, Mechanism C).

No 3D simulator ground-truth coordinates are read. Tracks the semantic target
selected by Cloud System-2 purely in 224x224 RGB image space (< 0.3 ms/frame)
and overlays a crisp cyan reticle ring so the local VLA focuses on the exact
object chosen by the planner without needing complex OOD language grounding.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

# RGB-based discriminative masks tuned for Isaac Sim RaytracedLighting wooden table
# (table is warm brown ~[107, 87, 66], arm is white/gray/black).
TARGET_COLORS = ("red", "blue", "yellow", "green_pad", "purple_pad")


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    if color == "red":
        return (r > 135) & (r - g > 60) & (r - b > 60)
    if color == "blue":
        # Pure vivid blue cube (rejects neutral gray floor/arm and pale table)
        return (b > 125) & (b - r > 55) & (b - g > 30) & (r < 145)
    if color == "yellow":
        return (r > 155) & (g > 135) & (r - b > 75) & (g - b > 60) & (np.abs(r - g) < 55)
    if color == "green_pad":
        return (g > 105) & (g - r > 35) & (g - b > 20)
    if color == "purple_pad":
        # Vivid magenta/purple pad (handles bright sRGB under RaytracedLighting: high R & B, lower G)
        return (r > 110) & (b > 120) & (r - g > 22) & (b - g > 25) & (np.abs(r - b) < 55)
    return np.zeros(rgb.shape[:2], dtype=bool)


def detect_target_2d(
    rgb: np.ndarray,
    color: str,
    prev_xy: Optional[Tuple[float, float]] = None,
    min_pixels: int = 10,
) -> Optional[Tuple[float, float, int]]:
    """Return (cx, cy, area_px) in pixel coordinates, or None if not visible."""
    if color not in TARGET_COLORS:
        return None
    mask = _color_mask(rgb, color)
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None
    if prev_xy is not None and len(xs) > 40:
        # Mild spatial gating around previous centroid to suppress specular outliers
        px, py = prev_xy
        d2 = (xs - px) ** 2 + (ys - py) ** 2
        near = d2 <= (55.0 ** 2)
        if np.count_nonzero(near) >= min_pixels:
            xs = xs[near]
            ys = ys[near]
    return float(np.median(xs)), float(np.median(ys)), int(len(xs))


def draw_reticle(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    radius: int = 16,
    thickness: int = 2,
    ring_rgb: Tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Return a copy of rgb with a crisp 2D cyan visual-prompt ring & 4 tick marks."""
    out = rgb.copy()
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist >= radius - thickness * 0.5) & (dist <= radius + thickness * 0.5)
    out[ring] = ring_rgb

    # Small center dot (2 px) for wrist centering precision
    dot = dist <= 2.2
    out[dot] = ring_rgb

    # 4 short outward crosshair ticks
    icx, icy = int(round(cx)), int(round(cy))
    tick = 5
    for d in range(radius + 1, radius + tick + 1):
        for tx, ty in ((icx + d, icy), (icx - d, icy), (icx, icy + d), (icx, icy - d)):
            if 0 <= tx < w and 0 <= ty < h:
                out[ty, tx] = ring_rgb
    return out


class VisualPromptTracker:
    """Maintains lightweight 2D RGB tracks for exterior and wrist cameras."""

    def __init__(self) -> None:
        self.prev_ext: Dict[str, Tuple[float, float]] = {}
        self.prev_wrist: Dict[str, Tuple[float, float]] = {}
        self.miss_ext: int = 0
        self.miss_wrist: int = 0

    def reset_target(self, color: str) -> None:
        self.prev_ext.pop(color, None)
        self.prev_wrist.pop(color, None)
        self.miss_ext = 0
        self.miss_wrist = 0

    def annotate_pair(
        self,
        ext_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        target_color: str,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float, int]], Optional[Tuple[float, float, int]]]:
        """Detect target_color in both RGB frames and draw the cyan visual prompt."""
        if target_color not in TARGET_COLORS:
            return ext_rgb, wrist_rgb, None, None

        is_pad = target_color.endswith("_pad")
        ext_r = 16 if is_pad else 11
        wri_r = 28 if is_pad else 20

        det_e = detect_target_2d(ext_rgb, target_color, self.prev_ext.get(target_color), min_pixels=8)
        if det_e is not None:
            self.prev_ext[target_color] = (det_e[0], det_e[1])
            self.miss_ext = 0
            ext_out = draw_reticle(ext_rgb, det_e[0], det_e[1], radius=ext_r, thickness=2)
        else:
            self.miss_ext += 1
            ext_out = ext_rgb

        det_w = detect_target_2d(wrist_rgb, target_color, self.prev_wrist.get(target_color), min_pixels=12)
        if det_w is not None:
            self.prev_wrist[target_color] = (det_w[0], det_w[1])
            self.miss_wrist = 0
            wri_out = draw_reticle(wrist_rgb, det_w[0], det_w[1], radius=wri_r, thickness=2)
        else:
            self.miss_wrist += 1
            wri_out = wrist_rgb

        return ext_out, wri_out, det_e, det_w
