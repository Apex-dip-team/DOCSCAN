"""
Member B owns this package.  PUBLIC CONTRACT:

    rectify(scene_bgr, det, cfg) -> RectifiedDoc

Warps the quad of `det` to an upright rectangle. Output is BGR uint8, long side
<= cfg.rectify.max_side. Because the detector cannot know which side is "up", the
result may be rotated by a multiple of 90 degrees relative to the printed page.

It never raises: a quad that can't be warped sensibly (tiny, a sliver, folded over itself,
NaN corners) is swapped for the minAreaRect box around its points, with a warning.
"""
from __future__ import annotations

import logging
from typing import Tuple

import cv2
import numpy as np

from ..geometry import is_convex_quad, order_quad, quad_area, quad_target_size
from ..types import Detection, RectifiedDoc
from ..validate import validate_rectified

log = logging.getLogger("docscan.enhance.rectify")

# warpPerspective has no INTER_AREA, so "area" is not offered here
_INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
           "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def degenerate_reason(q: np.ndarray, cfg) -> str:
    """Why this quad can't be rectified as it is ("" if it's fine)."""
    if not np.all(np.isfinite(q)):
        return "non-finite corners"
    o = order_quad(q)  # order first: corners given in a crossing order have zero area as-is
    if quad_area(o) < float(cfg.rectify.min_quad_area):
        return f"area {quad_area(o):.1f} px^2 is too small"
    if not is_convex_quad(o):
        return "not convex"
    # a corner angle near 0 or 180 degrees means three corners are almost on one line,
    # and the homography blows up along that side
    sin_min = np.sin(np.deg2rad(float(cfg.rectify.min_corner_angle_deg)))
    for i in range(4):
        a, b = o[i - 1] - o[i], o[(i + 1) % 4] - o[i]
        s = abs(float(a[0] * b[1] - a[1] * b[0])) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
        if s < sin_min:
            return f"corner {i} is almost straight"
    return ""


def fallback_quad(q: np.ndarray, scene_hw: Tuple[int, int]) -> np.ndarray:
    """A safe replacement: the minimum-area rectangle around the finite corners, at least
    2 px on each side; the whole scene if no corner is usable."""
    h, w = scene_hw
    pts = q[np.all(np.isfinite(q), axis=1)].astype(np.float32)
    if len(pts) == 0:
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts.reshape(-1, 1, 2))
    return cv2.boxPoints(((cx, cy), (max(rw, 2.0), max(rh, 2.0)), ang)).astype(np.float32)


def _warp(scene: np.ndarray, quad: np.ndarray, cfg, interp: int):
    w, h = quad_target_size(quad, cfg.rectify.max_side, cfg.rectify.min_side)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    # replicate the border: a quad poking slightly out of the frame gets edge pixels, not black
    img = cv2.warpPerspective(scene, H, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    return img, H.astype(np.float64)


def rectify(scene_bgr: np.ndarray, det: Detection, cfg) -> RectifiedDoc:
    """Fronto-parallel crop of det.quad. RectifiedDoc.H maps scene -> rectified coordinates."""
    name = str(cfg.rectify.interpolation).lower()
    interp = _INTERP.get(name)
    if interp is None:
        log.warning("unknown rectify.interpolation %r: using cubic", name)
        interp = cv2.INTER_CUBIC

    q = np.asarray(det.quad, np.float64).reshape(4, 2)
    reason = degenerate_reason(q, cfg)
    if reason:
        log.warning("det %s: degenerate quad (%s), using its minAreaRect box instead", det.det_id, reason)
        q = fallback_quad(q, scene_bgr.shape[:2])
    quad = order_quad(q)
    try:
        img, H = _warp(scene_bgr, quad, cfg, interp)
    except cv2.error as e:  # should not happen after the checks above, but never crash the scene
        log.warning("det %s: warp failed (%s), using the bounding box of the quad", det.det_id, e)
        x0, y0 = np.floor(quad.min(axis=0))
        x1, y1 = np.maximum(np.ceil(quad.max(axis=0)), [x0 + 2, y0 + 2])
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        img, H = _warp(scene_bgr, quad, cfg, interp)

    out = RectifiedDoc(det_id=det.det_id, image=img, H=H, quad=quad)
    if cfg.debug_validate:
        validate_rectified(out)
    return out
