"""
Automatic page orientation (quarter turns) for rectified documents.

    estimate_upright_k(gray, cfg) -> int          # np.rot90(gray, k) is upright
    rotate_rectified(rect, k)     -> RectifiedDoc # image, quad and H turned consistently
    rotate_enhanced(enh, k)       -> EnhancedDoc

The detector cannot know which side of a page is up, so a rectified page can come out turned by
a multiple of 90 degrees. Two classical cues decide:

1. Axis: text lines make the row profile of the ink strongly periodic (lines and gaps), the
   column profile much less so. A page is turned sideways only if the column profile is clearly
   stronger (cfg.rectify.orient.min_axis_ratio).
2. Up vs down: within a line of Latin text there is more ink just ABOVE the x-height band
   (ascenders, capitals) than just below it (descenders). This is reliable on prose and weak on
   all-caps receipts and ID cards, and most pages already come out upright, so an upright-axis
   page is only turned upside down when the evidence is strong (cfg.rectify.orient.min_flip_score).
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import cv2
import numpy as np

from ..types import EnhancedDoc, RectifiedDoc


def _ink(gray: np.ndarray, work_side: int = 900) -> np.ndarray:
    """Binary ink mask (dark on light) on a copy with long side `work_side`, border trimmed."""
    h, w = gray.shape[:2]
    s = work_side / max(h, w)
    g = cv2.resize(gray, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    blk = max(15, int(min(g.shape) * 0.08) | 1)
    ink = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 12)
    m = int(0.03 * min(g.shape))  # desk or shadow left along the crop edge is not text
    if m > 0:
        ink[:m] = 0; ink[-m:] = 0; ink[:, :m] = 0; ink[:, -m:] = 0
    return ink


def _line_strength(ink: np.ndarray) -> float:
    """Relative variation of the (lightly smoothed) row profile: high when rows hold text lines."""
    r = np.convolve(ink.mean(axis=1).astype(np.float64), np.ones(3) / 3, mode="same")
    return float(r.std() / (r.mean() + 1e-6))


def ascender_score(ink: np.ndarray) -> float:
    """Mean over text lines of (ink above the x-height band - ink below) / (both); > 0 = upright."""
    r = ink.mean(axis=1).astype(np.float64)
    if r.max() <= 0:
        return 0.0
    on = r > max(0.02, 0.25 * r.max())
    total, n, y, H = 0.0, 0, 0, len(r)
    while y < H:
        if not on[y]:
            y += 1
            continue
        y0 = y
        while y < H and on[y]:
            y += 1
        core = r[y0:y]
        if len(core) < 3:
            continue
        idx = np.where(core >= 0.5 * core.max())[0]   # x-height band: the densest rows of the line
        c0, c1 = y0 + idx[0], y0 + idx[-1]
        hgt = max(1, c1 - c0)
        above, below = r[max(0, c0 - hgt):c0].sum(), r[c1 + 1:min(H, c1 + 1 + hgt)].sum()
        if above + below > 0:
            total += (above - below) / (above + below)
            n += 1
    return total / n if n else 0.0


def estimate_upright_k(gray: np.ndarray, cfg) -> int:
    """Quarter turns k (counter-clockwise, as np.rot90) that make the page upright."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if min(gray.shape[:2]) < 16:
        return 0
    ink = _ink(gray)
    o = cfg.rectify.orient
    # turn sideways only if the lines clearly run along y: on ID cards (a photo, few lines)
    # the two profiles are close and a plain comparison turns many upright cards
    rows, cols = _line_strength(ink), _line_strength(ink.T)
    if rows + cols <= 1e-6:  # blank page: no text to go by
        return 0
    k0 = 1 if cols > float(o.min_axis_ratio) * rows else 0
    a = ascender_score(np.rot90(ink, k0))
    if k0 == 0:  # most pages already come out upright: turn over only on strong evidence
        k = 2 if a < -float(o.min_flip_score) else 0
    else:
        k = 1 if a >= 0 else 3  # sideways: no prior between the two directions
    oc = o.get("osd")
    if oc is not None and bool(oc.enabled):
        ratio = max(rows, cols) / max(min(rows, cols), 1e-6)
        if ratio < float(oc.axis_uncertain) or abs(a) < float(oc.flip_uncertain):
            k = _second_opinion(gray, k, ratio < float(oc.axis_uncertain), oc)
    return k


def osd_rotation(gray: np.ndarray, min_conf: float) -> Optional[int]:
    """Quarter turns (np.rot90 k) that Tesseract's orientation detection (OSD, character shapes of
    any script it knows) says make the page upright; None if Tesseract is missing, finds too few
    characters, or is less confident than `min_conf`."""
    try:
        import pytesseract
        from pytesseract import Output
        h, w = gray.shape[:2]
        s = min(1.0, 2000 / max(h, w))
        g = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
        r = pytesseract.image_to_osd(g, config="--psm 0 -c min_characters_to_try=12", output_type=Output.DICT)
    except Exception:  # not installed, too little text ("Too few characters"), timeouts
        return None
    if float(r.get("orientation_conf", 0.0)) < min_conf:
        return None
    return (-(int(r.get("rotate", 0)) // 90)) % 4  # 'rotate' = degrees CLOCKWISE; np.rot90 turns counter-clockwise


def _second_opinion(gray: np.ndarray, k: int, axis_unsure: bool, oc) -> int:
    """P7: the classical cues are unsure. Ask Tesseract OSD; without an answer, a page much longer
    than wide is a receipt (or a ticket strip) whose text runs across the short side, so its long
    side should end up vertical."""
    ko = osd_rotation(gray, float(oc.min_conf))
    if ko is not None:
        return ko
    if axis_unsure:
        h, w = gray.shape[:2]
        if max(h, w) / max(min(h, w), 1) >= float(oc.receipt_aspect):
            upright_tall = (k % 2 == 0) == (h > w)  # after k quarter turns, is the long side vertical?
            if not upright_tall:
                return (k + 1) % 4
    return k


def _rot90_matrix(k: int, h: int, w: int) -> np.ndarray:
    """3x3 matrix mapping pixel coords of an (h, w) image to those of np.rot90(image, k)."""
    M = np.eye(3)
    one = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # (x, y) -> (y, W-1-x)
    for _ in range(k % 4):
        step = one.copy()
        step[1, 2] = w - 1
        M = step @ M
        h, w = w, h
    return M


def rotate_rectified(rect: RectifiedDoc, k: int) -> RectifiedDoc:
    """`rect` turned k quarter turns counter-clockwise. The quad is rolled so that quad[i] still
    maps to output corner i (TL, TR, BR, BL) and H still maps scene -> rectified coordinates."""
    k %= 4
    if k == 0:
        return rect
    h, w = rect.image.shape[:2]
    return dataclasses.replace(rect, image=np.ascontiguousarray(np.rot90(rect.image, k)),
                               H=_rot90_matrix(k, h, w) @ rect.H,
                               quad=np.roll(np.asarray(rect.quad, np.float32), -k, axis=0))


def rotate_enhanced(enh: EnhancedDoc, k: int) -> EnhancedDoc:
    k %= 4
    if k == 0:
        return enh
    sm = None if enh.shadow_map is None else np.ascontiguousarray(np.rot90(enh.shadow_map, k))
    return dataclasses.replace(enh, gray=np.ascontiguousarray(np.rot90(enh.gray, k)), shadow_map=sm)
