"""
docscan.detect.features -- Member A. Feature vector of one candidate (PLAN A3).

    FEATURE_NAMES                              -> List[str]  (order is part of the trained model)
    extract_features(scene, cand, cfg)         -> np.ndarray float32 (len(FEATURE_NAMES),)
    rectify_thumbnail(scene, quad, long_side)  -> BGR thumbnail of the quad (A's own warp)

Groups: geometry, edge/texture, text-likeness, colour, border contrast. Text-likeness is
computed on a 256 px thumbnail (O2); the rest on 128 px. Never reorder FEATURE_NAMES after
a model is trained (append only, then retrain).
"""
from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from ..geometry import quad_area, quad_edge_lengths
from ..types import Candidate

log = logging.getLogger("docscan.detect.features")

FEATURE_NAMES: List[str] = [
    # geometry
    "aspect_ratio", "area_frac", "solidity", "quad_fit", "angle_dev", "edge_len_ratio_h", "edge_len_ratio_v",
    # edge / texture (128 px)
    "edge_density", "lap_var", "grad_mean", "local_std_mean", "entropy_gray",
    # text-likeness (256 px)
    "ink_frac", "n_components", "comp_size_median", "row_profile_var", "row_autocorr_peak", "stroke_regularity",
    # colour (128 px)
    "sat_mean", "val_std", "white_frac", "hue_entropy", "dominant_color_count",
    # border contrast
    "ring_contrast",
    # A6.2 broadened set (appended: aimed at ruled paper, book covers, photo prints)
    "line_ink_frac", "char_fill_ratio", "row_start_std", "sat_high_frac", "sat_center_border_diff",
]


def rectify_thumbnail(scene: np.ndarray, quad: np.ndarray, long_side: int = 128) -> np.ndarray:
    """Fronto-parallel thumbnail of `quad` (ordered, full-res) with the given long side.
    The aspect ratio follows the quad's edge lengths (no squashing to a square)."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    e = quad_edge_lengths(q)
    w, h = max(e[0], e[2]), max(e[1], e[3])
    s = long_side / max(w, h, 1e-6)
    tw, th = max(2, int(round(w * s))), max(2, int(round(h * s)))
    src = scene
    if s < 0.5:
        # warpPerspective has no INTER_AREA: shrink the quad's crop with INTER_AREA first, so the
        # warp itself only halves the size (aliasing would invent "text" edges on fine textures)
        hgt, wid = scene.shape[:2]
        x0, y0 = (max(0, int(np.floor(v))) for v in q.min(axis=0))
        x1, y1 = min(wid, int(np.ceil(q[:, 0].max())) + 1), min(hgt, int(np.ceil(q[:, 1].max())) + 1)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            f = 2.0 * s
            crop = scene[y0:y1, x0:x1]
            src = cv2.resize(crop, (max(2, int(round(crop.shape[1] * f))), max(2, int(round(crop.shape[0] * f)))),
                             interpolation=cv2.INTER_AREA)
            q = (q - np.array([x0, y0], np.float32)) * np.float32(f)
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(src, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _entropy(values: np.ndarray, bins: int, rng=(0, 256), weights=None) -> float:
    hist, _ = np.histogram(values, bins=bins, range=rng, weights=weights)
    p = hist.astype(np.float64)
    tot = p.sum()
    if tot <= 0:
        return 0.0
    p = p[p > 0] / tot
    return float(-(p * np.log2(p)).sum())


def _row_features(ink: np.ndarray) -> tuple:
    """Variance of the horizontal ink projection and its strongest non-zero-lag autocorrelation
    (periodic text lines). Computed for both orientations; the larger value is kept, because a
    candidate rotated by 90 degrees has vertical text lines."""
    best_var, best_ac = 0.0, 0.0
    for m in (ink, ink.T):
        prof = m.mean(axis=1).astype(np.float64)
        if len(prof) < 8:
            continue
        best_var = max(best_var, float(prof.var()))
        p = prof - prof.mean()
        den = float((p * p).sum())
        if den <= 1e-12:
            continue
        ac = np.correlate(p, p, mode="full")[len(p) - 1:] / den
        lo = max(2, len(p) // 100)  # skip the trivial peak at lag 0 and its shoulder
        hi = len(p) // 3            # at least 3 periods must fit
        if hi > lo:
            best_ac = max(best_ac, float(ac[lo:hi].max()))
    return best_var, best_ac


def _line_ink_frac(ink: np.ndarray, frac: float) -> float:
    """Share of ink lying on long straight horizontal / vertical strokes (ruled lines, borders,
    frames): high for ruled paper and framed covers, low for text."""
    tot = int(ink.sum())
    if tot == 0:
        return 0.0
    h, w = ink.shape
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(frac * w)), 1)))
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(frac * h)))))
    return float(np.count_nonzero(hor | ver)) / tot


def _row_start_std(ink: np.ndarray) -> float:
    """Spread of the left edge of the ink rows (std / width): text has an aligned margin, texture and
    pictures do not. The smaller of the two orientations is kept (pages rotated by 90 degrees)."""
    best = 1.0
    for m in (ink, ink.T):
        rows = m[m.sum(axis=1) >= max(2, m.shape[1] // 50)]
        if len(rows) < 4:
            continue
        starts = rows.argmax(axis=1).astype(np.float64)
        best = min(best, float(starts.std() / m.shape[1]))
    return best


def _ring_contrast(scene: np.ndarray, q: np.ndarray, frac: float) -> float:
    """Mean grey in a thin ring just inside the quad minus a ring just outside, in [-1,1].
    Computed in a local crop (full-size masks per candidate would be slow)."""
    c = q.mean(axis=0)
    inner, outer = c + (q - c) * (1 - frac), c + (q - c) * (1 + frac)
    h, w = scene.shape[:2]
    x0, y0 = np.floor(outer.min(axis=0)).astype(int)
    x1, y1 = np.ceil(outer.max(axis=0)).astype(int) + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0
    crop = scene[y0:y1, x0:x1]
    if crop.ndim == 3:  # convert only the crop: a full-scene conversion per candidate is slow
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    off = np.array([x0, y0], np.float32)

    def mask(poly):
        m = np.zeros(crop.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(poly - off).astype(np.int32).reshape(-1, 1, 2), 1)
        return m.astype(bool)

    m_in, m_q, m_out = mask(inner), mask(q), mask(outer)
    ring_in, ring_out = m_q & ~m_in, m_out & ~m_q
    if ring_in.sum() < 5 or ring_out.sum() < 5:
        return 0.0
    return float((crop[ring_in].mean() - crop[ring_out].mean()) / 255.0)


def extract_features(scene: np.ndarray, cand: Candidate, cfg) -> np.ndarray:
    """Feature vector (float32, len(FEATURE_NAMES)) of one candidate. Zeros for a degenerate
    quad; never NaN / inf. Deterministic (no randomness)."""
    n = len(FEATURE_NAMES)
    try:
        fc = cfg.cascade.features
        q = np.asarray(cand.quad, np.float32).reshape(4, 2)
        h, w = scene.shape[:2]
        qa = quad_area(q)
        e = quad_edge_lengths(q)
        if qa < 16 or e.min() < 2 or not np.all(np.isfinite(q)):
            return np.zeros(n, np.float32)
        f = {}

        # ---- geometry
        wq, hq = max(e[0], e[2]), max(e[1], e[3])
        f["aspect_ratio"] = max(wq, hq) / max(min(wq, hq), 1e-6)
        f["area_frac"] = qa / float(h * w)
        if cand.contour is not None and len(cand.contour) >= 3:
            ca = float(cv2.contourArea(cand.contour))
            ha = float(cv2.contourArea(cv2.convexHull(cand.contour)))
            f["solidity"] = ca / ha if ha > 0 else 0.0
        else:
            f["solidity"] = 1.0  # no contour (Hough / split proposal): no evidence of raggedness
        f["quad_fit"] = float(cand.quad_fit)
        ang = []
        for i in range(4):
            a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
            cosv = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
            ang.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
        f["angle_dev"] = float(np.mean(np.abs(np.asarray(ang) - 90.0)))
        f["edge_len_ratio_h"] = min(e[0], e[2]) / max(e[0], e[2], 1e-6)
        f["edge_len_ratio_v"] = min(e[1], e[3]) / max(e[1], e[3], 1e-6)

        # ---- edge / texture on the small thumbnail
        small = rectify_thumbnail(scene, q, int(fc.thumb_side))
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        med = float(np.median(g))
        edges = cv2.Canny(g, max(0.0, 0.67 * med), min(255.0, 1.33 * med) + 1)
        f["edge_density"] = float((edges > 0).mean())
        f["lap_var"] = float(np.log1p(cv2.Laplacian(g, cv2.CV_64F).var()))
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        f["grad_mean"] = float(np.sqrt(gx * gx + gy * gy).mean() / 255.0)
        gf = g.astype(np.float32)
        mu = cv2.blur(gf, (7, 7))
        f["local_std_mean"] = float(np.sqrt(np.maximum(cv2.blur(gf * gf, (7, 7)) - mu * mu, 0)).mean() / 255.0)
        f["entropy_gray"] = _entropy(g, 64)

        # ---- text-likeness on the large thumbnail (O2)
        big = rectify_thumbnail(scene, q, int(fc.text_thumb_side))
        gb = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        long_side = max(gb.shape)
        mx, my = (int(round(fc.text_margin_frac * v)) for v in (gb.shape[1], gb.shape[0]))
        if gb.shape[0] - 2 * my >= 8 and gb.shape[1] - 2 * mx >= 8:
            gb = gb[my:gb.shape[0] - my, mx:gb.shape[1] - mx]
        block = max(3, int(fc.ink_block_frac * long_side) | 1)
        ink = cv2.adaptiveThreshold(gb, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, float(fc.ink_c))
        f["ink_frac"] = float(ink.mean())
        nl, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        hs = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64)
        ws = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
        lo, hi = fc.char_h_frac[0] * long_side, fc.char_h_frac[1] * long_side
        # character-sized blobs: plausible height, not a long line (ruled paper) or a speck
        ok = (hs >= max(2.0, lo)) & (hs <= hi) & (ws <= 3 * hi)
        f["n_components"] = float(np.log1p(ok.sum()))
        f["comp_size_median"] = float(np.median(hs[ok]) / long_side) if ok.any() else 0.0
        f["stroke_regularity"] = float(hs[ok].std() / max(hs[ok].mean(), 1e-6)) if ok.sum() >= 3 else 0.0
        f["row_profile_var"], f["row_autocorr_peak"] = _row_features(ink.astype(np.float32))
        f["line_ink_frac"] = _line_ink_frac(ink, float(fc.line_len_frac))
        char_px = stats[1:, cv2.CC_STAT_AREA][ok].sum() if ok.any() else 0
        f["char_fill_ratio"] = float(char_px) / max(int(ink.sum()), 1)
        f["row_start_std"] = _row_start_std(ink)

        # ---- colour on the small thumbnail
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0], hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
        f["sat_mean"] = float(ss.mean() / 255.0)
        f["val_std"] = float(vv.std() / 255.0)
        f["white_frac"] = float(((vv > 180) & (ss < 40)).mean())
        # hue only means something where there is colour: weight by saturation
        f["hue_entropy"] = _entropy(hh.ravel(), 18, (0, 180), weights=ss.ravel())
        qz = (small // 64).reshape(-1, 3).astype(np.int32)
        counts = np.bincount(qz[:, 0] * 16 + qz[:, 1] * 4 + qz[:, 2], minlength=64)
        f["dominant_color_count"] = float((counts > 0.05 * counts.sum()).sum())
        f["sat_high_frac"] = float((ss > float(fc.sat_high)).mean())
        # photo prints: saturated picture inside a white border -> centre much more colourful than edge
        hh_, ww_ = ss.shape
        cy, cx = slice(hh_ // 4, hh_ - hh_ // 4), slice(ww_ // 4, ww_ - ww_ // 4)
        border = np.ones_like(ss, bool)
        border[cy, cx] = False
        f["sat_center_border_diff"] = float((ss[cy, cx].mean() - ss[border].mean()) / 255.0) if border.any() else 0.0

        # ---- border contrast in the scene
        f["ring_contrast"] = _ring_contrast(scene, q, float(fc.ring_frac))

        vec = np.array([f[k] for k in FEATURE_NAMES], np.float32)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    except (cv2.error, ValueError, IndexError) as e:
        log.warning("extract_features failed (%s); returning zeros", e)
        return np.zeros(n, np.float32)
