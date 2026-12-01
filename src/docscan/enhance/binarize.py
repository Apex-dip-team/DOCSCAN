"""
Member B owns this file.  PUBLIC CONTRACT:

    binarize(enh, method, cfg) -> BinarizedDoc      # method in BINARIZE_METHODS
    binarize_all(enh, cfg)     -> Dict[str, BinarizedDoc]   # every method in cfg.binarize.methods

Output convention: uint8 {0,255}, 0 = ink, 255 = paper.

otsu / sauvola / niblack / wolf are the standard baselines, used as-is (wolf: P6, for faded print). "tuned" is ours: Sauvola at
several window sizes, a majority vote between them, then cleanup (blank areas forced to paper,
specks removed, small gaps in strokes closed, page-edge lines dropped).
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np
from skimage.filters import threshold_niblack, threshold_sauvola

from ..types import BINARIZE_METHODS, BinarizedDoc, EnhancedDoc
from ..validate import validate_binarized


def _odd(n) -> int:
    return max(3, int(n) | 1)


def _to_binary(ink: np.ndarray) -> np.ndarray:
    """Boolean ink mask -> uint8 image with 0 = ink, 255 = paper."""
    return np.where(ink, 0, 255).astype(np.uint8)


def otsu_ink(gray: np.ndarray) -> np.ndarray:
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray <= t


def sauvola_ink(gray: np.ndarray, window: int, k: float, r: float) -> np.ndarray:
    return gray <= threshold_sauvola(gray, window_size=_odd(window), k=float(k), r=float(r))


def niblack_ink(gray: np.ndarray, window: int, k: float) -> np.ndarray:
    # skimage convention: T = mean - k * std, so a positive k puts T below the local mean
    return gray <= threshold_niblack(gray, window_size=_odd(window), k=float(k))


def wolf_ink(gray: np.ndarray, window: int, k: float) -> np.ndarray:
    """Wolf & Jolion (2004): T = (1 - k) m + k M + k (s / R) (m - M), with m, s the local mean and
    std, M the darkest grey of the page (0.5th percentile, robust to a few dead pixels) and R the
    largest local std. Unlike Sauvola's fixed R = 128, R follows the page's own contrast, so faint
    print on a low-contrast page (a faded receipt) is still separated from the paper."""
    g = gray.astype(np.float32)
    kk = (_odd(window), _odd(window))
    m = cv2.boxFilter(g, -1, kk, borderType=cv2.BORDER_REFLECT)
    s = np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, kk, borderType=cv2.BORDER_REFLECT) - m * m, 0))
    M = float(np.percentile(g, 0.5))
    R = max(float(s.max()), 1e-6)
    k = float(k)
    return g <= (1 - k) * m + k * M + k * (s / R) * (m - M)


def _local_std(gray: np.ndarray, window: int) -> np.ndarray:
    g = gray.astype(np.float32)
    k = (_odd(window), _odd(window))
    m = cv2.boxFilter(g, -1, k, borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(g * g, -1, k, borderType=cv2.BORDER_REFLECT)
    return np.sqrt(np.maximum(m2 - m * m, 0))


def remove_small_components(ink: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1 or not ink.any():
        return ink
    _, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False  # label 0 is the background
    return keep[lab]


def remove_border_lines(ink: np.ndarray, max_thick_frac: float, min_len_frac: float) -> np.ndarray:
    """Drop the thin lines a rectified crop keeps along its edge (1-2 px of desk or shadow,
    often a full frame). Only a thin band along the border is examined: ink connected inside
    that band and running along a good part of a side is removed. Nothing outside the band is
    touched, so a letter that touches the frame loses at most its outermost pixels."""
    if not ink.any():
        return ink
    h, w = ink.shape
    band = np.zeros_like(ink)
    by, bx = max(2, int(round(max_thick_frac * h))), max(2, int(round(max_thick_frac * w)))
    band[:by, :] = band[-by:, :] = True
    band[:, :bx] = band[:, -bx:] = True
    edge_ink = ink & band
    if not edge_ink.any():
        return ink
    _, lab, stats, _ = cv2.connectedComponentsWithStats(edge_ink.astype(np.uint8), connectivity=8)
    drop = (stats[:, cv2.CC_STAT_WIDTH] >= min_len_frac * w) | (stats[:, cv2.CC_STAT_HEIGHT] >= min_len_frac * h)
    drop[0] = False
    return ink & ~drop[lab]


def estimate_text_height(gray: np.ndarray) -> Optional[float]:
    """Typical character height in px: area-weighted median height of the ink blobs Otsu finds,
    ignoring huge blobs. None when there aren't enough letter-like blobs to tell."""
    ink = otsu_ink(gray)
    if not ink.any():
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    h_img, w_img = gray.shape
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    ok = ((stats[1:, cv2.CC_STAT_AREA] >= 4) & (hs >= 3) & (hs <= h_img / 4)
          & (stats[1:, cv2.CC_STAT_WIDTH] <= w_img / 2))
    if ok.sum() < 10:
        return None
    # area-weighted median: on stained pages the many tiny specks would otherwise outvote the letters
    h, a = hs[ok].astype(np.float64), stats[1:, cv2.CC_STAT_AREA][ok].astype(np.float64)
    order = np.argsort(h)
    cum = np.cumsum(a[order])
    return float(np.clip(h[order][np.searchsorted(cum, cum[-1] / 2)], 4, 200))


def tuned_scales(gray: np.ndarray, t, cache: dict):
    """(windows, min_component_px) for this image. In scale_mode "text" both follow the text
    height, so one parameter set works on a 3000 px DIBCO scan and a 400 px phone crop alike."""
    if str(t.get("scale_mode", "fixed")) == "text":
        if "text_h" not in cache:
            cache["text_h"] = estimate_text_height(gray)
        h = cache["text_h"]
        if h is not None:
            return [_odd(round(m * h)) for m in t.window_mults], float(t.min_component_frac) * h * h
    return [int(w) for w in t.windows], float(t.min_component_px)  # fixed, or text height unknown


def tuned_ink(gray: np.ndarray, t, cache: Optional[dict] = None) -> np.ndarray:
    """Multi-scale Sauvola + majority vote + cleanup (parameters in cfg.binarize.tuned).
    `cache` (a dict kept by the caller for ONE image) lets a parameter search reuse the
    Sauvola masks and local-std maps instead of recomputing them for every combination."""
    cache = {} if cache is None else cache

    def sauvola(w):
        key = ("sauvola", int(w), float(t.k), float(t.get("r", 128)))
        if key not in cache:
            cache[key] = sauvola_ink(gray, w, t.k, t.get("r", 128))
        return cache[key]

    windows, min_px = tuned_scales(gray, t, cache)
    fw = t.get("faint_wolf")
    if fw is not None and float(t.get("faint_max_contrast", 0)) > 0:
        # P6: a faint page (faded thermal receipt): Sauvola's fixed R = 128 puts the threshold far below
        # weak ink, so almost nothing is found. The page's strongest local contrast tells: below
        # faint_max_contrast use Wolf-Jolion, whose R follows the page. Chosen on the DIBCO tuning years:
        # faded F 63.0 -> 84.0, clean / uneven unchanged (their contrast never falls that low).
        R = float(np.percentile(_local_std(gray, windows[len(windows) // 2]), 99.5))
        if R < float(t.faint_max_contrast):
            ink = wolf_ink(gray, int(fw.window), float(fw.k))
            # a BLANK page is low-contrast too: there Wolf scales its threshold to the paper noise and
            # marks a large share of it as ink; faint text covers far less of a page
            if ink.mean() <= float(t.get("faint_max_ink", 0.25)):
                return ink
    votes = sum(sauvola(w).astype(np.uint8) for w in windows)
    ink = votes * 2 > len(windows)  # strict majority
    min_std = float(t.get("min_local_std", 0))
    if min_std > 0:
        # nothing that varies this little is writing: stops Sauvola inventing specks on blank paper
        w_mid = windows[len(windows) // 2]
        if ("std", w_mid) not in cache:
            cache[("std", w_mid)] = _local_std(gray, w_mid)
        ink &= cache[("std", w_mid)] >= min_std
    ink = remove_small_components(ink, int(round(min_px)))
    c = int(t.close_ksize)
    if c >= 2:
        ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((c, c), np.uint8)).astype(bool)
    if t.get("remove_border_lines", True):
        ink = remove_border_lines(ink, float(t.get("border_line_max_thick_frac", 0.01)),
                                  float(t.get("border_line_min_len_frac", 0.3)))
    return ink


def binarize_gray(gray: np.ndarray, method: str, cfg) -> np.ndarray:
    """The binarization itself, on a plain gray array (the DIBCO experiments call this)."""
    b = cfg.binarize
    if method == "otsu":
        ink = otsu_ink(gray)
    elif method == "sauvola":
        ink = sauvola_ink(gray, b.sauvola.window, b.sauvola.k, b.sauvola.r)
    elif method == "niblack":
        ink = niblack_ink(gray, b.niblack.window, b.niblack.k)
    elif method == "tuned":
        ink = tuned_ink(gray, b.tuned)
    elif method == "wolf":
        w = b.get("wolf")
        ink = wolf_ink(gray, int(w.window) if w is not None else 41, float(w.k) if w is not None else 0.5)
    else:
        raise ValueError(f"binarize method must be one of {BINARIZE_METHODS}, got {method!r}")
    return _to_binary(ink)


def binarize(enh: EnhancedDoc, method: str, cfg) -> BinarizedDoc:
    out = BinarizedDoc(det_id=enh.det_id, binary=binarize_gray(enh.gray, method, cfg), method=method)
    if cfg.debug_validate:
        validate_binarized(out)
    return out


def binarize_all(enh: EnhancedDoc, cfg) -> Dict[str, BinarizedDoc]:
    return {m: binarize(enh, m, cfg) for m in cfg.binarize.methods}
