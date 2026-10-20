"""
Member B owns this file.  PUBLIC CONTRACT:

    correct_illumination(rect, cfg) -> EnhancedDoc

Converts the rectified colour crop to gray and removes uneven lighting / shadows.
Method chosen by cfg.illum.method in {"none","bgsub","homomorphic"}.

bgsub: estimate what the bare paper would look like (text removed, lighting kept) and divide
it out. homomorphic: lighting multiplies the image, so in log space it adds a smooth layer;
damp the low frequencies, boost the high ones. Neither ever changes the image size.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from ..types import ILLUM_METHODS, EnhancedDoc, RectifiedDoc
from ..validate import validate_enhanced

log = logging.getLogger("docscan.enhance.illumination")


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _odd(k: float, upper: int) -> int:
    """Nearest odd kernel size >= 3, capped at the largest odd number <= upper."""
    k = max(3, int(round(k)) | 1)
    cap = upper if upper % 2 else upper - 1
    return max(3, min(k, cap)) if cap >= 3 else 3


def _percentile_stretch(img: np.ndarray, lo_pct: float, hi_pct: float, min_range: float) -> np.ndarray:
    """Map the lo/hi percentiles to 0/255. Skipped when they are closer than min_range: that is
    a (nearly) blank page, where stretching would blow the paper noise up into speckle."""
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    if hi - lo < min_range:
        return img
    return (img - lo) * (255.0 / (hi - lo))


def estimate_background(gray: np.ndarray, cfg) -> np.ndarray:
    """The page as it would look without ink, float32, same size as `gray`. Worked out on a
    downscaled copy: the lighting is smooth, so nothing is lost and it's much faster."""
    b = cfg.illum.bgsub
    h, w = gray.shape
    s = min(1.0, float(b.work_side) / max(h, w))
    small = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    if b.dilate_first:
        # grey dilation = local max: thin dark strokes vanish, the paper around them stays
        k = _odd(b.dilate_ksize, min(small.shape))
        small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    k = _odd(float(b.kernel_frac) * min(small.shape), min(small.shape))
    if str(b.get("blur", "median")) == "median":
        # median ignores whatever text survived the dilation; the light Gaussian afterwards
        # removes its flat steps, which would otherwise show up as bands after the division
        bg = cv2.medianBlur(small, k)
        bg = cv2.GaussianBlur(bg, (0, 0), k / 6.0)
    else:
        bg = cv2.GaussianBlur(small, (k, k), 0)
    if bg.shape != gray.shape:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(bg.astype(np.float32), 1.0)


def bgsub(gray: np.ndarray, cfg) -> Tuple[np.ndarray, np.ndarray]:
    """Background division. Returns (corrected uint8, estimated background uint8)."""
    b = cfg.illum.bgsub
    bg = estimate_background(gray, cfg)
    out = gray.astype(np.float32) / bg * 255.0
    lo, hi = b.get("stretch_pct", [1, 99])
    out = _percentile_stretch(out, float(lo), float(hi), float(b.get("min_stretch_range", 40)))
    return np.clip(out, 0, 255).astype(np.uint8), np.clip(bg, 0, 255).astype(np.uint8)


def homomorphic(gray: np.ndarray, cfg) -> Tuple[np.ndarray, None]:
    """Gaussian high-frequency-emphasis filter in the log domain. Returns (corrected, None)."""
    p = cfg.illum.homomorphic
    h, w = gray.shape
    H_, W_ = cv2.getOptimalDFTSize(h), cv2.getOptimalDFTSize(w)
    # reflect-pad up to a fast FFT size; reflection avoids a hard edge that would ring
    f = np.log1p(cv2.copyMakeBorder(gray, 0, H_ - h, 0, W_ - w, cv2.BORDER_REFLECT).astype(np.float64))
    F = np.fft.rfft2(f)
    u = np.fft.fftfreq(H_) * H_                      # frequency index, cycles per padded image
    v = np.fft.rfftfreq(W_) * W_
    d2 = u[:, None] ** 2 + v[None, :] ** 2
    d0 = max(float(p.d0_frac) * min(h, w), 1e-6)
    gl, gh = float(p.gamma_l), float(p.gamma_h)
    filt = (gh - gl) * (1.0 - np.exp(-float(p.c) * d2 / d0 ** 2)) + gl
    g = np.fft.irfft2(F * filt, s=(H_, W_))[:h, :w]
    # the filter scales the mean log brightness by gamma_l too; put it back so the result stays
    # on the input's grey scale (otherwise the final stretch would turn a blank page into noise)
    g += f[:h, :w].mean() - g.mean()
    g = np.expm1(g)
    if p.get("stretch", False):
        # off by default: the filter only halves the lighting, and stretching the leftover
        # shading back to 0..255 undoes that (measured: a blank shaded page got 67% worse)
        lo, hi = p.get("stretch_pct", [1, 99])
        g = _percentile_stretch(g, float(lo), float(hi), float(p.get("min_stretch_range", 40)))
    return np.clip(g, 0, 255).astype(np.uint8), None


def correct_illumination(rect: RectifiedDoc, cfg) -> EnhancedDoc:
    """Gray + lighting correction of one rectified document (same size in, same size out)."""
    method = str(cfg.illum.method)
    if method not in ILLUM_METHODS:
        raise ValueError(f"illum.method must be one of {ILLUM_METHODS}, got {method!r}")
    gray = to_gray(rect.image)
    shadow: Optional[np.ndarray] = None
    if method == "bgsub":
        gray, shadow = bgsub(gray, cfg)
    elif method == "homomorphic":
        gray, _ = homomorphic(gray, cfg)
    out = EnhancedDoc(det_id=rect.det_id, gray=gray, illum_method=method, shadow_map=shadow)
    if cfg.debug_validate:
        validate_enhanced(out)
    return out
