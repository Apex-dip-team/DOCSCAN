"""
Member B owns this file. Quality metrics for rectified / enhanced / binarized documents.

PUBLIC CONTRACT (B-internal, listed so A knows they exist):
    fmeasure(pred_bin, gt_bin) -> float          # ink (0) is the positive class
    psnr(pred_bin, gt_bin)     -> float
    upright_rotation_k(rect_quad, gt_quad) -> int          # v1.1: np.rot90(img, k) makes the crop upright
    rectification_ssim(rect_bgr, template_bgr, k=None) -> float  # k given: that rotation only; else best of 4
    aspect_ratio_err(rect_wh, template_wh, k) -> float     # v1.1: |log(aspect_out / aspect_tpl)| after rotation
    residual_skew_from_gt(H, gt_quad) -> float             # v1.1: exact, degrees, uses the GT quad
    residual_skew_deg(gray)    -> float          # GT-free projection-profile estimate, in [-10, 10]
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from ..geometry import best_cyclic_alignment

SSIM_MAX_SIDE = 512  # compare at this template size: we want alignment, not sensor noise


def _check_pair(pred_bin: np.ndarray, gt_bin: np.ndarray) -> None:
    if pred_bin.shape != gt_bin.shape:
        raise ValueError(f"shape mismatch: prediction {pred_bin.shape} vs ground truth {gt_bin.shape}")


def fmeasure(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """DIBCO F-measure in [0, 1]. Ink (value 0) is the positive class; 0 if there is nothing
    to measure (no predicted or no true ink)."""
    _check_pair(pred_bin, gt_bin)
    p, g = pred_bin == 0, gt_bin == 0
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    if tp == 0:
        return 0.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec))


def psnr(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """DIBCO PSNR in dB with both images treated as {0, 1}; capped at 100 for a perfect match."""
    _check_pair(pred_bin, gt_bin)
    mse = float(np.mean((pred_bin == 0) != (gt_bin == 0)))
    return 100.0 if mse == 0 else float(min(100.0, 10 * np.log10(1.0 / mse)))


def upright_rotation_k(rect_quad: np.ndarray, gt_quad: np.ndarray) -> int:
    """How many times np.rot90 must turn the rectified crop to make the page upright.

    rect_quad[i] is warped to output corner i (TL, TR, BR, BL); gt_quad is in the page's own
    order. If np.roll(rect_quad, s) lines up with gt_quad, the page's top-left sits at output
    corner (4 - s) % 4, and that many counter-clockwise quarter turns bring it back.
    """
    rect_quad = np.asarray(rect_quad, np.float32).reshape(4, 2)
    aligned, _ = best_cyclic_alignment(rect_quad, gt_quad)
    s = next(i for i in range(4) if np.array_equal(np.roll(rect_quad, i, axis=0), aligned))
    return (4 - s) % 4


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def rectification_ssim(rect_bgr: np.ndarray, template_bgr: np.ndarray, k: Optional[int] = None) -> float:
    """SSIM between the rectified crop and the clean template, at template size (long side at
    most SSIM_MAX_SIDE). With k (known from GT) only that rotation is scored; without it the
    best of the 4 rotations is returned, which is a little optimistic."""
    tpl = _gray(template_bgr)
    s = min(1.0, SSIM_MAX_SIDE / max(tpl.shape))
    tw, th = max(1, round(tpl.shape[1] * s)), max(1, round(tpl.shape[0] * s))
    tpl = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
    win = min(7, min(th, tw) - (1 - min(th, tw) % 2))  # odd, and no bigger than the image
    if win < 3:
        return 0.0
    rect = _gray(rect_bgr)

    def score(kk: int) -> float:
        # rot90 returns a view with negative strides, which OpenCV may refuse
        r = cv2.resize(np.ascontiguousarray(np.rot90(rect, kk)), (tw, th), interpolation=cv2.INTER_AREA)
        return float(structural_similarity(r, tpl, win_size=win, data_range=255))

    return score(int(k) % 4) if k is not None else max(score(kk) for kk in range(4))


def aspect_ratio_err(rect_wh: Sequence[float], template_wh: Sequence[float], k: int) -> float:
    """|log(output aspect / template aspect)| after turning the output by k quarter turns.
    0 is perfect; 0.05 is about a 5% stretch."""
    w, h = float(rect_wh[0]), float(rect_wh[1])
    if int(k) % 2:
        w, h = h, w
    return float(abs(np.log((w / h) / (float(template_wh[0]) / float(template_wh[1])))))


def residual_skew_from_gt(H: np.ndarray, gt_quad: np.ndarray) -> float:
    """Exact leftover skew in degrees: push the GT corners through H and measure how far each
    edge of the result is from horizontal / vertical. Works for any document (it never looks
    at the content) and is 0 for a perfect quad."""
    p = cv2.perspectiveTransform(np.asarray(gt_quad, np.float64).reshape(-1, 1, 2), np.asarray(H, np.float64))
    p = p.reshape(4, 2)
    d = np.roll(p, -1, axis=0) - p
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.mean(np.abs((ang + 45.0) % 90.0 - 45.0)))


def _profile_score(ink: np.ndarray, angle: float) -> float:
    """How sharp the row profile is after turning the ink by -angle: text lines that are
    exactly horizontal give tall peaks and empty gaps, i.e. a high normalised variance."""
    h, w = ink.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -angle, 1.0)
    rows = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0).sum(axis=1)
    return float(rows.var() / (rows.mean() ** 2 + 1e-9))


def residual_skew_deg(gray: np.ndarray, max_angle: float = 10.0, step: float = 0.25,
                      max_side: int = 600) -> float:
    """GT-free skew estimate (degrees, in [-max_angle, max_angle]) by the projection-profile
    method. Also tries the page turned by 90 degrees, since a rectified crop may be sideways.
    Used on real photos, where there is no GT for residual_skew_from_gt. 0.0 if there's no ink."""
    g = _gray(gray)
    s = min(1.0, max_side / max(g.shape))
    if s < 1:
        g = cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = ink.astype(np.float32)
    if ink.sum() == 0 or ink.mean() > 0.5:   # blank, or not a dark-on-light page
        return 0.0
    angles = np.arange(-max_angle, max_angle + 1e-9, step)
    best_score, best_angle = -1.0, 0.0
    for img in (ink, np.ascontiguousarray(np.rot90(ink))):
        scores = [_profile_score(img, a) for a in angles]
        i = int(np.argmax(scores))
        if scores[i] > best_score:
            best_score, best_angle = scores[i], float(angles[i])
    return best_angle
