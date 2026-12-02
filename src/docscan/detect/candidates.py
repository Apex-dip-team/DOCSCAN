"""
docscan.detect.candidates -- Member A. Candidate quadrilaterals (PLAN A2).

    preprocess(scene, max_side)         -> (small_gray, scale)     scale = small / full
    edge_maps(small_gray, cfg)          -> [binary uint8 maps]     Canny, morph gradient, text-free, paper
    contour_candidates(edge_map, cfg)   -> [Candidate]             (downscaled coordinates)
    hough_candidates(edge_map, cfg)     -> [Candidate]             (downscaled coordinates)
    nms_candidates(cands, iou_thresh)   -> [Candidate]
    find_candidates(scene, cfg)         -> [Candidate]             PUBLIC, full-res, ordered, ids 0..n-1

The learned map is also read as page regions, one quad per page (source "map", map_quads.py, P8);
classical outlines that contradict a page the map is sure of are dropped there.

Recall matters more than precision here: the rejection cascade (A4) removes distractors and
duplicates, but a document missed at this stage is lost for good.
"""
from __future__ import annotations

import itertools
import logging
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..geometry import is_convex_quad, order_quad, quad_area, quad_iou
from ..types import Candidate

log = logging.getLogger("docscan.detect.candidates")

_SOURCE_RANK = {"contour": 0, "hough": 1, "overlap_resolved": 2}


# ----------------------------------------------------------------------------
# preprocessing and edge maps
# ----------------------------------------------------------------------------
def _downscale(scene: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    h, w = scene.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1.0:
        scene = cv2.resize(scene, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    return scene, scale


def preprocess(scene: np.ndarray, max_side: int, blur_ksize: int = 5) -> Tuple[np.ndarray, float]:
    """Downscale to `max_side` (never upscale), convert to gray, Gaussian blur."""
    small, scale = _downscale(scene, max_side)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    k = int(blur_ksize) | 1
    return (cv2.GaussianBlur(gray, (k, k), 0) if k > 1 else gray), scale


def _close(m: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return m
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))


def edge_maps(small_gray: np.ndarray, cfg, small_bgr: Optional[np.ndarray] = None) -> List[np.ndarray]:
    """Complementary binary maps (uint8 0/255), so no single lighting failure loses a page:
    (a) auto-Canny (capped thresholds) + closing, (a') strong-edge Canny + closing,
    (b) morphological gradient + adaptive threshold, (c) "bright paper" regions (low saturation,
    high value; only when `small_bgr` is given, always LAST)."""
    d = cfg.detect
    k = int(d.morph_close_ksize)
    med = float(np.median(small_gray))
    lo = min(max(0.0, (1 - d.canny_sigma) * med), float(d.canny_lo_max))
    hi = min((1 + d.canny_sigma) * med, float(d.canny_hi_max))
    maps = [_close(cv2.Canny(small_gray, lo, max(hi, lo + 1)), k)]
    # (a') strong edges only: page-vs-desk borders survive, most desk texture does not
    maps.append(_close(cv2.Canny(small_gray, float(d.canny_strong[0]), float(d.canny_strong[1])), k))

    grad = cv2.morphologyEx(small_gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    block = max(3, int(d.grad_block) | 1)
    maps.append(_close(cv2.adaptiveThreshold(grad, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
                                             block, float(d.grad_c)), k))
    if d.text_free.enabled:
        maps.append(text_free_edges(small_gray, cfg))

    if small_bgr is not None and small_bgr.ndim == 3:
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        v = hsv[..., 2]
        otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        paper = ((hsv[..., 1] <= d.paper_s_max) & (v >= max(float(d.paper_v_min), otsu))).astype(np.uint8) * 255
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        maps.append(_close(paper, 2 * k + 1))  # wider closing fills text holes in the page
    return maps


def text_free_edges(small_gray: np.ndarray, cfg) -> np.ndarray:
    """Page borders without the text. Where text runs up to a page's border (or under the page
    lying on top of it), the other maps fuse text and border into one network and no page is a
    closed outline. A grey closing wider than a stroke paints the text over with paper, so faint
    page-on-page borders survive; edge pieces too short to be a page side (leftover glyphs,
    specks) are dropped."""
    t = cfg.detect.text_free
    side = max(small_gray.shape[:2])
    k = max(3, int(round(float(t.close_frac) * side)) | 1)
    clean = cv2.morphologyEx(small_gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    e = cv2.Canny(clean, float(t.canny[0]), float(t.canny[1]))
    n, lab, st, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= float(t.min_len_frac) * side
    return _close(keep[lab].astype(np.uint8) * 255, 3)


def paper_faces(paper: np.ndarray, borders: np.ndarray, cfg) -> np.ndarray:
    """The paper map cut into one region per page. Pages lying on each other form one bright
    region; the text-free borders split it, but a faint border usually has gaps, through which
    the pages would stay joined. Watershed on the distance to the nearest border or background
    puts the missing piece of border at the narrowest place between two page interiors (one
    marker per interior: distance peaks that stand out by h_frac of the highest one)."""
    from scipy import ndimage as ndi
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    region = ndi.binary_fill_holes(paper > 0)
    free = region & (cv2.dilate(borders, np.ones((3, 3), np.uint8)) == 0)
    if free.all():  # blank / overexposed frame: no border or background pixel to measure from, so the
        return np.zeros_like(paper)  # distance would be FLT_MAX everywhere and h_maxima below never ends
    dist = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return np.zeros_like(paper)
    # markers on a 4x smaller copy (h_maxima is the slow step; one blob per interior is all we need)
    small = cv2.resize(dist, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    peaks = h_maxima(small, float(cfg.detect.text_free.face_h_frac) * float(small.max()))
    markers, _ = ndi.label(peaks)
    markers = cv2.resize(markers.astype(np.int32), dist.shape[::-1], interpolation=cv2.INTER_NEAREST)
    markers[~free] = 0
    lab = watershed(-dist, markers, mask=region)
    # 1-px gaps between neighbouring regions, so each traces as its own outline
    edge = cv2.morphologyEx(lab.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return ((lab > 0) & ~edge).astype(np.uint8) * 255


def learned_probs(small_bgr: np.ndarray, cfg) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(interior, border) probabilities of the learned document map at the size of `small_bgr`;
    None when disabled or no model is available."""
    lc = getattr(cfg.detect, "learned", None)
    if lc is None or not bool(lc.enabled):
        return None
    from .docseg import predict_maps
    return predict_maps(small_bgr, cfg)


def learned_maps(small_bgr: np.ndarray, cfg, probs: Optional[Tuple[np.ndarray, np.ndarray]] = None
                 ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(border edge map, page faces) from the learned document maps (detect/docseg.py), as uint8
    0/255 maps at the size of `small_bgr`; None when disabled or no model is available.
    Faces = interior minus border: pages lying on each other come apart along the predicted border.
    `probs`: learned_probs already computed for this image."""
    pm = probs if probs is not None else learned_probs(small_bgr, cfg)
    if pm is None:
        return None
    lc = cfg.detect.learned
    interior, border = pm
    b = (border >= float(lc.border_thresh)).astype(np.uint8) * 255
    faces = ((interior >= float(lc.interior_thresh)) & (b == 0)).astype(np.uint8) * 255
    faces = cv2.morphologyEx(faces, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return b, faces


def _skeleton(m: np.ndarray) -> np.ndarray:
    """1-px centre lines of a thick binary map (Hough on a thick band gives many parallel lines)."""
    from skimage.morphology import skeletonize
    return skeletonize(m > 0).astype(np.uint8) * 255


# ----------------------------------------------------------------------------
# contour candidates
# ----------------------------------------------------------------------------
def _quad_ok(q: np.ndarray, img_area: float, cfg) -> bool:
    d = cfg.detect
    a = quad_area(q)
    if not (d.min_area_frac * img_area <= a <= d.max_area_frac * img_area):
        return False
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    return bool(sides.min() >= d.min_side_px)


def _line_intersection(p1, p2, p3, p4) -> Optional[np.ndarray]:
    """Intersection of the infinite lines p1-p2 and p3-p4 (None if near parallel)."""
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9 * max(1.0, float(np.dot(d1, d1) * np.dot(d2, d2)) ** 0.5):
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def _reduce_to_quad(poly: np.ndarray, max_growth: float = 1.25) -> Optional[np.ndarray]:
    """Collapse a convex 5-6-gon to a 4-gon by repeatedly removing its shortest side and
    extending the two neighbouring sides until they meet. Recovers a corner clipped by the
    image border, an occluding object or a rounded card corner. None if the result is not a
    convex quad or grows the area by more than `max_growth` (wild extrapolation)."""
    p = poly.reshape(-1, 2).astype(np.float64)
    a0 = float(cv2.contourArea(p.astype(np.float32)))
    while len(p) > 4:
        n = len(p)
        lens = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        i = int(np.argmin(lens))  # side p[i] -> p[i+1]
        x = _line_intersection(p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n])
        if x is None:
            return None
        p[i] = x
        p = np.delete(p, (i + 1) % n, axis=0)
    q = p.astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)) or quad_area(q) > max_growth * max(a0, 1e-6):
        return None
    return q


def _clipped_area(poly: np.ndarray, quad: np.ndarray) -> float:
    """Area of the (possibly non-convex) polygon `poly` inside the convex `quad`
    (Sutherland-Hodgman: clip by each side of the quad in turn)."""
    q = quad.astype(np.float64)
    if cv2.contourArea(q.astype(np.float32), oriented=True) < 0:
        q = q[::-1]
    def inside(p, a, b) -> bool:  # p on the inner (left) side of the directed edge a -> b
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    out = [np.asarray(v, np.float64) for v in poly]
    for i in range(4):
        a, b = q[i - 1], q[i]
        src, out = out, []
        for j, cur in enumerate(src):
            prev = src[j - 1]
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    out.append(_line_intersection(prev, cur, a, b))
                out.append(cur)
            elif inside(prev, a, b):
                out.append(_line_intersection(prev, cur, a, b))
        out = [v for v in out if v is not None]
        if len(out) < 3:
            return 0.0
    return float(cv2.contourArea(np.asarray(out, np.float32)))


def _enclosing_quads(contour: np.ndarray, max_growth: float, keep: int = 3,
                     min_side_frac: float = 0.06) -> List[np.ndarray]:
    """The smallest convex quads whose four sides lie along sides of the outline and that
    contain (nearly) all of it. For the visible part of a partly covered page this keeps the
    page's own sides and drops the border of the page on top: that border cuts the paper at a
    slant, so a quad built on it leaves the corner of paper beyond it outside, while extending
    the page's own sides restores the hidden corner. (_reduce_to_quad, shortest side first, gets
    this wrong when the covering border is long.) Up to `keep` distinct quads, smallest first:
    the classifier picks among them."""
    peri = cv2.arcLength(contour, True)
    p = cv2.approxPolyDP(contour, 0.01 * peri, True).reshape(-1, 2).astype(np.float64)
    n = len(p)
    if n < 5 or n > 14:
        return []
    sides = [i for i in range(n) if np.linalg.norm(p[(i + 1) % n] - p[i]) >= min_side_frac * peri]
    a0 = float(cv2.contourArea(p.astype(np.float32)))
    found = []
    for combo in itertools.combinations(sides, 4):
        corners = []
        for a, b in zip(combo, combo[1:] + combo[:1]):
            x = _line_intersection(p[a], p[(a + 1) % n], p[b], p[(b + 1) % n])
            if x is None:
                break
            corners.append(x)
        if len(corners) < 4:
            continue
        q = np.asarray(corners, np.float32)
        qa = quad_area(q)
        if qa > max_growth * a0 or not is_convex_quad(q):
            continue
        if _clipped_area(p, q) >= 0.97 * a0:
            found.append((qa, q))
    out: List[np.ndarray] = []
    for _, q in sorted(found, key=lambda t: t[0]):
        if all(quad_iou(q, k) < 0.85 for k in out):
            out.append(q)
            if len(out) == keep:
                break
    return out


def frame_completion(hull: np.ndarray, shape: Tuple[int, int], tol: float = 3.0) -> Optional[np.ndarray]:
    """P5: quad of a page that runs out of the photo. The outline of such a page includes a stretch
    of the image border, which is not a page side; the usual reductions use it as one and the
    page comes out cut or tilted. Here every polygon edge lying on the frame is dropped and the
    neighbouring page sides are extended until they meet, outside the image if need be. None if
    the outline does not touch the frame or the rest is not a quadrilateral."""
    h, w = shape
    peri = cv2.arcLength(hull, True)
    # a small absolute tolerance: the visible stub of a side next to a cut corner can be short, and a
    # perimeter-relative epsilon merges it into the frame edge (nearly collinear pieces merge below)
    p = cv2.approxPolyDP(hull, max(2.0, 0.004 * peri), True).reshape(-1, 2).astype(np.float64)
    n = len(p)
    if n < 4:
        return None

    def on_frame(a, b):
        return any((abs(a[k] - v) <= tol and abs(b[k] - v) <= tol) for k, v in ((0, 0), (0, w - 1), (1, 0), (1, h - 1)))

    frame = [on_frame(p[i], p[(i + 1) % n]) for i in range(n)]
    if not any(frame) or all(frame):
        return None
    sides = [(p[i], p[(i + 1) % n]) for i in range(n) if not frame[i]]
    # keep the page sides in order; merge consecutive nearly collinear ones
    lines: List[Tuple[np.ndarray, np.ndarray]] = []
    for a, b in sides:
        if lines:
            pa, pb = lines[-1]
            d1, d2 = pb - pa, b - a
            cosang = abs(float(np.dot(d1, d2))) / max(float(np.linalg.norm(d1) * np.linalg.norm(d2)), 1e-9)
            if cosang > 0.995 and np.linalg.norm(a - pb) < 0.05 * peri:
                lines[-1] = (pa, b)
                continue
        lines.append((a, b))
    if len(lines) > 4:  # drop the shortest sides (clipped corners) until four remain
        while len(lines) > 4:
            k = int(np.argmin([np.linalg.norm(b - a) for a, b in lines]))
            del lines[k]
    if len(lines) != 4:
        return None
    corners = []
    for i in range(4):
        x = _line_intersection(lines[i - 1][0], lines[i - 1][1], lines[i][0], lines[i][1])
        if x is None:
            return None
        corners.append(x)
    q = np.asarray(corners, np.float32)
    return q if is_convex_quad(q) else None


def contour_candidates(edge_map: np.ndarray, cfg, retrieval: int = cv2.RETR_LIST,
                       frame_out: Optional[List[Candidate]] = None) -> List[Candidate]:
    """Convex 4-gons from approxPolyDP (several epsilons; on the contour, then on its hull),
    plus a minAreaRect quad for large, mostly convex non-4-gons (merged / occluded pages)."""
    d = cfg.detect
    h, w = edge_map.shape[:2]
    img_area = float(h * w)
    contours, _ = cv2.findContours(edge_map, retrieval, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Candidate] = []
    min_area, max_area = d.min_area_frac * img_area, d.max_area_frac * img_area
    fc = getattr(d, "frame_completion", None)
    frame_on = fc is not None and bool(fc.enabled) and frame_out is not None
    max_growth = float(fc.max_growth) if frame_on else 0.0
    frame_box = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    for c in contours:
        if len(c) < 4:
            continue
        # filter on the HULL area: an outline with a gap (or fused with the page's text) is traced
        # as a thin open chain whose own area is tiny, but its hull is still the page
        _, _, bw, bh = cv2.boundingRect(c)
        if bw * bh < min_area:
            continue
        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull))
        if not (min_area <= hull_area <= max_area):
            continue
        area = float(cv2.contourArea(c))
        if frame_on:
            fq = frame_completion(hull, (h, w))
            if fq is not None and quad_area(fq) <= max_growth * hull_area and _quad_ok(fq, img_area, cfg):
                # quad_fit counts only the part of the quad inside the photo
                inside = float(cv2.intersectConvexConvex(fq, frame_box)[0])
                # kept apart (frame_out): a completed quad fits its visible part almost perfectly, so in
                # the NMS it would REPLACE the plain quad of the same page (measured: close-up recall
                # 0.958 -> 0.920); it is added after the NMS and the cap, as an extra proposal
                frame_out.append(Candidate(cand_id=-1, quad=fq, contour=c.astype(np.int32), source="contour",
                                           area=quad_area(fq), quad_fit=float(np.clip(hull_area / max(inside, 1e-6), 0.0, 1.0))))
        quad = None
        for poly in (c, hull):
            peri = cv2.arcLength(poly, True)
            for eps in d.approx_eps_fracs:
                ap = cv2.approxPolyDP(poly, eps * peri, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    q = ap.reshape(4, 2).astype(np.float32)
                    if _quad_ok(q, img_area, cfg):
                        quad = q
                        break
            if quad is not None:
                break
        if quad is None:
            # 5-6 sided hull: a page with one or two clipped corners
            peri = cv2.arcLength(hull, True)
            for eps in d.approx_eps_fracs:
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if 5 <= len(ap) <= 6:
                    q = _reduce_to_quad(ap)
                    if q is not None and _quad_ok(q, img_area, cfg):
                        quad = q
                        break
        if quad is None:
            # last resort: minAreaRect, only when the hull really is rectangle-like (an edge
            # contour's own area is meaningless, so compare the HULL with its bounding rectangle)
            rect = cv2.minAreaRect(hull)
            q = cv2.boxPoints(rect).astype(np.float32)
            if hull_area / max(quad_area(q), 1e-6) < d.min_fallback_solidity or not _quad_ok(q, img_area, cfg):
                continue
            quad = q
        qa = quad_area(quad)
        out.append(Candidate(cand_id=-1, quad=quad, contour=c.astype(np.int32), source="contour",
                             area=qa, quad_fit=float(np.clip(area / max(qa, 1e-6), 0.0, 1.0))))
    return out


def hidden_corner_candidates(region_map: np.ndarray, cfg) -> List[Candidate]:
    """Quads of partly covered pages from their visible regions (paper_faces): the region's
    outline includes the border of the page on top, so its own quad is the visible part only;
    _enclosing_quads rebuilds the covered corners. Kept apart from the other candidates by
    find_candidates: a completed page overlaps its visible part by more than the NMS threshold,
    and both must reach the classifier."""
    d = cfg.detect
    img_area = float(region_map.shape[0] * region_map.shape[1])
    contours, _ = cv2.findContours(region_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Candidate] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < d.min_area_frac * img_area:
            continue
        for q in _enclosing_quads(c, float(d.text_free.face_max_growth)):
            if _quad_ok(q, img_area, cfg):
                qa = quad_area(q)
                out.append(Candidate(cand_id=-1, quad=q, contour=c.astype(np.int32), source="contour",
                                     area=qa, quad_fit=float(np.clip(area / max(qa, 1e-6), 0.0, 1.0))))
    return out


# ----------------------------------------------------------------------------
# Hough fallback
# ----------------------------------------------------------------------------
def _angle_dist(a: np.ndarray, b: float, period: float) -> np.ndarray:
    d = np.abs((a - b) % period)
    return np.minimum(d, period - d)


def cluster_lines(lines: np.ndarray, tol_deg: float = 15.0,
                  max_families: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Group segments (N,4) into pairs of near-perpendicular families.

    A rectangle puts BOTH of its side directions on the same value of (angle mod 90), so peaks
    of a length-weighted histogram of angle mod 90 give the dominant rectangle orientations
    (several documents may be rotated differently). Returns [(family_a, family_b), ...] as
    index arrays into `lines`, strongest orientation first."""
    if len(lines) == 0:
        return []
    dx, dy = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    length = np.hypot(dx, dy)
    hist = np.bincount(np.floor(ang % 90).astype(int) % 90, weights=length, minlength=90)
    win = max(1, int(tol_deg / 3))
    smooth = sum(np.roll(hist, s) for s in range(-win, win + 1))  # circular smoothing
    out = []
    used = np.zeros(len(lines), bool)
    for _ in range(max_families):
        if smooth.max() <= 0:
            break
        theta = float(np.argmax(smooth)) + 0.5
        fa = np.where((_angle_dist(ang, theta, 180.0) <= tol_deg) & ~used)[0]
        fb = np.where((_angle_dist(ang, theta + 90.0, 180.0) <= tol_deg) & ~used)[0]
        if len(fa) >= 2 and len(fb) >= 2:
            out.append((fa, fb))
        used[fa] = used[fb] = True
        smooth[_angle_dist(np.arange(90) + 0.5, theta, 90.0) <= tol_deg] = 0.0
    return out


def _homog(lines: np.ndarray) -> np.ndarray:
    p1 = np.c_[lines[:, 0:2], np.ones(len(lines))]
    p2 = np.c_[lines[:, 2:4], np.ones(len(lines))]
    return np.cross(p1, p2)


def quads_from_lines(a_lines: np.ndarray, b_lines: np.ndarray, shape: Tuple[int, int],
                     edge_map: Optional[np.ndarray] = None, n_samples: int = 16,
                     area_range: Tuple[float, float] = (0.0, np.inf), min_side: float = 0.0
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """All quads bounded by 2 lines of family A and 2 of family B (vectorised).
    Returns (quads (Q,4,2) float32 convex and inside the image, support (Q,) in [0,1] = fraction of
    points along the 4 sides that lie on `edge_map` (1.0 for all when no map is given))."""
    h, w = shape
    la, lb = _homog(a_lines.astype(np.float64)), _homog(b_lines.astype(np.float64))
    X = np.cross(la[:, None, :], lb[None, :, :])               # (nA, nB, 3) intersections
    with np.errstate(divide="ignore", invalid="ignore"):
        P = X[..., :2] / X[..., 2:3]
    ia, ja = np.triu_indices(len(la), 1)
    ib, jb = np.triu_indices(len(lb), 1)
    A1, A2 = np.repeat(ia, len(ib)), np.repeat(ja, len(ib))
    B1, B2 = np.tile(ib, len(ia)), np.tile(jb, len(ia))
    q = np.stack([P[A1, B1], P[A1, B2], P[A2, B2], P[A2, B1]], axis=1)  # cyclic corner order
    m = np.all(np.isfinite(q), axis=(1, 2))
    m &= np.all((q[..., 0] >= -0.02 * w) & (q[..., 0] <= 1.02 * w) &
                (q[..., 1] >= -0.02 * h) & (q[..., 1] <= 1.02 * h), axis=1)
    q = q[m]
    if len(q) == 0:
        return np.zeros((0, 4, 2), np.float32), np.zeros(0)
    e1, e2 = np.roll(q, -1, axis=1) - q, np.roll(q, -2, axis=1) - np.roll(q, -1, axis=1)
    cr = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
    q = q[np.all(cr > 0, axis=1) | np.all(cr < 0, axis=1)]
    # size filter BEFORE the (expensive) edge-support sampling
    x, y = q[..., 0], q[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))
    side = np.linalg.norm(q - np.roll(q, -1, axis=1), axis=2).min(axis=1)
    q = q[(area >= area_range[0]) & (area <= area_range[1]) & (side >= min_side)]
    if len(q) == 0 or edge_map is None:
        return q.astype(np.float32), np.ones(len(q))
    t = (np.arange(n_samples) + 0.5) / n_samples
    pts = q[:, :, None, :] + (np.roll(q, -1, axis=1) - q)[:, :, None, :] * t[None, None, :, None]
    xs = np.clip(np.round(pts[..., 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[..., 1]).astype(int), 0, h - 1)
    support = (edge_map[ys, xs] > 0).reshape(len(q), -1).mean(axis=1)
    return q.astype(np.float32), support


def hough_candidates(edge_map: np.ndarray, cfg) -> List[Candidate]:
    """Quads from Hough line segments: recovers pages whose outline is broken (occlusion,
    low contrast) so no closed contour exists. Marked source="hough", contour=None, and
    quad_fit = edge support of the quad's sides (there is no contour to compare with)."""
    d, hc = cfg.detect, cfg.detect.hough
    h, w = edge_map.shape[:2]
    lines = cv2.HoughLinesP(edge_map, hc.rho, np.deg2rad(hc.theta_deg), int(hc.threshold),
                            minLineLength=hc.min_line_len_frac * max(h, w), maxLineGap=hc.max_line_gap_px)
    if lines is None:
        return []
    lines = lines.reshape(-1, 4).astype(np.float64)  # (N,1,4) in OpenCV 4, (N,4) in OpenCV 5
    length = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    support_map = cv2.dilate(edge_map, np.ones((3, 3), np.uint8))  # tolerate 1 px misfit
    img_area = float(h * w)
    quads, scores = [], []
    for fa, fb in cluster_lines(lines, hc.family_tol_deg, hc.max_families):
        keep = int(hc.max_lines_per_family)
        fa = fa[np.argsort(-length[fa])[:keep]]
        fb = fb[np.argsort(-length[fb])[:keep]]
        q, s = quads_from_lines(lines[fa], lines[fb], (h, w), support_map,
                                area_range=(d.min_area_frac * img_area, d.max_area_frac * img_area),
                                min_side=float(d.min_side_px))
        ok = s >= hc.min_support
        quads.append(q[ok])
        scores.append(s[ok])
    if not quads:
        return []
    q, s = np.concatenate(quads), np.concatenate(scores)
    out: List[Candidate] = []
    # greedy NMS over the best-supported quads only (most of the rest are near-duplicates)
    for i in np.argsort(-s, kind="stable")[: 20 * int(hc.max_quads)]:
        qi = q[i]
        if any(quad_iou(qi, c.quad) > d.nms_iou for c in out):
            continue
        out.append(Candidate(cand_id=-1, quad=qi, contour=None, source="hough",
                             area=quad_area(qi), quad_fit=float(np.clip(s[i], 0.0, 1.0))))
        if len(out) >= int(hc.max_quads):
            break
    return out


# ----------------------------------------------------------------------------
# sub-pixel corner refinement (full resolution)
# ----------------------------------------------------------------------------
def _fit_line(pts: np.ndarray):
    """Total-least-squares line through points: (point on line, unit direction)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def refine_quad(gray: np.ndarray, quad: np.ndarray, cfg, scale: float = 1.0) -> np.ndarray:
    """Move each side of `quad` onto the strongest nearby image edge, then intersect the sides.

    Quads come from a downscaled copy and from thick edge contours, so corners can be several
    full-res pixels off. For each side, gradient profiles perpendicular to it locate the edge
    with sub-pixel precision (parabolic peak), using the side's dominant edge polarity so text
    near the border does not attract it; a robust line fit replaces the side. The original quad
    is returned whenever the result is implausible (non-convex, corner moved too far, area jump).
    `scale` is the candidate search's downscale factor (sets the search radius)."""
    rc = cfg.detect.refine
    q = np.asarray(quad, np.float64).reshape(4, 2)
    h, w = gray.shape[:2]
    r = float(rc.search_px) + 2.0 / max(scale, 1e-3)
    g = gray.astype(np.float32)
    e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if e.min() < 8:
        return quad
    lines, radius, weak_moved = [], [r] * 4, False
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        line, support = _side_edge(g, a, b, r, rc, w, h)
        if support < rc.weak_side_support and rc.weak_side_search_frac > 0:
            # the side barely touches an edge (it may cut across the page, e.g. the blank end of
            # a receipt): look much further along the normal for a strong, consistent edge
            big = float(rc.weak_side_search_frac) * float(min(e[(i + 1) % 4], e[(i + 3) % 4]))
            line2, support2 = _side_edge(g, a, b, max(big, r), rc, w, h)
            if support2 >= rc.strong_side_support:
                line, radius[i], weak_moved = line2, max(big, r), True
        lines.append(line)
    new = []
    for i in range(4):
        (c1, u1), (c2, u2) = lines[i - 1], lines[i]  # corner i joins side i-1 and side i
        den = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(den) < 1e-6:
            return quad
        t = ((c2[0] - c1[0]) * u2[1] - (c2[1] - c1[1]) * u2[0]) / den
        new.append(c1 + t * u1)
    new = np.asarray(new, np.float32)
    moved = np.linalg.norm(new - q, axis=1)
    allowed = np.array([rc.max_move_frac * max(radius[i - 1], radius[i]) for i in range(4)])  # corner i: sides i-1, i
    max_area_change = float(rc.max_area_change_weak) if weak_moved else 0.1
    if not is_convex_quad(new) or np.any(moved > allowed) or \
            abs(quad_area(new) / max(quad_area(q), 1e-6) - 1) > max_area_change:
        return quad
    return new.astype(np.float32)


def _side_edge(g: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float, rc, w: int, h: int):
    """Edge line near the side a->b: gradient profiles perpendicular to it (half-length `radius`),
    the side's dominant polarity, parabolic sub-pixel peaks, robust line fit.
    Returns ((point, unit direction), support = fraction of profiles that found an edge)."""
    d = b - a
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    nrm = np.array([-d[1], d[0]])
    offs = np.arange(-np.ceil(radius), np.ceil(radius) + 1.0)
    ts = np.linspace(rc.side_margin, 1 - rc.side_margin, int(rc.samples_per_side))
    base = a[None, :] + ts[:, None] * (b - a)[None, :]                    # (S, 2)
    pts = base[:, None, :] + offs[None, :, None] * nrm[None, None, :]     # (S, P, 2)
    prof = cv2.remap(g, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # (S, P)
    der = np.gradient(prof, axis=1)
    sign = 1.0 if np.median(der.max(axis=1)) >= np.median(-der.min(axis=1)) else -1.0
    der = der * sign
    k = der.argmax(axis=1)
    rows = np.arange(len(k))
    good = (der[rows, k] >= rc.min_grad) & (k > 0) & (k < len(offs) - 1)
    good &= (pts[rows, k, 0] >= 0) & (pts[rows, k, 0] < w) & (pts[rows, k, 1] >= 0) & (pts[rows, k, 1] < h)
    if good.sum() < rc.min_points:
        return (a, d), float(good.mean())  # keep the side as it is
    kk = k[good]
    y0, y1, y2 = der[good, kk - 1], der[good, kk], der[good, kk + 1]
    den = y0 - 2 * y1 + y2
    sub = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0).clip(-0.5, 0.5)
    edge = base[good] + (offs[kk] + sub)[:, None] * nrm[None, :]
    c, u = _fit_line(edge)
    res = np.abs((edge - c) @ np.array([-u[1], u[0]]))
    keep = res <= rc.outlier_px
    if keep.sum() >= rc.min_points:
        c, u = _fit_line(edge[keep])
    # support counts only the points that agree with the final line (a scattered side is weak)
    return (c, u), float(keep.sum()) / len(ts)


# ----------------------------------------------------------------------------
# merge and public entry point
# ----------------------------------------------------------------------------
def nms_candidates(cands: Sequence[Candidate], iou_thresh: float) -> List[Candidate]:
    """Greedy suppression of near-duplicates (IoU > iou_thresh). Preference order: contour
    before Hough (exact outline), then higher quad_fit, then larger area."""
    order = sorted(cands, key=lambda c: (_SOURCE_RANK.get(c.source, 9), -round(c.quad_fit, 2), -c.area))
    kept: List[Candidate] = []
    for c in order:
        if all(quad_iou(c.quad, k.quad) <= iou_thresh for k in kept):
            kept.append(c)
    return kept


def _with_map_pages(cands: List[Candidate], small: np.ndarray, probs: Tuple[np.ndarray, np.ndarray],
                    cfg) -> List[Candidate]:
    """P8 (detect.learned.map_quads): one quad per page region of the learned map, in front of the
    classical candidates; where the map is sure of a page, classical outlines that cut it into
    pieces, merge it with a neighbour or spill onto the desk are dropped, and so are repeats of a
    map quad (IoU above dup_iou)."""
    mq = getattr(cfg.detect.learned, "map_quads", None)
    if mq is None or not bool(mq.enabled):
        return cands
    from .map_quads import map_candidates, suppress_conflicts
    interior, border = probs
    pages_c, pages, labels = map_candidates(interior, border, cfg)
    if bool(mq.suppress):
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        cands, _ = suppress_conflicts(cands, pages, labels, interior, cfg, lab)
    return pages_c + [c for c in cands if all(quad_iou(c.quad, m.quad) <= float(mq.dup_iou) for m in pages_c)]


def find_candidates(scene: np.ndarray, cfg) -> List[Candidate]:
    """All candidate document quads of a FULL-RES scene: ordered float32 quads and int32
    contours in full-res coordinates, cand_id 0..n-1. Never raises on odd input ([] instead)."""
    try:
        if scene is None or scene.ndim not in (2, 3) or min(scene.shape[:2]) < 8:
            return []
        if scene.ndim == 2:
            scene = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
        d = cfg.detect
        small, scale = _downscale(scene, int(d.max_side))
        gray, _ = preprocess(small, int(d.max_side), int(d.blur_ksize))
        maps = edge_maps(gray, cfg, small_bgr=small)
        # the paper map (last) holds filled regions, not outlines; so do the per-page faces cut from it
        regions = [maps.pop()]
        if d.text_free.enabled and d.text_free.faces:
            regions.append(paper_faces(regions[0], maps[-1], cfg))
        cands: List[Candidate] = []
        framed: List[Candidate] = []  # P5 completions of pages cut by the image border
        cands += contour_candidates(regions[0], cfg, cv2.RETR_EXTERNAL, framed)
        if len(regions) > 1:
            # a page region is a clean quad unless a missing border merged it with a neighbour;
            # the quad of a merged region is a distorted page that still overlaps it enough to
            # look like one (covered pages get their quads from hidden_corner_candidates)
            cands += [c for c in contour_candidates(regions[1], cfg, cv2.RETR_EXTERNAL, framed)
                      if c.quad_fit >= float(d.text_free.face_min_fit)]
        for i, m in enumerate(maps):
            cs = contour_candidates(m, cfg, cv2.RETR_LIST, framed)
            cands += cs
            # Hough only on the thin Canny maps: the gradient map is thick and, on textured
            # desks, mostly texture (many lines, few page sides). Measured on 80 val scenes:
            # adding it gives T1 recall 0.72 -> 0.80 but 2.4x the time (max 2.7 s > budget)
            # (detect.hough.on_text_free: also the text-free border map, index 3, thin like Canny)
            on_tf = bool(getattr(d.hough, "on_text_free", False)) and d.text_free.enabled and i == 3
            if d.use_hough_fallback and (i < 2 or on_tf) and len(cs) < int(d.hough.run_if_fewer_than):
                cands += hough_candidates(m, cfg)
        probs = learned_probs(small, cfg)
        learned = learned_maps(small, cfg, probs)
        if learned is not None:
            border_map, faces = learned
            cands += contour_candidates(faces, cfg, cv2.RETR_EXTERNAL, framed)
            cands += contour_candidates(border_map, cfg, cv2.RETR_LIST, framed)
            if bool(d.learned.hough):
                cands += hough_candidates(_skeleton(border_map), cfg)
        cands = nms_candidates(cands, float(d.nms_iou))
        hidden: List[Candidate] = []
        if len(regions) > 1:  # completed covered pages: NMS among themselves, then drop exact repeats
            hidden += hidden_corner_candidates(regions[1], cfg)
        if learned is not None:
            hidden += hidden_corner_candidates(learned[1], cfg)
        if hidden:
            hidden = nms_candidates(hidden, float(d.nms_iou))
            cands += [h for h in hidden if all(quad_iou(h.quad, c.quad) <= 0.9 for c in cands)]
        # cap by outline quality first, then area: an area-only cap fills up with big texture
        # quads on cluttered desks and drops small documents (ID cards)
        cands = sorted(cands, key=lambda c: (_SOURCE_RANK.get(c.source, 9), -round(c.quad_fit, 1),
                                             -c.area))[: int(d.max_candidates)]
        if framed:  # after the cap: extra proposals, never instead of a plain quad
            framed = nms_candidates(framed, float(d.nms_iou))[: int(d.frame_completion.max_extra)]
            cands += [f for f in framed if all(quad_iou(f.quad, c.quad) <= 0.9 for c in cands)]
        if probs is not None:
            cands = _with_map_pages(cands, small, probs, cfg)
        cands = sorted(cands, key=lambda c: -c.area)
        out: List[Candidate] = []
        H, W = scene.shape[:2]
        fc = getattr(d, "frame_completion", None)
        m = float(fc.max_outside_frac) if fc is not None and bool(fc.enabled) else float(d.max_outside_frac)
        for c in cands:
            q = order_quad(c.quad / np.float32(scale))
            if not (np.all(q[:, 0] >= -m * W) and np.all(q[:, 0] <= (1 + m) * W)
                    and np.all(q[:, 1] >= -m * H) and np.all(q[:, 1] <= (1 + m) * H)):
                continue  # a rebuilt / extrapolated corner far outside the frame: not trustworthy
            contour = None
            if c.contour is not None:
                contour = np.round(c.contour.astype(np.float64) / scale).astype(np.int32).reshape(-1, 1, 2)
            out.append(Candidate(cand_id=len(out), quad=q, contour=contour, source=c.source,
                                 area=float(quad_area(q)), quad_fit=float(c.quad_fit)))
        return out
    except (cv2.error, ValueError, IndexError) as e:  # a stage never crashes the pipeline
        log.warning("find_candidates failed (%s); returning no candidates", e)
        return []
