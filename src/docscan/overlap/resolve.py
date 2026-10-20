"""
Member B owns this package (STRETCH goal).  PUBLIC CONTRACT (v1.1):

    resolve_overlaps(scene_bgr, detections, cfg, classify=None) -> List[Detection]

Input : ALL detections of the scene (accepted AND rejected), exactly as detect_all returns them.
Output: ALL detections after repair, where
          * ACCEPTED detections may get a repaired quad (hidden corners completed by line
            extension), an updated quad_fit, occlusion_est and source="overlap_resolved";
            their det_id does not change;
          * a merged blob (two touching documents in one contour), accepted OR rejected, may be
            REPLACED by split children: the parent is removed, every child gets a new det_id
            starting at max(all input det_ids) + 1 and source="overlap_resolved";
          * children are judged by `classify` (A's detect.api.classify_candidates, injected by
            the pipeline so this package never imports detect/): classify(scene, cands, cfg)
            -> List[Detection], det_ids local to that call (re-number them). If classify is
            None (oracle runs), children of an ACCEPTED parent inherit accepted=True,
            score and decided_by; children of a rejected parent are not created;
          * rejected detections that are not split are returned unchanged.
Must be the identity when cfg.overlap.enabled is False, must never raise on valid input
(log and return the input unchanged on failure), and det_ids must stay unique.
Why ALL detections: the cascade usually REJECTS merged blobs (for two similar-sized documents
the blob's IoU with either one is at most about 0.5, so blobs are negatives in training), so an
accepted-only stage would never see the blobs it is supposed to split.

How a blob is split. Where one page lies across another, the outline of the pair has an inward
notch (a reflex corner) at each point where an edge of one page meets an edge of the other.
The cut that separates the pages runs along one of the two edges that meet at a notch, or
straight from one notch to another. Every such cut is tried; the one whose pieces look most
like clean quadrilaterals wins, and only if it beats the unsplit outline. Each piece then gets
a quad by extending its visible edges, which also restores a corner hidden under the other page.
The pieces are re-judged by the detector's own classifier, so a piece that is really a folder or
a phone is rejected the same way it would be on its own. quad_fit can't be used to find blobs:
the cascade's quad for two stacked pages often has almost the same area as their outline.
"""
from __future__ import annotations

import itertools
import logging
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

from ..geometry import is_convex_quad, order_quad, quad_area, quad_iou, quad_mask
from ..types import Candidate, Detection

log = logging.getLogger("docscan.overlap")

Classifier = Callable[[np.ndarray, List[Candidate], Any], List[Detection]]
Piece = Tuple[np.ndarray, np.ndarray, float]  # (piece outline (N,1,2) int32, quad (4,2), fit)

WORK_SIDE = 512  # blobs are analysed on a copy whose long side is at most this (speed)


# ----------------------------------------------------------------------------
# small geometry helpers
# ----------------------------------------------------------------------------
def _line_intersection(p1, p2, p3, p4) -> Optional[np.ndarray]:
    """Intersection of the infinite lines p1-p2 and p3-p4 (None if they are parallel)."""
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def _is_duplicate(a: np.ndarray, b: np.ndarray, cfg) -> bool:
    """The detector's duplicate rule (cfg.cascade.dedup_*), so 'duplicate' means the same here."""
    if quad_iou(a, b) > float(cfg.cascade.dedup_iou):
        return True
    small = min(quad_area(a), quad_area(b))
    if small <= 1e-6:
        return False
    inter, _ = cv2.intersectConvexConvex(np.ascontiguousarray(a, np.float32),
                                         np.ascontiguousarray(b, np.float32))
    return float(inter) / small > float(cfg.cascade.dedup_containment)


def _approx(contour: np.ndarray, frac: float) -> np.ndarray:
    return cv2.approxPolyDP(contour, frac * cv2.arcLength(contour, True), True).reshape(-1, 2).astype(np.float64)


# ----------------------------------------------------------------------------
# PLAN B4 helpers
# ----------------------------------------------------------------------------
def find_concavities(contour: np.ndarray, min_depth: float, mask: Optional[np.ndarray] = None,
                     min_gap_ratio: float = 0.0, approx_frac: float = 0.01) -> Tuple[np.ndarray, List[int]]:
    """Polygon of the outline and the indices of its notches: reflex corners at least `min_depth`
    px inside the convex hull (shallow ones are just jagged edges). With the filled `mask`, a notch
    also needs an empty region in front of it of at least min_gap_ratio x depth^2: where two pages
    meet that region is a wide wedge, while an edge contour that ran into a line of text leaves a
    slit that is deep but only a few pixels wide."""
    poly = _approx(contour, approx_frac)
    if len(poly) < 4:
        return poly, []
    hull = cv2.convexHull(contour)
    orient = np.sign(cv2.contourArea(poly.astype(np.float32), oriented=True)) or 1.0
    lab = stats = None
    if mask is not None and min_gap_ratio > 0:
        gap = cv2.fillConvexPoly(np.zeros_like(mask), hull.reshape(-1, 2).astype(np.int32), 255)
        gap[mask > 0] = 0
        _, lab, stats, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
    out = []
    for i in range(len(poly)):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % len(poly)]
        turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if np.sign(turn) != -orient:      # same sign as the oriented area = a convex corner
            continue
        depth = cv2.pointPolygonTest(hull, (float(b[0]), float(b[1])), True)
        if depth < min_depth:
            continue
        if lab is not None:
            x, y, r = int(round(b[0])), int(round(b[1])), 4
            ids = np.unique(lab[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1])
            gap_area = max((stats[k, cv2.CC_STAT_AREA] for k in ids if k > 0), default=0)
            if gap_area < min_gap_ratio * depth ** 2:
                continue
        out.append(i)
    return poly, out


def complete_quad_by_line_extension(poly: np.ndarray, scene_hw: Tuple[int, int],
                                    max_aspect: float = 10.0,
                                    drop_first: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None
                                    ) -> Optional[np.ndarray]:
    """Reduce a convex polygon to 4 corners: repeatedly drop the edge whose removal adds the least
    area, extending its two neighbours until they meet (that meeting point is a hidden corner).
    Edges for which drop_first(p, q) is true are dropped before any other (a cut that follows no
    page edge). None if the result is not a plausible page: not convex, a sliver, or more than
    10% outside the image."""
    p = [np.asarray(v, np.float64) for v in poly]
    while len(p) > 4:
        best = None
        n = len(p)
        for i in range(n):
            a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
            x = _line_intersection(a, b, d, c)
            if x is None:
                continue
            # x must lie beyond b (on the ray a->b) and beyond c (on the ray d->c), else the
            # "corner" would fold the polygon
            if np.dot(x - b, b - a) < 0 or np.dot(x - c, c - d) < 0:
                continue
            added = abs((c[0] - b[0]) * (x[1] - b[1]) - (c[1] - b[1]) * (x[0] - b[0])) / 2
            key = (not (drop_first is not None and drop_first(b, c)), added)
            if best is None or key < best[0]:
                best = (key, i, x)
        if best is None:
            return None
        _, i, x = best
        j = (i + 1) % len(p)
        p[i] = x
        del p[j]
    if len(p) != 4:
        return None
    q = order_quad(np.array(p, np.float32))
    if not is_convex_quad(q):
        return None
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if sides.min() < 1e-3 or max(sides[0] + sides[2], sides[1] + sides[3]) / \
            max(min(sides[0] + sides[2], sides[1] + sides[3]), 1e-6) > max_aspect:
        return None
    h, w = scene_hw
    clipped, _ = cv2.intersectConvexConvex(q, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    if clipped < 0.9 * quad_area(q):
        return None
    # mostly inside can still mean one long corner far outside: keep corners within the 10%
    # margin validate_detections allows
    if not (np.all(q[:, 0] > -0.1 * w) and np.all(q[:, 0] < 1.1 * w)
            and np.all(q[:, 1] > -0.1 * h) and np.all(q[:, 1] < 1.1 * h)):
        return None
    return q


def _on_line(a: np.ndarray, b: np.ndarray, tol: float) -> Callable[[np.ndarray, np.ndarray], bool]:
    """Predicate: both ends of an edge lie within `tol` px of the infinite line a-b."""
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    dist = lambda p: abs((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0])
    return lambda p, q: dist(p) <= tol and dist(q) <= tol


def _piece(contour: np.ndarray, scene_hw: Tuple[int, int], cfg, drop_first=None) -> Optional[Piece]:
    """Quad for one piece of a blob, and how well it fills that quad (area / quad area)."""
    hull = cv2.convexHull(contour)
    area = float(cv2.contourArea(contour))
    for frac in (0.01, 0.02, 0.04):
        poly = _approx(hull, frac)
        if len(poly) < 4:
            continue
        q = complete_quad_by_line_extension(poly, scene_hw, float(cfg.overlap.max_aspect), drop_first)
        if q is not None:
            return contour, q, float(np.clip(area / max(quad_area(q), 1e-6), 0.0, 1.0))
    return None


def _cut_lines(poly: np.ndarray, notches: List[int], reach: float):
    """Candidate cuts (start, end, along_edge): along both edges that meet at each notch, and from
    notch to notch (that chord crosses the overlap diagonally, so it follows no edge)."""
    n = len(poly)
    for i in notches:
        v = poly[i]
        for nb in (poly[i - 1], poly[(i + 1) % n]):
            d = v - nb
            d = d / max(np.linalg.norm(d), 1e-9)
            yield v - 2 * d, v + reach * d, True    # start just behind the notch, run through the blob
    for i, j in itertools.combinations(notches, 2):
        d = poly[j] - poly[i]
        d = d / max(np.linalg.norm(d), 1e-9)
        yield poly[i] - 2 * d, poly[j] + 2 * d, False


def _outline(contour: np.ndarray, cfg):
    """The blob as a filled mask (holes filled) on a working copy whose long side is at most
    WORK_SIDE. Returns (mask, outline in mask coords, offset, scale) or None."""
    x, y, bw, bh = cv2.boundingRect(contour)
    s = min(1.0, WORK_SIDE / max(bw, bh, 1))
    pad = 4
    org = np.array([x, y], np.float64)
    mask = np.zeros((int(bh * s) + 2 * pad, int(bw * s) + 2 * pad), np.uint8)
    cv2.fillPoly(mask, [np.round((contour.reshape(-1, 2) - org) * s).astype(np.int32) + pad], 255)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, [c], -1, 255, -1)      # holes filled
    return mask, c, org - pad / s, s


def _edge_support(gx, gy, inner, a, b) -> Optional[float]:
    """Median gradient across the cut a->b, over the part of it inside `inner`."""
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1:
        return None
    d /= L
    pts = a + np.arange(0, L, 1.0)[:, None] * d
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (xi >= 0) & (yi >= 0) & (xi < inner.shape[1]) & (yi < inner.shape[0])
    xi, yi = xi[ok], yi[ok]
    ok = inner[yi, xi] > 0
    if ok.sum() < 10:
        return None
    xi, yi = xi[ok], yi[ok]
    return float(np.median(np.abs(gx[yi, xi] * -d[1] + gy[yi, xi] * d[0])))


def _split_once(contour: np.ndarray, gray: np.ndarray, cfg) -> Optional[List[Tuple[np.ndarray, Any]]]:
    """Best cut of one outline into >= 2 pieces (outline, drop_first rule for its quad), or None
    if no cut beats leaving it whole.
    A cut along a page edge must also follow an edge in the image (the border of the upper page,
    or its shadow): an L-shaped outline can be two pages, or one page with something lying on a
    corner, and only the image tells them apart (a cut through one page crosses plain paper)."""
    scene_hw = gray.shape[:2]
    o = cfg.overlap
    if float(cv2.contourArea(contour)) < float(o.min_solidity) * float(cv2.contourArea(cv2.convexHull(contour))):
        return None  # an open edge chain, not a closed outline: nothing to cut
    got = _outline(contour, cfg)
    if got is None:
        return None
    mask, c, org, s = got
    to_scene = lambda pts: np.round(pts.reshape(-1, 2) / s + org).astype(np.int32).reshape(-1, 1, 2)
    area = float(cv2.contourArea(c))
    hull_area = float(cv2.contourArea(cv2.convexHull(c)))
    if area <= 0 or hull_area <= 0:
        return None
    poly, notches = find_concavities(c, float(o.min_notch_depth_frac) * np.sqrt(hull_area),
                                     mask, float(o.min_notch_gap_ratio))
    if not notches:
        return None
    M = np.array([[s, 0, -s * org[0]], [0, s, -s * org[1]]], np.float64)
    work = cv2.GaussianBlur(cv2.warpAffine(gray, M, mask.shape[::-1], flags=cv2.INTER_LINEAR), (0, 0), 1.0)
    gx, gy = cv2.Sobel(work, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(work, cv2.CV_32F, 0, 1, ksize=3)
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8))
    rim = (mask > 0) & (inner == 0)
    rim_strength = float(np.median(np.hypot(gx[rim], gy[rim]))) if rim.any() else 0.0
    min_support = float(o.min_cut_edge_support) * rim_strength
    whole = _piece(to_scene(c), scene_hw, cfg)
    best_score = max(whole[2] if whole else 0.0, area / hull_area) + float(o.min_split_gain)
    best = None
    for a, b, along_edge in _cut_lines(poly, notches, float(np.hypot(*mask.shape))):
        if along_edge and min_support > 0:
            sup = _edge_support(gx, gy, inner, a, b)
            if sup is None or sup < min_support:
                continue
        m = mask.copy()
        cv2.line(m, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), 0, 2)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        keep = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= float(o.min_piece_frac) * area]
        if len(keep) < 2:
            continue
        # a notch-to-notch cut is the overlap's diagonal, not a page edge: when a piece is reduced
        # to a quad, that edge goes first, so the corner behind it is rebuilt from the real edges
        drop = None
        if not along_edge:
            sa, sb = a / s + org, b / s + org
            drop = _on_line(sa, sb, max(3.0, 3.0 / s))
        pieces = []
        for k in keep:
            cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pieces.append(_piece(to_scene(max(cs, key=cv2.contourArea)), scene_hw, cfg, drop))
        if any(p is None for p in pieces):
            continue
        score = min(p[2] for p in pieces)
        if score > best_score:
            best_score, best = score, [(p[0], drop) for p in pieces]
    return best


def split_merged_blob(det: Detection, gray: np.ndarray, cfg) -> List[Piece]:
    """Pieces of a merged blob (each with its quad and fit); [] if the outline isn't a blob.
    Pieces are split again (up to cfg.overlap.max_split_depth) for three or more pages."""
    def rec(c, drop, lvl):
        parts = _split_once(c, gray, cfg) if lvl < int(cfg.overlap.max_split_depth) else None
        if not parts:
            p = _piece(c, gray.shape[:2], cfg, drop)
            return [p] if p is not None else []
        return [q for part, dr in parts for q in rec(part, dr, lvl + 1)]

    if det.contour is None or len(det.contour) < 4:
        return []
    parts = _split_once(det.contour, gray, cfg)
    if not parts:
        return []
    return [q for part, dr in parts for q in rec(part, dr, 1)]


def estimate_occlusion(quad: np.ndarray, others: List[np.ndarray], scene_hw) -> float:
    """Fraction of `quad` covered by the other detections' quads."""
    if not others:
        return 0.0
    m = quad_mask(scene_hw, quad) > 0
    if not m.any():
        return 0.0
    cover = np.zeros_like(m)
    for q in others:
        cover |= quad_mask(scene_hw, q) > 0
    return float((m & cover).sum() / m.sum())


# ----------------------------------------------------------------------------
# public
# ----------------------------------------------------------------------------
def _resolve(scene_bgr: np.ndarray, detections: List[Detection], cfg,
             classify: Optional[Classifier]) -> List[Detection]:
    hw = scene_bgr.shape[:2]
    gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY) if scene_bgr.ndim == 3 else scene_bgr
    next_id = max(d.det_id for d in detections) + 1
    parents, proposals = set(), []        # proposals: (parent, piece)
    for d in detections:
        if classify is None and not d.accepted:
            continue                      # oracle runs: nothing would judge these children
        pieces = split_merged_blob(d, gray, cfg)
        if pieces:
            parents.add(d.det_id)
            proposals += [(d, p) for p in pieces]
    if not proposals:
        return list(detections)

    # the same blob is usually traced on several edge maps: keep one proposal per page, the
    # best-fitting; drop pages that an accepted, unsplit detection already covers
    kept_acc = [d.quad for d in detections if d.accepted and d.det_id not in parents]
    proposals.sort(key=lambda dp: -dp[1][2])
    uniq: List[Tuple[Detection, Piece]] = []
    for d, p in proposals:
        if any(_is_duplicate(p[1], k, cfg) for k in kept_acc):
            continue
        if any(quad_iou(p[1], u[1][1]) > float(cfg.overlap.proposal_nms_iou) for u in uniq):
            continue
        uniq.append((d, p))

    cands = [Candidate(cand_id=i, quad=q, contour=c, source="overlap_resolved",
                       area=quad_area(q), quad_fit=fit) for i, (_, (c, q, fit)) in enumerate(uniq)]
    if classify is not None:
        children = list(classify(scene_bgr, cands, cfg)) if cands else []
        for ch in children:
            ch.source = "overlap_resolved"
    else:
        children = [Detection(det_id=-1, quad=cd.quad, score=d.score, accepted=True,
                              decided_by=d.decided_by, source="overlap_resolved",
                              contour=cd.contour, quad_fit=cd.quad_fit)
                    for (d, _), cd in zip(uniq, cands)]
    # an accepted child may not duplicate a detection that stays accepted (A's v1.1 guarantee)
    for ch in children:
        if ch.accepted and any(_is_duplicate(ch.quad, k, cfg) for k in kept_acc):
            ch.accepted = False
    for i, ch in enumerate(children):
        ch.det_id = next_id + i
    out = [d for d in detections if d.det_id not in parents] + children
    acc = [d for d in out if d.accepted]
    for ch in children:
        if ch.accepted:
            ch.occlusion_est = estimate_occlusion(ch.quad, [a.quad for a in acc if a is not ch], hw)
    return out


def resolve_overlaps(scene_bgr: np.ndarray, detections: List[Detection], cfg,
                     classify: Optional[Classifier] = None) -> List[Detection]:
    if not cfg.overlap.enabled or not detections:
        return list(detections)
    try:
        return _resolve(scene_bgr, detections, cfg, classify)
    except Exception:  # never take the scene down: the unrepaired detections are still valid
        log.exception("overlap stage failed; returning the detections unchanged")
        return list(detections)
