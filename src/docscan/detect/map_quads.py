"""
docscan.detect.map_quads -- page quads read from the learned document map (P8).

    page_regions(interior, border, cfg)  -> labels (0 = no page, 1..n = one page each)
    region_quad(mask, cfg)                -> (quad, fit) | None
    map_candidates(interior, border, cfg) -> (candidates, pages, labels)
    suppress_conflicts(cands, pages, labels, interior, cfg, lab) -> (kept, [(dropped, reason)])
    is_confident(fit, interior_mean, cfg) -> bool

The learned map (detect/docseg.py) says which pixels are paper of a document (interior) and where
page outlines run (border), including the seam where one page touches or covers another. Read as
an instance map it answers "which pixels belong to which sheet"; four straight sides per sheet
then give its outline:

1. page_regions: interior minus border, eroded so that pages touching at a corner come apart,
   gives one seed per page; a watershed over the border probability grows each seed back to its
   own edge (between two pages it stops on the border ridge).
2. region_quad: four lines fitted to the region's outline (fit_sides), from a few initial guesses;
   the quad that matches the region best wins. The map rounds corners off, so the corners come
   from intersecting the sides, not from polygon vertices. A stretch of outline on the photo
   frame counts as a side: a page cut by the frame gives the quad of its visible part.
3. suppress_conflicts: where the map is sure of a page, classical outlines that contradict it
   (pieces of it, one outline over two pages, the page plus desk) are dropped. Where the map sees
   no clean page, nothing is dropped: the classical maps stay the fallback.
All coordinates are those of the downscaled search image.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..geometry import is_convex_quad, quad_area
from ..types import Candidate
from .candidates import frame_completion
from .features import extra_features


@dataclass
class MapPage:
    """One page region of the learned map."""
    label: int                # its value in the label image
    quad: np.ndarray          # (4,2) float32
    fit: float                # IoU of the quad (the part inside the photo) with the region
    area: float               # region area, px
    confident: bool           # is_confident: a clean quadrilateral the map is sure of


def is_confident(fit: float, interior_mean: float, cfg) -> bool:
    """The map is sure of a page: its region is a clean quadrilateral and clearly paper.
    (The cascade asks the same of a "map" detection, from its quad_fit and learned_interior.)"""
    mc = cfg.detect.learned.map_quads
    return fit >= float(mc.confident_fit) and interior_mean >= float(mc.confident_interior)


def _disc(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# ----------------------------------------------------------------------------
# 1. page regions
# ----------------------------------------------------------------------------
def page_regions(interior: np.ndarray, border: np.ndarray, cfg) -> np.ndarray:
    """Label image with one label per page (int32, 0 = no page)."""
    from skimage.segmentation import watershed

    lc, mc = cfg.detect.learned, cfg.detect.learned.map_quads
    h, w = interior.shape[:2]
    paper = interior >= float(lc.interior_thresh)
    seeds = (paper & (border < float(mc.seed_border_thresh))).astype(np.uint8)
    seeds = cv2.erode(seeds, _disc(max(1, int(round(float(mc.seed_erode_frac) * max(h, w))))))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(seeds, connectivity=4)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= float(mc.min_seed_frac) * h * w]
    markers = np.zeros((h, w), np.int32)
    for k, i in enumerate(big, start=1):
        markers[lab == i] = k
    if not big:
        return markers
    return watershed(border.astype(np.float32), markers, mask=paper).astype(np.int32)


# ----------------------------------------------------------------------------
# 2. a quad per region
# ----------------------------------------------------------------------------
def _line_fit(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Total-least-squares line: (point on it, unit direction)."""
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    return c, vt[0]


def _intersect(l1, l2) -> Optional[np.ndarray]:
    (c1, u1), (c2, u2) = l1, l2
    den = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(den) < 1e-6:
        return None
    t = ((c2[0] - c1[0]) * u2[1] - (c2[1] - c1[1]) * u2[0]) / den
    return c1 + t * u1


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distance of the points p to the segment a-b, and where they project onto it (t in [0, 1])."""
    d = b - a
    t = np.clip(((p - a) @ d) / max(float(d @ d), 1e-9), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1), t


def fit_sides(q: np.ndarray, pts: np.ndarray, iters: int = 5, corner_skip: float = 0.08) -> np.ndarray:
    """k-lines: every outline point belongs to its nearest side; each side is refitted to its
    points away from the corners (then once more without outliers), and the corners become the
    intersections of neighbouring sides. A side with too few points keeps its line; the last good
    quad is kept if the quad degenerates."""
    q = np.asarray(q, np.float64).reshape(4, 2)
    for _ in range(iters):
        dist_t = [_seg_dist(pts, q[i], q[(i + 1) % 4]) for i in range(4)]
        owner = np.argmin(np.stack([d for d, _ in dist_t], axis=1), axis=1)
        lines = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            length = float(np.linalg.norm(b - a))
            t = dist_t[i][1]
            s = pts[(owner == i) & (t > corner_skip) & (t < 1 - corner_skip)]
            if len(s) < max(6, 0.15 * length):
                lines.append((a, (b - a) / max(length, 1e-9)))
                continue
            c, u = _line_fit(s)
            res = np.abs((s - c) @ np.array([-u[1], u[0]]))
            ok = res <= max(1.5, 2.5 * float(np.median(res)))
            if ok.sum() >= 6:
                c, u = _line_fit(s[ok])
            lines.append((c, u))
        new = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
        if any(x is None for x in new) or not is_convex_quad(np.asarray(new, np.float32)):
            break
        q = np.asarray(new, np.float64)
    return q.astype(np.float32)


def _clipped_iou(q: np.ndarray, mask: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    """IoU of the quad (its part inside the photo) with a region mask whose bounding box is `box`."""
    h, w = mask.shape
    x0, y0, x1, y1 = box
    qx0, qy0 = np.floor(q.min(axis=0)).astype(int)
    qx1, qy1 = np.ceil(q.max(axis=0)).astype(int) + 1
    x0, y0 = max(0, min(x0, qx0)), max(0, min(y0, qy0))
    x1, y1 = min(w, max(x1, qx1)), min(h, max(y1, qy1))
    m = mask[y0:y1, x0:x1] > 0
    qm = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(qm, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    qm = qm.astype(bool)
    return float((qm & m).sum()) / max(float((qm | m).sum()), 1.0)


def _within(q: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    """All four corners inside the box [x0, x1] x [y0, y1]."""
    return bool(np.all((q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1)))


def region_quad(mask: np.ndarray, cfg) -> Optional[Tuple[np.ndarray, float]]:
    """(quad, fit) of one page region, or None. Initial guesses: the hull simplified to four
    corners, the hull's minimum-area rectangle and, for a region on the photo frame, the page's
    own sides extended past the frame (fitted without the frame points). fit = IoU with the
    region. A quad reaching out of the photo (at most detect.max_outside_frac) must beat the best
    quad inside it by extend_margin."""
    mc = cfg.detect.learned.map_quads
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if len(c) < 8:
        return None
    pts = c.reshape(-1, 2).astype(np.float64)
    on_frame = (pts[:, 0] <= 1) | (pts[:, 0] >= w - 2) | (pts[:, 1] <= 1) | (pts[:, 1] >= h - 2)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    x, y, bw, bh = cv2.boundingRect(c)

    inits = []
    for eps in np.linspace(0.01, 0.12, 23):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) <= 4:
            if len(ap) == 4:
                inits.append((ap.reshape(4, 2).astype(np.float32), pts))
            break
    inits.append((cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32), pts))
    if on_frame.any() and (~on_frame).sum() >= 20:
        fq = frame_completion(hull, (h, w))
        if fq is not None:
            inits.append((fq.astype(np.float32), pts[~on_frame]))

    tol = float(cfg.detect.max_outside_frac)
    best_in = best_out = None
    for q0, p in inits:
        q = fit_sides(q0, p, corner_skip=float(mc.corner_skip))
        if not is_convex_quad(q):
            continue
        fit = _clipped_iou(q, mask, (x, y, x + bw, y + bh))
        if _within(q, -2, -2, w + 1, h + 1):
            if best_in is None or fit > best_in[1]:
                best_in = (q, fit)
        elif _within(q, -tol * w, -tol * h, (1 + tol) * w, (1 + tol) * h):
            if best_out is None or fit > best_out[1]:
                best_out = (q, fit)
    if best_out is not None and (best_in is None or best_out[1] > best_in[1] + float(mc.extend_margin)):
        return best_out
    return best_in


# ----------------------------------------------------------------------------
# 3. candidates, and the classical candidates that contradict the map
# ----------------------------------------------------------------------------
def map_candidates(interior: np.ndarray, border: np.ndarray, cfg
                   ) -> Tuple[List[Candidate], List[MapPage], np.ndarray]:
    """One candidate (source "map", quad_fit = region fit) per page region whose quad fits it at
    least min_fit and passes the usual size limits; the regions as MapPage; the label image."""
    d, mc = cfg.detect, cfg.detect.learned.map_quads
    h, w = interior.shape[:2]
    min_area, max_area = float(d.min_area_frac) * h * w, float(d.max_area_frac) * h * w
    labels = page_regions(interior, border, cfg)
    cands: List[Candidate] = []
    pages: List[MapPage] = []
    for k in range(1, int(labels.max()) + 1):
        m = labels == k
        area = float(m.sum())
        if area < min_area:
            continue
        r = region_quad(m.astype(np.uint8), cfg)
        if r is None or r[1] < float(mc.min_fit):   # no quadrilateral (a blob of half-seen pages)
            continue
        q, fit = r
        qa = quad_area(q)
        if not min_area <= qa <= max_area or np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).min() < float(d.min_side_px):
            continue
        pages.append(MapPage(label=k, quad=q, fit=float(fit), area=area,
                             confident=is_confident(fit, float(interior[m].mean()), cfg)))
        cands.append(Candidate(cand_id=-1, quad=q, contour=None, source="map", area=qa, quad_fit=float(fit)))
    return cands, pages, labels


def side_contrast_min(q: np.ndarray, lab: np.ndarray) -> float:
    """Weakest colour contrast across the quad's sides: the classifier's side_contrast_min
    feature (features.extra_features), on the downscaled image in Lab."""
    return float(extra_features(np.asarray(q, np.float32), {"scale": 1.0, "lab": lab, "maps": None})[0])


def suppress_conflicts(cands: Sequence[Candidate], pages: Sequence[MapPage], labels: np.ndarray,
                       interior: np.ndarray, cfg, lab: Optional[np.ndarray] = None
                       ) -> Tuple[List[Candidate], List[Tuple[Candidate, str]]]:
    """Drop the classical candidates that contradict a CONFIDENT map page; returns (kept,
    [(dropped, reason)]). Reasons:
      "piece"  -- lies on the page (piece_inside of its area) and is clearly smaller than it:
                  a text block, a printed box, half a page;
      "merges" -- holds most (hold_frac) of two or more confident pages: touching pages as one;
      "spills" -- holds most of one page plus a stretch of what the map calls "no paper" (desk,
                  floor, a shadow), unless every side of it has colour contrast (`lab` given):
                  the map often leaves an ID card's portrait out of the card, and the card's real
                  outline must not look like a spill.
    Candidates near no confident page are never touched."""
    mc = cfg.detect.learned.map_quads
    conf = [p for p in pages if p.confident]
    if not conf:
        return list(cands), []
    region = {p.label: labels == p.label for p in conf}
    # the map's edge is soft: a band around the page does not count as "beyond" it
    band = {p.label: cv2.dilate(region[p.label].astype(np.uint8),
                                _disc(max(1, int(round(float(mc.spill_band_frac) * np.sqrt(p.area)))))) > 0
            for p in conf}
    paper = interior >= float(cfg.detect.learned.interior_thresh)
    kept: List[Candidate] = []
    dropped: List[Tuple[Candidate, str]] = []
    for c in cands:
        qm = np.zeros(labels.shape, np.uint8)
        cv2.fillPoly(qm, [np.round(c.quad).astype(np.int32)], 1)
        qm = qm.astype(bool)
        qa = max(float(qm.sum()), 1.0)
        reason, held = None, []
        for p in conf:
            inter = float((qm & region[p.label]).sum())
            if inter / qa >= float(mc.piece_inside) and qa <= float(mc.piece_max_area) * p.area:
                reason = "piece"
                break
            if inter / p.area >= float(mc.hold_frac):
                held.append(p)
        if reason is None and len(held) >= 2:
            reason = "merges"
        elif reason is None and len(held) == 1:
            rest = qm & ~band[held[0].label]
            if rest.sum() >= float(mc.spill_min_frac) * held[0].area \
                    and paper[rest].mean() <= float(mc.spill_max_paper) \
                    and (lab is None or side_contrast_min(c.quad, lab) < float(mc.spill_veto_contrast)):
                reason = "spills"
        if reason is None:
            kept.append(c)
        else:
            dropped.append((c, reason))
    return kept, dropped
