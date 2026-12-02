"""
docscan.detect.cascade -- Member A. Rejection cascade orchestration (PLAN A4).

    run_cascade(scene, cands, cfg, model="auto") -> List[Detection]   # features + decide
    decide(cands, feats, cfg, model, dl_fn=None) -> List[Detection]   # no image needed

Stage 1 heuristics (reject-only) -> stage 2 classical ML (accept / reject / ambiguous) ->
stage 3 DL tie-breaker for the ambiguous ones (mode "full" with cascade.dl.enabled and a head
available; otherwise p_ml >= final_accept_thresh decides). Then (v1.1) duplicate ACCEPTED
detections are suppressed, and det_ids are assigned after sorting by (accepted desc, area desc).
Stateless: B's overlap stage calls this again on split proposals.
"""
from __future__ import annotations

import logging
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from ..geometry import order_quad, quad_area, quad_iou
from ..types import Candidate, Detection
from .features import FEATURE_NAMES
from . import classifier, dl_tiebreak
from .features import extract_features, scene_context, feature_names
from .candidates import refine_quad
from .heuristics import heuristic_stage

log = logging.getLogger("docscan.detect.cascade")

MODES = ("full", "heuristic_only", "heuristic_ml")


_PARTNER: dict = {}
_QUALITY: dict = {}


def _quality_model(cfg):
    """The fit-quality regressor (predicts each quad's IoU with its document), or None."""
    import joblib
    from ..config import resolve_path
    path = resolve_path(cfg.cascade.quality.model_path)
    key = (str(path), path.stat().st_mtime if path.exists() else 0)
    if key not in _QUALITY:
        _QUALITY.clear()
        _QUALITY[key] = joblib.load(path) if path.exists() else None
    return _QUALITY[key]


def _partner_model(cfg):
    """The classical partner of cascade.combine (its own feature list: a prefix of the full one)."""
    import joblib
    from ..config import resolve_path
    path = resolve_path(cfg.cascade.combine.model_path)
    if str(path) not in _PARTNER:
        _PARTNER[str(path)] = joblib.load(path) if path.exists() else None
    return _PARTNER[str(path)]


def _intersection_area(a: np.ndarray, b: np.ndarray) -> float:
    inter, _ = cv2.intersectConvexConvex(np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32))
    return float(inter)


def is_duplicate(a: np.ndarray, b: np.ndarray, cfg) -> bool:
    """IoU above cascade.dedup_iou, or intersection / smaller area above cascade.dedup_containment."""
    if quad_iou(a, b) > float(cfg.cascade.dedup_iou):
        return True
    small = min(quad_area(a), quad_area(b))
    if small <= 1e-6:
        return False
    return _intersection_area(a, b) / small > float(cfg.cascade.dedup_containment)


def _is_piece_of(piece: Detection, container: Detection, cfg) -> bool:
    """`piece` lies inside the larger `container` (intersection / area(piece) above
    dedup_containment) without being a near-copy of it (IoU <= dedup_iou), and the container is a
    clean quadrilateral (fitting at least as well as the piece) that scores about as high."""
    c = cfg.cascade
    if (container.quad_fit < max(float(c.dedup_container_min_fit), piece.quad_fit)
            or container.score < piece.score - float(c.dedup_container_score_margin)):
        return False
    small, big = piece.quad, container.quad
    a_s, a_b = quad_area(small), quad_area(big)
    if a_s <= 1e-6 or a_b <= a_s or quad_iou(small, big) > float(c.dedup_iou):
        return False
    return _intersection_area(small, big) / a_s > float(c.dedup_containment)


def _map_trusted(source: str, quad_fit: float, features: Optional[np.ndarray], cfg) -> bool:
    """P8 (cascade.map_trust): a page the learned map is sure of (map_quads.is_confident: its
    quad_fit is the region fit, learned_interior the map's mean inside the quad)."""
    mt = getattr(cfg.cascade, "map_trust", None)
    if source != "map" or mt is None or not bool(mt.enabled) or features is None:
        return False
    names = feature_names(cfg)
    if "learned_interior" not in names or len(features) <= names.index("learned_interior"):
        return False
    from .map_quads import is_confident
    return is_confident(quad_fit, float(features[names.index("learned_interior")]), cfg)


def _is_poor_container(container: Detection, piece: Detection, cfg) -> bool:
    """The opposite case of _is_piece_of: a larger outline that is NOT a clean quadrilateral
    (quad_fit < dedup_container_min_fit) holds a clean accepted outline (quad_fit >= that). The poor
    outline is usually an edge chain that ran from the document into the clutter around it (a huge
    triangle around a card), so the clean outline inside it is the document."""
    min_fit = float(cfg.cascade.dedup_container_min_fit)
    if container.quad_fit >= min_fit or piece.quad_fit < min_fit:
        return False
    # only a confident piece: on the real-photo dev set the borderline ones (DL tie-breaker, 0.5-0.7)
    # were the photo area of a card whose own outline fitted a bit worse
    if piece.score < float(getattr(cfg.cascade, "dedup_clean_piece_min_score", 0.0)):
        return False
    a_p, a_c = quad_area(piece.quad), quad_area(container.quad)
    if a_p <= 1e-6 or a_c <= a_p:
        return False
    return _intersection_area(piece.quad, container.quad) / a_p > float(cfg.cascade.dedup_containment)


def decide(cands: Sequence[Candidate], feats: np.ndarray, cfg, model: Optional[dict],
           dl_fn: Optional[Callable[[List[int], np.ndarray], np.ndarray]] = None,
           fit: Optional[np.ndarray] = None) -> List[Detection]:
    """Cascade decisions for candidates whose feature rows are given (no image needed, so the
    trainer can replay the cascade on cached features). `model` None -> heuristic stage only.
    `dl_fn(indices, p_ml)` -> P(document) for the ambiguous candidates (stage 3), or None."""
    c = cfg.cascade
    mode = c.mode if c.mode in MODES else "full"
    if mode != c.mode:
        log.warning("unknown cascade.mode %r: using 'full'", c.mode)
    feats = np.asarray(feats, np.float32).reshape(len(cands), -1)
    use_ml = mode != "heuristic_only" and model is not None

    reasons = [heuristic_stage(f, cd, cfg) for f, cd in zip(feats, cands)]
    survivors = [i for i, r in enumerate(reasons) if r is None]
    p = np.zeros(len(cands))
    if use_ml and survivors:
        p[survivors] = classifier.predict_proba_batch(model, feats[survivors])
        cb = getattr(c, "combine", None)
        if cb is not None and bool(cb.enabled):
            # experiment: a second, classical-feature classifier next to the network-aware one
            partner = _partner_model(cfg)
            if partner is not None:
                n = len(partner["feature_names"])
                q = classifier.predict_proba_batch(partner, feats[survivors][:, :n])
                p[survivors] = np.maximum(p[survivors], q) if cb.rule == "max" else 0.5 * (p[survivors] + q)
    ambiguous = [i for i in survivors if c.ml.reject_lo < p[i] < c.ml.accept_hi] if use_ml else []
    # P8: a page the learned map is sure of, which stage 2 leans towards accepting, is accepted; the
    # DL tie-breaker is not asked (it leans towards rejecting true documents)
    trusted = {i for i in ambiguous if _map_trusted(cands[i].source, cands[i].quad_fit, feats[i], cfg)}
    ambiguous = [i for i in ambiguous if i not in trusted]
    p_dl = {}
    if ambiguous and mode == "full" and c.dl.enabled and dl_fn is not None:
        p_dl = dict(zip(ambiguous, (float(v) for v in dl_fn(ambiguous, p[ambiguous]))))

    dets: List[Detection] = []
    for i, (cd, f) in enumerate(zip(cands, feats)):
        if reasons[i] is not None:
            score, accepted, by = 0.0, False, "heuristic"
        elif not use_ml:
            # heuristic-only (ablation, or no model file): every survivor is accepted
            score, accepted, by = 1.0, True, "heuristic"
        else:
            score, by = float(p[i]), "ml"
            if score >= c.ml.accept_hi or i in trusted:
                accepted = True
            elif score <= c.ml.reject_lo:
                accepted = False
            elif i in p_dl:  # ambiguous, decided by the DL tie-breaker
                score, by = p_dl[i], "dl"
                accepted = score >= c.dl.accept_thresh
            else:  # ambiguous without stage 3: the ML score decides
                accepted = score >= c.final_accept_thresh
        dets.append(Detection(det_id=-1, quad=np.asarray(cd.quad, np.float32).reshape(4, 2),
                              score=float(np.clip(score, 0.0, 1.0)), accepted=bool(accepted),
                              decided_by=by, source=cd.source, contour=cd.contour,
                              quad_fit=float(np.clip(cd.quad_fit, 0.0, 1.0)), features=f.copy()))

    # (v1.1) no two accepted detections may be duplicates: keep the higher score (then the
    # better outline, then the larger area); the loser is rejected with decided_by unchanged.
    # Measured on val: "larger wins" is worse (rejection recall 0.83 -> 0.74), because among
    # near-identical duplicates the larger outline is usually not the best-fitting one.
    # Exception (cascade.dedup_keep_container): a kept detection that lies inside a LARGER accepted
    # one without being a near-copy of it (IoU <= dedup_iou) is a piece of a document (half a card
    # cut along its photo, a strip of a page); the larger outline replaces it, but only if that
    # outline is itself a clean quadrilateral (quad_fit >= dedup_container_min_fit) and scores
    # about as high. A poorly fitting container is usually two touching pages merged into one
    # outline, and then the "piece" is a real page. Measured: most cards lost to dedup on the
    # real-photo dev set were beaten by such a piece.
    qc = getattr(c, "quality", None)
    use_fit = fit is not None and qc is not None and bool(qc.enabled)
    first_acc = [d for d in dets if d.accepted]
    if use_fit:
        # fit-quality selection: the duplicate contest is decided by the predicted IoU of each quad
        # with its document, not by P(document). Quads the classifier rejected but did not rule out
        # (score >= quality.min_score) may compete, but only against an accepted quad of the same
        # spot (IoU >= quality.link_iou): nothing new is detected, a sloppy quad can be replaced.
        for d, q in zip(dets, fit):
            d._fit = float(q)
        acc0 = [d for d in dets if d.accepted]
        for i, d in enumerate(dets):
            if (not d.accepted and reasons[i] is None and d.score >= float(qc.min_score)
                    and any(quad_iou(d.quad, a.quad) >= float(qc.link_iou) for a in acc0)):
                d.accepted = True
        if str(qc.get("rank", "fit")) == "fit_x_score":
            acc = sorted((d for d in dets if d.accepted), key=lambda d: (-d._fit * d.score, -quad_area(d.quad)))
        else:
            acc = sorted((d for d in dets if d.accepted), key=lambda d: (-d._fit, -d.score, -quad_area(d.quad)))
    else:
        acc = sorted((d for d in dets if d.accepted), key=lambda d: (-d.score, -d.quad_fit, -quad_area(d.quad)))
    keep_container = bool(getattr(c, "dedup_keep_container", False))
    clean_piece = bool(getattr(c, "dedup_clean_piece", False))
    kept: List[Detection] = []
    for d in acc:
        dups = [k for k in kept if is_duplicate(d.quad, k.quad, cfg)]
        if not dups:
            kept.append(d)
        elif ((keep_container and all(_is_piece_of(k, d, cfg) for k in dups) and
               (not use_fit or all(d._fit >= k._fit for k in dups))) or
              (clean_piece and all(_is_poor_container(k, d, cfg) for k in dups))):
            # (with fit quality) a bigger outline replaces a piece only if it is predicted to fit its
            # document at least as well: a sloppy outline spanning a page and its neighbour contains
            # the page too, and used to win here (the largest source of misses on synthetic val)
            for k in dups:
                k.accepted = False
            # by identity: Detection's dataclass __eq__ compares numpy arrays and would raise
            kept = [x for x in kept if not any(x is k for k in dups)]
            kept.append(d)
        else:
            d.accepted = False

    if use_fit:
        # a quad brought into the contest from the rejected ones may only REPLACE an accepted quad
        # of the same document, never become an extra detection
        for d in dets:
            if d.accepted and not any(d is a for a in first_acc):
                if not any((not a.accepted) and is_duplicate(d.quad, a.quad, cfg) for a in first_acc):
                    d.accepted = False

    dets.sort(key=lambda d: (not d.accepted, -quad_area(d.quad)))
    for i, d in enumerate(dets):
        d.det_id = i  # local to this call (the overlap stage renumbers its own)
    return dets


# ----------------------------------------------------------------------------
# P4: pieces of one document -> the whole document
# ----------------------------------------------------------------------------
def _dominant_angle(q: np.ndarray) -> float:
    """Orientation of a quad's sides, modulo 90 degrees (length-weighted circular mean)."""
    d = np.roll(q, -1, axis=0) - q
    ang = np.arctan2(d[:, 1], d[:, 0]) * 4.0  # x4: period 90 deg -> 360
    L = np.hypot(d[:, 0], d[:, 1])
    return float(np.degrees(np.arctan2((L * np.sin(ang)).sum(), (L * np.cos(ang)).sum())) / 4.0)


def _angle_diff90(a: float, b: float) -> float:
    d = abs(a - b) % 90.0
    return min(d, 90.0 - d)


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    """0 if two convex quads intersect, else the smallest corner-to-polygon distance."""
    if _intersection_area(a, b) > 0:
        return 0.0
    ca, cb = a.reshape(-1, 1, 2).astype(np.float32), b.reshape(-1, 1, 2).astype(np.float32)
    return float(min(min(-cv2.pointPolygonTest(cb, (float(x), float(y)), True) for x, y in a),
                     min(-cv2.pointPolygonTest(ca, (float(x), float(y)), True) for x, y in b)))


def _union_quad(a: np.ndarray, b: np.ndarray) -> Optional[tuple]:
    """(quad, fit) for the union of two quads: the hull reduced to 4 corners; fit = union area /
    quad area. None if the hull is not close to a quadrilateral."""
    hull = cv2.convexHull(np.concatenate([a, b]).reshape(-1, 1, 2).astype(np.float32))
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.04):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            q = order_quad(ap.reshape(4, 2))
            union = quad_area(a) + quad_area(b) - _intersection_area(a, b)
            return q, float(np.clip(union / max(quad_area(q), 1e-6), 0, 1))
    return None


def merge_pieces(scene: np.ndarray, dets: List[Detection], cfg, model, ctx=None) -> List[Detection]:
    """P4. Two ways a document comes out in pieces, both repaired here:
    (a) two ACCEPTED detections that lie on one plane (touching or overlapping, sides parallel)
        and whose union is close to one quadrilateral (a notice detected as top half + bottom
        half): the union is proposed, judged by the same cascade (features + stage 2), and
        replaces the pieces if accepted;
    (b) a REJECTED detection that contains an accepted one, is a clean quad, scored at least
        merge.container_min_score, and has a stronger outline in the image (ring contrast) than
        the piece: it is the whole card of which only a part was accepted, and replaces it.
    (c) an accepted detection that is a poor quad (it mostly encloses empty space: a wedge built
        from an edge chain) lying largely on a clean accepted document is dropped. A page partly
        covered by another still fills its own quad, and a receipt lying on a page fills its quad
        completely, so neither is affected (measured on real photos: wedges fit 0.02-0.27, pieces 0.72).
    """
    from .features import FEATURE_NAMES as _FN
    mc = cfg.cascade.merge
    ring_i = _FN.index("ring_contrast")
    # (c) spurious pieces on a clean document
    clean = [d for d in dets if d.accepted and d.quad_fit >= float(mc.clean_min_fit)]
    for d in [d for d in dets if d.accepted and d.quad_fit < float(mc.piece_max_fit)]:
        ad = max(quad_area(d.quad), 1e-6)
        for k in clean:
            if k is d or quad_area(k.quad) <= 0:
                continue
            inside = _intersection_area(d.quad, k.quad) / ad
            if (d.quad_fit < float(mc.wedge_max_fit) and inside >= float(mc.wedge_min_inside)) or \
                    inside >= float(mc.piece_min_inside):
                d.accepted = False
                break
    acc = [d for d in dets if d.accepted]
    # (b) containers that were rejected
    for d in list(acc):
        if _map_trusted(d.source, d.quad_fit, d.features, cfg):
            continue  # P8: the map has this page whole; a larger outline around it is not "the rest of it"
        best = None
        for c in dets:
            if c.accepted or c is d or c.features is None or d.features is None:
                continue
            ad, ac = quad_area(d.quad), quad_area(c.quad)
            if not (float(mc.container_area_ratio[0]) * ad <= ac <= float(mc.container_area_ratio[1]) * ad):
                continue
            if _intersection_area(d.quad, c.quad) < float(mc.container_min_contain) * ad:
                continue
            if c.quad_fit < float(mc.container_min_fit) or c.score < float(mc.container_min_score):
                continue
            if c.features[ring_i] < d.features[ring_i] + float(mc.container_ring_margin):
                continue
            if hasattr(c, "_fit") and hasattr(d, "_fit") and c._fit < d._fit:
                continue  # (with fit quality) the container must be predicted to fit at least as well
            if any(k is not d and k.accepted and is_duplicate(c.quad, k.quad, cfg) for k in dets):
                continue
            if best is None or c.score > best.score:
                best = c
        if best is not None:
            d.accepted, best.accepted = False, True
            best.decided_by = "ml"
    # (a) unions of accepted pieces
    acc = [d for d in dets if d.accepted]
    props = []
    for i in range(len(acc)):
        for j in range(i + 1, len(acc)):
            a, b = acc[i], acc[j]
            size = np.sqrt(max(quad_area(a.quad), quad_area(b.quad)))
            if _gap(a.quad, b.quad) > float(mc.max_gap_frac) * size:
                continue
            if _angle_diff90(_dominant_angle(a.quad), _dominant_angle(b.quad)) > float(mc.max_angle_deg):
                continue
            if is_duplicate(a.quad, b.quad, cfg):
                continue
            if _map_trusted(a.source, a.quad_fit, a.features, cfg) and _map_trusted(b.source, b.quad_fit, b.features, cfg):
                continue  # P8: two pages the map is sure of are two pages (it found the border between them)
            u = _union_quad(a.quad, b.quad)
            if u is None or u[1] < float(mc.min_union_fit):
                continue
            props.append((a, b, u[0], u[1]))
    if not props:
        return _renumber(dets)
    cands = [Candidate(cand_id=k, quad=q, contour=None, source="contour", area=quad_area(q), quad_fit=fit)
             for k, (_, _, q, fit) in enumerate(props)]
    ctx = ctx if ctx is not None else (scene_context(scene, cfg) if len(feature_names(cfg)) > len(FEATURE_NAMES) else None)
    feats = np.stack([extract_features(scene, cd, cfg, ctx) for cd in cands])
    p = classifier.predict_proba_batch(model, feats)
    used = set()
    for (a, b, q, fit), cd, f, pk in sorted(zip(props, cands, feats, p), key=lambda t: -t[3]):
        if id(a) in used or id(b) in used or heuristic_stage(f, cd, cfg) is not None:
            continue
        if pk < max(float(cfg.cascade.final_accept_thresh), min(a.score, b.score) - float(mc.score_margin)):
            continue
        a.accepted = b.accepted = False
        used.update((id(a), id(b)))
        dets.append(Detection(det_id=-1, quad=q.astype(np.float32), score=float(pk), accepted=True, decided_by="ml",
                              source="contour", contour=None, quad_fit=fit, features=f.copy()))
    return _renumber(dets)


def swap_poor_outlines(dets: List[Detection], cfg) -> List[Detection]:
    """An accepted outline that fits its quad poorly (quad_fit < poor_fit) is replaced by a clean
    candidate (quad_fit >= clean_fit) at the same place (IoU >= min_iou) that the classifier also
    trusts (score >= min_score): same document, better corners. Measured on the tuning sets
    (synth val, val_hard, MIDV dev, wikimedia24): with min_score 0.95 the clean outline matched the
    label better 18 times, worse 8 times, turned 2 misses into hits and no hit into a miss."""
    sc = cfg.cascade.outline_swap
    for d in [d for d in dets if d.accepted and d.quad_fit < float(sc.poor_fit)]:
        alts = [k for k in dets if k is not d and not k.accepted and k.decided_by != "heuristic"
                and k.quad_fit >= float(sc.clean_fit) and k.score >= float(sc.min_score)
                and quad_iou(k.quad, d.quad) >= float(sc.min_iou)]
        # the replacement must not duplicate another accepted document
        alts = [k for k in alts if not any(o is not d and o.accepted and is_duplicate(k.quad, o.quad, cfg) for o in dets)]
        if alts:
            k = max(alts, key=lambda k: k.score)
            d.accepted, k.accepted = False, True
    return _renumber(dets)


def _renumber(dets: List[Detection]) -> List[Detection]:
    dets.sort(key=lambda d: (not d.accepted, -quad_area(d.quad)))
    for i, d in enumerate(dets):
        d.det_id = i
    return dets


def run_cascade(scene: np.ndarray, cands: Sequence[Candidate], cfg, model="auto") -> List[Detection]:
    """Features + decisions for every candidate. `model="auto"` loads (and caches) the model
    from cfg.cascade.ml.model_path; pass a model dict or None to override."""
    if not cands:
        return []
    if model == "auto":
        model = classifier.get_model(cfg) if cfg.cascade.mode != "heuristic_only" else None
    ctx = scene_context(scene, cfg) if len(feature_names(cfg)) > len(FEATURE_NAMES) else None
    feats = np.stack([extract_features(scene, cd, cfg, ctx) for cd in cands])
    dl_fn = None
    if cfg.cascade.mode == "full" and cfg.cascade.dl.enabled:
        head = dl_tiebreak.get_head(cfg)
        if head is not None:
            size = int(cfg.cascade.dl.input_size)

            def dl_fn(idx, p_ml):
                thumbs = [dl_tiebreak.square_thumbnail(scene, cands[i].quad, size) for i in idx]
                return head.predict_proba(thumbs, cfg, p_ml)
    fit = None
    qc = getattr(cfg.cascade, "quality", None)
    if qc is not None and bool(qc.enabled):
        qm = _quality_model(cfg)
        if qm is not None:
            fit = qm["model"].predict(np.asarray(feats, np.float32)[:, :len(qm["feature_names"])])
    dets = decide(cands, feats, cfg, model, dl_fn, fit)
    mc = getattr(cfg.cascade, "merge", None)
    if mc is not None and bool(mc.enabled) and model is not None and sum(d.accepted for d in dets) >= 1:
        dets = merge_pieces(scene, dets, cfg, model, ctx)
    sw = getattr(cfg.cascade, "outline_swap", None)
    if sw is not None and bool(sw.enabled) and model is not None:
        dets = swap_poor_outlines(dets, cfg)
    if cfg.detect.refine.enabled and any(d.accepted for d in dets):
        # corners of ACCEPTED pages snap to the full-res edges (they come from a downscaled copy);
        # split proposals keep B's geometry: their cut side is not an image edge
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY) if scene.ndim == 3 else scene
        scale = min(1.0, float(cfg.detect.max_side) / max(gray.shape[:2]))
        for d in dets:
            if d.accepted and d.source != "overlap_resolved":
                d.quad = order_quad(refine_quad(gray, d.quad, cfg, scale))
    return dets
