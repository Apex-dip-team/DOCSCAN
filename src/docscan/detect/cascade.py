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
from . import classifier, dl_tiebreak
from .features import FEATURE_NAMES, extract_features
from .candidates import refine_quad
from .heuristics import heuristic_stage

log = logging.getLogger("docscan.detect.cascade")

MODES = ("full", "heuristic_only", "heuristic_ml")


def is_duplicate(a: np.ndarray, b: np.ndarray, cfg) -> bool:
    """IoU above cascade.dedup_iou, or intersection / smaller area above cascade.dedup_containment."""
    if quad_iou(a, b) > float(cfg.cascade.dedup_iou):
        return True
    small = min(quad_area(a), quad_area(b))
    if small <= 1e-6:
        return False
    inter, _ = cv2.intersectConvexConvex(np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32))
    return float(inter) / small > float(cfg.cascade.dedup_containment)


def _is_piece_of(piece: Detection, container: Detection, cfg) -> bool:
    """`piece` lies inside the larger `container` (intersection / area(piece) above
    dedup_containment) without being a near-copy of it (IoU <= dedup_iou), and the container is a
    clean quadrilateral (fitting at least as well as the piece) that scores about as high."""
    c = cfg.cascade
    if container.quad_fit < max(float(c.dedup_container_min_fit), piece.quad_fit) or             container.score < piece.score - float(c.dedup_container_score_margin):
        return False
    small, big = piece.quad, container.quad
    a_s, a_b = quad_area(small), quad_area(big)
    if a_s <= 1e-6 or a_b <= a_s or quad_iou(small, big) > float(cfg.cascade.dedup_iou):
        return False
    inter, _ = cv2.intersectConvexConvex(np.ascontiguousarray(small, np.float32), np.ascontiguousarray(big, np.float32))
    return float(inter) / a_s > float(cfg.cascade.dedup_containment)


def decide(cands: Sequence[Candidate], feats: np.ndarray, cfg, model: Optional[dict],
           dl_fn: Optional[Callable[[List[int], np.ndarray], np.ndarray]] = None) -> List[Detection]:
    """Cascade decisions for candidates whose feature rows are given (no image needed, so the
    trainer can replay the cascade on cached features). `model` None -> heuristic stage only.
    `dl_fn(indices, p_ml)` -> P(document) for the ambiguous candidates (stage 3), or None."""
    c = cfg.cascade
    mode = c.mode if c.mode in MODES else "full"
    if mode != c.mode:
        log.warning("unknown cascade.mode %r: using 'full'", c.mode)
    feats = np.asarray(feats, np.float32).reshape(len(cands), len(FEATURE_NAMES))
    use_ml = mode != "heuristic_only" and model is not None

    reasons = [heuristic_stage(f, cd, cfg) for f, cd in zip(feats, cands)]
    survivors = [i for i, r in enumerate(reasons) if r is None]
    p = np.zeros(len(cands))
    if use_ml and survivors:
        p[survivors] = classifier.predict_proba_batch(model, feats[survivors])
    ambiguous = [i for i in survivors if c.ml.reject_lo < p[i] < c.ml.accept_hi] if use_ml else []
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
            if score >= c.ml.accept_hi:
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
    acc = sorted((d for d in dets if d.accepted), key=lambda d: (-d.score, -d.quad_fit, -quad_area(d.quad)))
    keep_container = bool(getattr(c, "dedup_keep_container", False))
    kept: List[Detection] = []
    for d in acc:
        dups = [k for k in kept if is_duplicate(d.quad, k.quad, cfg)]
        if not dups:
            kept.append(d)
        elif keep_container and all(_is_piece_of(k, d, cfg) for k in dups):
            for k in dups:
                k.accepted = False
            # by identity: Detection's dataclass __eq__ compares numpy arrays and would raise
            kept = [x for x in kept if not any(x is k for k in dups)]
            kept.append(d)
        else:
            d.accepted = False

    dets.sort(key=lambda d: (not d.accepted, -quad_area(d.quad)))
    for i, d in enumerate(dets):
        d.det_id = i  # local to this call (the overlap stage renumbers its own)
    return dets


def run_cascade(scene: np.ndarray, cands: Sequence[Candidate], cfg, model="auto") -> List[Detection]:
    """Features + decisions for every candidate. `model="auto"` loads (and caches) the model
    from cfg.cascade.ml.model_path; pass a model dict or None to override."""
    if not cands:
        return []
    if model == "auto":
        model = classifier.get_model(cfg) if cfg.cascade.mode != "heuristic_only" else None
    feats = np.stack([extract_features(scene, cd, cfg) for cd in cands])
    dl_fn = None
    if cfg.cascade.mode == "full" and cfg.cascade.dl.enabled:
        head = dl_tiebreak.get_head(cfg)
        if head is not None:
            size = int(cfg.cascade.dl.input_size)

            def dl_fn(idx, p_ml):
                thumbs = [dl_tiebreak.square_thumbnail(scene, cands[i].quad, size) for i in idx]
                return head.predict_proba(thumbs, cfg, p_ml)
    dets = decide(cands, feats, cfg, model, dl_fn)
    if cfg.detect.refine.enabled and any(d.accepted for d in dets):
        # corners of ACCEPTED pages snap to the full-res edges (they come from a downscaled copy);
        # split proposals keep B's geometry: their cut side is not an image edge
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY) if scene.ndim == 3 else scene
        scale = min(1.0, float(cfg.detect.max_side) / max(gray.shape[:2]))
        for d in dets:
            if d.accepted and d.source != "overlap_resolved":
                d.quad = order_quad(refine_quad(gray, d.quad, cfg, scale))
    return dets
