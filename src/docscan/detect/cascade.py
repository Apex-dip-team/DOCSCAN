"""
docscan.detect.cascade -- Member A. Rejection cascade orchestration (PLAN A4).

    run_cascade(scene, cands, cfg, model="auto") -> List[Detection]   # features + decide
    decide(cands, feats, cfg, model)             -> List[Detection]   # no image needed

Stage 1 heuristics (reject-only) -> stage 2 classical ML (accept / reject / ambiguous) ->
ambiguous candidates decided by p_ml >= final_accept_thresh (stage 3, the DL tie-breaker, is a
stretch goal and not implemented yet). Then (v1.1) duplicate ACCEPTED detections are
suppressed, and det_ids are assigned after sorting by (accepted desc, area desc).
Stateless: B's overlap stage calls this again on split proposals.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import cv2
import numpy as np

from ..geometry import quad_area, quad_iou
from ..types import Candidate, Detection
from . import classifier
from .features import FEATURE_NAMES, extract_features
from .heuristics import heuristic_stage

log = logging.getLogger("docscan.detect.cascade")

MODES = ("full", "heuristic_only", "heuristic_ml")
_dl_warned = False


def is_duplicate(a: np.ndarray, b: np.ndarray, cfg) -> bool:
    """IoU above cascade.dedup_iou, or intersection / smaller area above cascade.dedup_containment."""
    if quad_iou(a, b) > float(cfg.cascade.dedup_iou):
        return True
    small = min(quad_area(a), quad_area(b))
    if small <= 1e-6:
        return False
    inter, _ = cv2.intersectConvexConvex(np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32))
    return float(inter) / small > float(cfg.cascade.dedup_containment)


def decide(cands: Sequence[Candidate], feats: np.ndarray, cfg, model: Optional[dict]) -> List[Detection]:
    """Cascade decisions for candidates whose feature rows are given (no image needed, so the
    trainer can replay the cascade on cached features). `model` None -> heuristic stage only."""
    global _dl_warned
    c = cfg.cascade
    mode = c.mode if c.mode in MODES else "full"
    if mode != c.mode:
        log.warning("unknown cascade.mode %r: using 'full'", c.mode)
    feats = np.asarray(feats, np.float32).reshape(len(cands), len(FEATURE_NAMES))
    use_ml = mode != "heuristic_only" and model is not None
    if mode == "full" and c.dl.enabled and not _dl_warned:
        log.warning("cascade.dl.enabled but the DL tie-breaker is not implemented: ambiguous -> p_ml")
        _dl_warned = True

    reasons = [heuristic_stage(f, cd, cfg) for f, cd in zip(feats, cands)]
    survivors = [i for i, r in enumerate(reasons) if r is None]
    p = np.zeros(len(cands))
    if use_ml and survivors:
        p[survivors] = classifier.predict_proba_batch(model, feats[survivors])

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
            else:  # ambiguous: stage 3 would decide here (stretch); fall back to the ML score
                accepted = score >= c.final_accept_thresh
        dets.append(Detection(det_id=-1, quad=np.asarray(cd.quad, np.float32).reshape(4, 2),
                              score=float(np.clip(score, 0.0, 1.0)), accepted=bool(accepted),
                              decided_by=by, source=cd.source, contour=cd.contour,
                              quad_fit=float(np.clip(cd.quad_fit, 0.0, 1.0)), features=f.copy()))

    # (v1.1) no two accepted detections may be duplicates: keep the higher score (then the
    # better outline, then the larger area); the loser is rejected with decided_by unchanged.
    # Measured on val: "larger wins" is worse (rejection recall 0.83 -> 0.74), because among
    # near-identical duplicates the larger outline is usually not the best-fitting one.
    acc = sorted((d for d in dets if d.accepted), key=lambda d: (-d.score, -d.quad_fit, -quad_area(d.quad)))
    kept: List[Detection] = []
    for d in acc:
        if any(is_duplicate(d.quad, k.quad, cfg) for k in kept):
            d.accepted = False
        else:
            kept.append(d)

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
    return decide(cands, feats, cfg, model)
