"""
Member B owns this file (v1.1: moved from A to B, see PLAN B0).
Detection + rejection-cascade metrics. Member A imports it (read-only) for tuning/training.

PUBLIC CONTRACT:
    evaluate_scene(dets_all, ann, cfg)  -> dict       # per-scene raw counts (see PLAN B0)
    aggregate(per_scene: List[dict])    -> dict       # final metrics, keys fixed in PLAN B0
    candidate_labels(quads, ann, cfg, duplicates="ignore") -> List[int]
        # 1 / 0 / -1 (ignored) per quad. ONE definition shared by the rejection metrics
        # (duplicates="ignore") and A's train_cascade (duplicates="positive"), so training
        # labels and evaluation labels can never drift apart.

Conventions (identical to A's train_cascade.evaluate_rows, so both report the same numbers):
ratios use max(denominator, 1), so an empty count gives 0.0 (never NaN); mean errors over zero
matches are 0.0 (read them together with tp); by_stage counts only labelled candidates.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..geometry import best_cyclic_alignment, match_quads, quad_edge_angles_deg, quad_iou
from ..types import DECIDERS, TIERS, Detection, SceneAnnotation

_DET_KEYS = ("tp", "fp", "fn")


def _required_optional(ann: SceneAnnotation, cfg):
    """GT documents split by visibility: required ones count as FN when missed."""
    min_vis = float(cfg.eval.min_visible_fraction)
    docs = [o for o in ann.objects if o.kind == "document"]
    return [o for o in docs if o.visible_fraction >= min_vis], [o for o in docs if o.visible_fraction < min_vis]


def candidate_labels(quads: Sequence[np.ndarray], ann: SceneAnnotation, cfg,
                     duplicates: str = "ignore") -> List[int]:
    """Label every candidate quad: 1 = document, 0 = not a document, -1 = ignored.

    Each quad is assigned to the GT document it overlaps most. Below cfg.eval.iou_thresh -> 0.
    Assigned to an optional document (visible_fraction < cfg.eval.min_visible_fraction) -> -1.
    Assigned to a required document -> 1 for the best quad of that document; the others are
    duplicates: -1 with duplicates="ignore" (rejection metrics), 1 with "positive" (training).
    """
    if duplicates not in ("ignore", "positive"):
        raise ValueError(f"duplicates must be 'ignore' or 'positive', got {duplicates!r}")
    thr, min_vis = float(cfg.eval.iou_thresh), float(cfg.eval.min_visible_fraction)
    docs = [o for o in ann.objects if o.kind == "document"]
    labels = [0] * len(quads)
    if not docs or not len(quads):
        return labels
    iou = np.array([[quad_iou(q, o.quad) for o in docs] for q in quads])
    best_doc = iou.argmax(axis=1)
    owner: Dict[int, List[int]] = {}
    for i in range(len(quads)):
        j = int(best_doc[i])
        if iou[i, j] < thr:
            continue
        if docs[j].visible_fraction < min_vis:
            labels[i] = -1  # optional document: neither right nor wrong
        else:
            owner.setdefault(j, []).append(i)
    for j, idx in owner.items():
        best = max(idx, key=lambda i: iou[i, j])  # ties: the first candidate wins
        for i in idx:
            labels[i] = 1 if (i == best or duplicates == "positive") else -1
    return labels


def _corner_and_angle_err(pred: np.ndarray, gt: np.ndarray):
    """Mean corner distance / mean GT diagonal, and mean |edge direction difference| in degrees,
    after cyclic alignment (predictions and GT use different corner orders)."""
    gt = np.asarray(gt, np.float32).reshape(4, 2)
    aligned, mean_d = best_cyclic_alignment(pred, gt)
    diag = 0.5 * (np.linalg.norm(gt[2] - gt[0]) + np.linalg.norm(gt[3] - gt[1]))
    diff = quad_edge_angles_deg(aligned) - quad_edge_angles_deg(gt)
    diff = (diff + 180.0) % 360.0 - 180.0  # wrap to [-180, 180)
    return float(mean_d / max(diag, 1e-9)), float(np.mean(np.abs(diff)))


def evaluate_scene(dets_all: Sequence[Detection], ann: SceneAnnotation, cfg) -> dict:
    """Raw per-scene counts (see PLAN B0). `dets_all` = every candidate, accepted or not."""
    thr = float(cfg.eval.iou_thresh)
    required, optional = _required_optional(ann, cfg)
    accepted = [d for d in dets_all if d.accepted]

    pairs = match_quads([d.quad for d in accepted], [o.quad for o in required], iou_thresh=thr)
    matched_pred = {i for i, _, _ in pairs}
    matches = []
    for i, j, iou in pairs:
        corner, angle = _corner_and_angle_err(accepted[i].quad, required[j].quad)
        matches.append({"det_id": int(accepted[i].det_id), "obj_id": int(required[j].obj_id),
                        "iou": float(iou), "corner_err_norm": corner, "edge_angle_err_deg": angle})
    # an unmatched prediction on an optional (barely visible) document is neither TP nor FP
    excused = sum(1 for i, d in enumerate(accepted) if i not in matched_pred
                  and any(quad_iou(d.quad, o.quad) >= thr for o in optional))
    tp = len(pairs)
    fp = len(accepted) - tp - excused

    labels = candidate_labels([d.quad for d in dets_all], ann, cfg, duplicates="ignore")
    cand_hit = sum(1 for o in required if any(quad_iou(d.quad, o.quad) >= thr for d in dets_all))
    return {"scene_id": ann.scene_id, "tier": ann.tier, "n_gt_required": len(required),
            "n_pred": len(accepted), "tp": tp, "fp": fp, "fn": len(required) - tp,
            "matches": matches, "n_candidates": len(dets_all), "cand_hit": cand_hit,
            "cand_rows": [{"det_id": int(d.det_id), "label": int(y), "accepted": bool(d.accepted),
                           "decided_by": d.decided_by} for d, y in zip(dets_all, labels)]}


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-9))}


def _detection_block(scenes: List[dict]) -> dict:
    c = {k: int(sum(s[k] for s in scenes)) for k in _DET_KEYS}
    m = [x for s in scenes for x in s["matches"]]
    n = len(scenes)
    return {**_prf(c["tp"], c["fp"], c["fn"]), **c,
            "exact_count_acc": float(sum(s["n_pred"] == s["n_gt_required"] for s in scenes) / max(n, 1)),
            "mean_count_abs_err": float(sum(abs(s["n_pred"] - s["n_gt_required"]) for s in scenes) / max(n, 1)),
            "mean_corner_err_norm": float(np.mean([x["corner_err_norm"] for x in m])) if m else 0.0,
            "mean_edge_angle_err_deg": float(np.mean([x["edge_angle_err_deg"] for x in m])) if m else 0.0}


def aggregate(per_scene: List[dict]) -> dict:
    """Exact totals from evaluate_scene dicts. Works on any subset, including the resampled
    (with repetition) lists the benchmark uses for bootstrap confidence intervals."""
    per_scene = list(per_scene)
    rej = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    stage = {k: [0, 0] for k in DECIDERS}
    for s in per_scene:
        for row in s["cand_rows"]:
            y = row["label"]
            if y < 0:
                continue  # optional document or duplicate: ignored
            key = ("tp" if y else "fp") if row["accepted"] else ("fn" if y else "tn")
            rej[key] += 1
            st = stage.setdefault(row["decided_by"], [0, 0])
            st[0] += 1
            st[1] += int(row["accepted"] == bool(y))
    n_req = sum(s["n_gt_required"] for s in per_scene)
    return {"n_scenes": len(per_scene),
            "detection": _detection_block(per_scene),
            "candidate_recall": float(sum(s["cand_hit"] for s in per_scene) / max(n_req, 1)),
            "rejection": {**_prf(rej["tp"], rej["fp"], rej["fn"]), **rej,
                          "by_stage": {k: {"n": n, "acc": float(a / max(n, 1))} for k, (n, a) in stage.items()}},
            # every tier is always present (n_scenes 0 if absent) so report code needs no key checks
            "by_tier": {t: {"n_scenes": len(sub), "detection": _detection_block(sub)}
                        for t in TIERS for sub in [[s for s in per_scene if s["tier"] == t]]}}
