"""
docscan.detect.train_cascade -- Member A. Train stage 2 of the rejection cascade (PLAN A4).

    python -m docscan.detect.train_cascade --train data/synth/train --val data/synth/val \
        --out models/cascade_ml.joblib [--workers 4]

Per scene: find_candidates -> extract_features -> labels from candidate_labels (B0; a local
stand-in that follows the same rule is used until B0 is implemented). Candidate features are
cached per split (data/cache/), so retraining is fast. RandomForest, RBF-SVM and gradient
boosting are trained on
the candidates that pass the heuristic stage; the full cascade (heuristics + ML + dedup) is
replayed on val and the model with the better rejection F1 is saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import load_config, resolve_path
from ..geometry import quad_area, quad_iou
from ..io_utils import read_image, read_json, write_json
from ..types import Candidate, SceneAnnotation
from . import classifier
from .candidates import find_candidates
from .cascade import decide
from .features import FEATURE_NAMES, extract_features, feature_names, scene_context
from .heuristics import heuristic_stage

log = logging.getLogger("docscan.detect.train_cascade")

_SOURCES = ("contour", "hough", "overlap_resolved", "map")  # append only: cached rows store the index


# ----------------------------------------------------------------------------
# labels (B0's rule)
# ----------------------------------------------------------------------------
def _labels_standin(quads, ann: SceneAnnotation, cfg, duplicates: str = "ignore") -> List[int]:
    """Local copy of PLAN B0 `candidate_labels` until Member B implements it.
    1 = IoU >= thresh with a required GT document and the best candidate for it; -1 (ignored) =
    matches an optional document, or a non-best duplicate of a required one (1 instead when
    duplicates="positive"); 0 = everything else."""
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
        best = max(idx, key=lambda i: iou[i, j])
        for i in idx:
            labels[i] = 1 if (i == best or duplicates == "positive") else -1
    return labels


def candidate_labels(quads, ann: SceneAnnotation, cfg, duplicates: str = "ignore") -> List[int]:
    """B0's `candidate_labels` when available, else the identical local rule."""
    try:
        from ..eval.detection_metrics import candidate_labels as b0
        return [int(v) for v in b0(quads, ann, cfg, duplicates=duplicates)]
    except NotImplementedError:
        return _labels_standin(quads, ann, cfg, duplicates)


# ----------------------------------------------------------------------------
# per-split candidate dataset (cached)
# ----------------------------------------------------------------------------
def _scene_rows(json_path: str, cfg) -> dict:
    from ..data.annotations import load_annotation
    ann = load_annotation(json_path)
    img = read_image(ann.image_path)
    cands = find_candidates(img, cfg)
    quads = [c.quad for c in cands]
    names = feature_names(cfg)
    ctx = scene_context(img, cfg) if cands and len(names) > len(FEATURE_NAMES) else None
    feats = np.stack([extract_features(img, c, cfg, ctx) for c in cands]) if cands else np.zeros((0, len(names)), np.float32)
    return {
        "scene_id": ann.scene_id, "tier": ann.tier,
        "feats": feats.astype(np.float32),
        "quads": np.asarray(quads, np.float32).reshape(-1, 4, 2),
        "quad_fit": np.asarray([c.quad_fit for c in cands], np.float32),
        "source": np.asarray([_SOURCES.index(c.source) for c in cands], np.int8),
        "y_pos": np.asarray(candidate_labels(quads, ann, cfg, "positive"), np.int8),
        "y_ign": np.asarray(candidate_labels(quads, ann, cfg, "ignore"), np.int8),
    }


_WCFG = {}


def _init(cfg) -> None:
    logging.basicConfig(level=logging.WARNING)
    # one thread per worker process: N workers x (torch / OpenCV / BLAS threads each) oversubscribes
    # the CPU (measured: load average 200 on 16 cores, 1 scene/s) once the learned map runs per scene
    from ..eval.dibco_experiment import _init_worker
    _init_worker()
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    _WCFG["cfg"] = cfg


def _work(json_path: str) -> dict:
    return _scene_rows(json_path, _WCFG["cfg"])


def _cache_key(split_root: Path, cfg, n: int) -> str:
    man = split_root / "manifest.json"
    parts = {"detect": cfg.detect.to_dict(), "features": cfg.cascade.features.to_dict(),
             "names": feature_names(cfg), "eval": cfg.eval.to_dict(), "n": n,
             "manifest": read_json(man) if man.exists() else None}
    learned = getattr(cfg.detect, "learned", None)
    if learned is not None and bool(learned.enabled):
        # the candidates depend on the learned map's weights, not only on the config
        mp = resolve_path(learned.model_path)
        parts["learned_model"] = hashlib.sha1(mp.read_bytes()).hexdigest() if mp.exists() else None
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def build_dataset(split_root, cfg, workers: int = 1, cache_dir=None, n: Optional[int] = None) -> List[dict]:
    """Candidate rows for every scene of a split (list of per-scene dicts), cached on disk.
    `split_root` may be a list of split roots (P2: the original split + an extra hard-case split);
    the rows are concatenated, each root cached on its own."""
    if isinstance(split_root, (list, tuple)):
        return [r for root in split_root for r in build_dataset(root, cfg, workers, cache_dir, n)]
    return [{**r, "root": str(split_root)} for r in _build_dataset(Path(split_root), cfg, workers, cache_dir, n)]


def _build_dataset(split_root: Path, cfg, workers: int, cache_dir, n: Optional[int]) -> List[dict]:
    from ..data.annotations import list_annotations
    split_root = Path(split_root)
    paths = [str(p) for p in list_annotations(split_root)][: n or None]
    if not paths:
        raise FileNotFoundError(f"no annotations under {split_root}")
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"cands_{split_root.name}_{_cache_key(split_root, cfg, len(paths))}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=True) as z:
                return list(z["rows"])
    from tqdm import tqdm
    t0 = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(cfg,)) as ex:
            rows = list(tqdm(ex.map(_work, paths, chunksize=4), total=len(paths), desc=f"cands {split_root.name}"))
    else:
        rows = [_scene_rows(p, cfg) for p in tqdm(paths, desc=f"cands {split_root.name}")]
    log.info("%s: %d scenes in %.0f s", split_root.name, len(rows), time.perf_counter() - t0)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, rows=np.array(rows, dtype=object))
    return rows


# ----------------------------------------------------------------------------
# evaluation: replay the whole cascade on cached rows
# ----------------------------------------------------------------------------
def _cands(row: dict) -> List[Candidate]:
    return [Candidate(cand_id=i, quad=q, contour=None, source=_SOURCES[int(s)], area=quad_area(q), quad_fit=float(f))
            for i, (q, s, f) in enumerate(zip(row["quads"], row["source"], row["quad_fit"]))]


def evaluate_rows(rows: List[dict], cfg, model: Optional[dict], mode: str, dl_for_row=None) -> dict:
    """Rejection P/R over all candidates (labels duplicates="ignore", -1 skipped; positive
    prediction = accepted), per stage and per tier. Mirrors PLAN B0's rejection metric.
    `dl_for_row(row_index)` -> stage-3 dl_fn for that scene (mode "full" with dl enabled)."""
    old, old_dl = cfg.cascade.mode, cfg.cascade.dl.enabled
    cfg.cascade.mode = mode
    cfg.cascade.dl.enabled = dl_for_row is not None
    try:
        tot = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        tiers: Dict[str, Dict[str, int]] = {}
        stage = {"heuristic": [0, 0], "ml": [0, 0], "dl": [0, 0]}
        for ri, row in enumerate(rows):
            if len(row["quads"]) == 0:
                continue
            cands = _cands(row)
            dets = decide(cands, row["feats"], cfg, model, dl_for_row(ri) if dl_for_row else None)
            # decide() reorders: map back through the quad (exact copies)
            order = {tuple(np.round(c.quad.ravel(), 3)): i for i, c in enumerate(cands)}
            t = tiers.setdefault(row["tier"], {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
            for d in dets:
                y = int(row["y_ign"][order[tuple(np.round(d.quad.ravel(), 3))]])
                if y < 0:
                    continue
                key = ("tp" if y else "fp") if d.accepted else ("fn" if y else "tn")
                tot[key] += 1
                t[key] += 1
                stage[d.decided_by][0] += 1
                stage[d.decided_by][1] += int(d.accepted == bool(y))
    finally:
        cfg.cascade.mode, cfg.cascade.dl.enabled = old, old_dl

    def prf(c):
        p = c["tp"] / max(c["tp"] + c["fp"], 1)
        r = c["tp"] / max(c["tp"] + c["fn"], 1)
        return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), **c}

    return {"rejection": prf(tot), "by_tier": {k: prf(v) for k, v in sorted(tiers.items())},
            "by_stage": {k: {"n": n, "acc": a / max(n, 1)} for k, (n, a) in stage.items()}}


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def _train_xy(rows: List[dict], cfg, with_index: bool = False):
    """Stage-2 training set: candidates that survive the heuristics, labels != -1.
    with_index: also return (row_index, candidate_index) per sample."""
    X, y, idx = [], [], []
    for ri, row in enumerate(rows):
        for ci, (f, c, lab) in enumerate(zip(row["feats"], _cands(row), row["y_pos"])):
            if lab >= 0 and heuristic_stage(f, c, cfg) is None:
                X.append(f)
                y.append(int(lab))
                idx.append((ri, ci))
    X, y = np.asarray(X, np.float32), np.asarray(y, np.int64)
    return (X, y, np.asarray(idx, np.int64).reshape(-1, 2)) if with_index else (X, y)


def _fit(kind: str, X: np.ndarray, y: np.ndarray, cfg):
    tr = cfg.cascade.ml.train
    seed = int(cfg.seed)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        p = tr.rf
        est = RandomForestClassifier(n_estimators=int(p.n_estimators), max_depth=int(p.max_depth),
                                     min_samples_leaf=int(p.min_samples_leaf), class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed)
        return est.fit(X, y)
    if kind == "svm":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        p = tr.svm
        if len(y) > int(p.max_samples):  # stratified subsample: RBF SVC training is O(n^2)
            rng = np.random.default_rng(seed)
            keep = []
            for cls in (0, 1):
                idx = np.where(y == cls)[0]
                k = int(round(int(p.max_samples) * len(idx) / len(y)))
                keep.append(rng.choice(idx, size=max(1, min(k, len(idx))), replace=False))
            keep = np.sort(np.concatenate(keep))
            X, y = X[keep], y[keep]
        # sigmoid (Platt) calibration gives P(document); SVC(probability=True) is deprecated in sklearn 1.9
        svc = SVC(C=float(p.C), gamma=p.gamma, class_weight="balanced", random_state=seed)
        est = make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False))
        return est.fit(X, y)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        p = tr.hgb
        est = HistGradientBoostingClassifier(learning_rate=float(p.learning_rate), max_iter=int(p.max_iter),
                                             max_leaf_nodes=int(p.max_leaf_nodes), class_weight="balanced",
                                             random_state=seed)
        return est.fit(X, y)
    raise ValueError(f"unknown model kind {kind!r}")


def _fmt(name: str, m: dict) -> str:
    r = m["rejection"]
    return (f"{name:16s} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}   "
            f"tp {r['tp']} fp {r['fp']} fn {r['fn']} tn {r['tn']}")


def ignore_subtypes(rows: List[dict], subtypes, min_overlap: float = 0.3) -> int:
    """Mark candidates lying on distractors of the given subtypes as 'ignored' (-1) in the training
    labels, so they are neither negatives nor positives. Used to drop a hard-negative kind that
    looks too much like real paper to the features (P2: glossy 'plastic' surfaces taught the model to
    distrust large bright receipts on real photos). Returns how many candidates were changed."""
    from ..data.annotations import load_annotation
    subtypes = set(subtypes)
    n = 0
    for r in rows:
        ann = load_annotation(Path(r["root"]) / "annotations" / f"{r['scene_id']}.json")
        bad = [o.quad for o in ann.objects if o.kind == "distractor" and o.subtype in subtypes]
        if not bad:
            continue
        y = r["y_pos"].copy()
        for i, q in enumerate(r["quads"]):
            if y[i] == 0 and any(quad_iou(q, b) > min_overlap for b in bad):
                y[i] = -1
                n += 1
        r["y_pos"] = y
    return n


def train(train_root, val_root, out, cfg, workers: int = 1, cache_dir=None, n_train: Optional[int] = None,
          ignore=None) -> dict:
    """Train both model kinds, replay the cascade on val, save the better one. Returns the report."""
    tr_rows = build_dataset(train_root, cfg, workers, cache_dir, n_train)
    if ignore:
        log.info("ignoring %d candidates on %s distractors", ignore_subtypes(tr_rows, ignore), ",".join(ignore))
    va_rows = build_dataset(val_root, cfg, workers, cache_dir)
    X, y = _train_xy(tr_rows, cfg)
    if len(np.unique(y)) < 2:
        raise RuntimeError("training set needs both classes")
    log.info("train: %d stage-2 samples (%d documents) from %d scenes", len(y), int(y.sum()), len(tr_rows))

    report = {"n_train_scenes": len(tr_rows), "n_val_scenes": len(va_rows), "n_train_samples": int(len(y)),
              "n_train_pos": int(y.sum()), "val": {}}
    report["val"]["heuristic_only"] = evaluate_rows(va_rows, cfg, None, "heuristic_only")
    print(_fmt("heuristic_only", report["val"]["heuristic_only"]))
    best = None
    for kind in cfg.cascade.ml.train.models:
        t0 = time.perf_counter()
        est = _fit(kind, X, y, cfg)
        model = {"model": est, "feature_names": feature_names(cfg)}
        m = evaluate_rows(va_rows, cfg, model, "heuristic_ml")
        m["fit_s"] = time.perf_counter() - t0
        report["val"][f"heuristic_ml_{kind}"] = m
        print(_fmt(f"heuristic_ml/{kind}", m) + f"   ({m['fit_s']:.0f} s)")
        if best is None or m["rejection"]["f1"] > best[2]["rejection"]["f1"]:
            best = (kind, est, m)

    kind, est, m = best
    out = resolve_path(out)
    classifier.save_model(est, out, {"model_type": kind, "val_rejection": m["rejection"],
                                     "n_train_scenes": len(tr_rows), "train_root": str(train_root)},
                          names=feature_names(cfg))
    size_mb = out.stat().st_size / 1e6
    report.update(best=kind, model_path=str(out), model_mb=size_mb)
    print(f"saved {kind} -> {out} ({size_mb:.1f} MB)")
    if size_mb > float(cfg.cascade.ml.train.max_model_mb):
        log.warning("model file is %.1f MB (> %s MB): lower rf.max_depth or raise min_samples_leaf",
                    size_mb, cfg.cascade.ml.train.max_model_mb)
    for t, v in m["by_tier"].items():
        print(f"  val {t}: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}")
    print("  by stage:", {k: f"n={v['n']} acc={v['acc']:.3f}" for k, v in m["by_stage"].items()})
    return report


# ----------------------------------------------------------------------------
# fit quality: predicted IoU of a quad with its document (cascade.quality)
# ----------------------------------------------------------------------------
def _fit_targets(rows: List[dict], cfg):
    """(X, y_iou, groups) over the candidates that pass the heuristics: y = best IoU with any GT
    document of the scene (0 for quads on distractors / background)."""
    from ..data.annotations import load_annotation
    X, y, g = [], [], []
    for ri, r in enumerate(rows):
        ann = load_annotation(Path(r["root"]) / "annotations" / f"{r['scene_id']}.json")
        docs = [o.quad for o in ann.objects if o.kind == "document"]
        for f, c in zip(r["feats"], _cands(r)):
            if heuristic_stage(f, c, cfg) is not None:
                continue
            X.append(f)
            y.append(max((quad_iou(c.quad, q) for q in docs), default=0.0))
            g.append(ri)
    return np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(g)


def train_quality(train_root, val_roots, cfg, workers: int = 1, cache_dir=None, out=None) -> dict:
    """Gradient-boosting regressor of each quad's IoU with its document, on the same features as
    the classifier. Report: MAE, and on val how often the best-predicted quad among the ones that
    overlap a document (IoU >= 0.3) is a correct one (IoU >= 0.5), vs picking the highest quad_fit."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    import joblib
    import sklearn
    X, y, _ = _fit_targets(build_dataset(train_root, cfg, workers, cache_dir), cfg)
    log.info("quality: %d training quads (%.1f%% with IoU >= 0.5)", len(y), 100 * float((y >= 0.5).mean()))
    est = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
                                        random_state=int(cfg.seed)).fit(X, y)
    report = {"n_train": int(len(y)), "val": {}}
    fi = feature_names(cfg).index("quad_fit")
    for vr in (val_roots if isinstance(val_roots, (list, tuple)) else [val_roots]):
        Xv, yv, gv = _fit_targets(build_dataset(vr, cfg, workers, cache_dir), cfg)
        pv = est.predict(Xv)
        right_pred = right_fit = n = 0
        for grp in np.unique(gv):
            m = (gv == grp) & (yv >= 0.3)   # quads on some document of this scene
            if m.sum() < 2:
                continue
            idx = np.where(m)[0]
            n += 1
            right_pred += yv[idx[np.argmax(pv[idx])]] >= 0.5
            right_fit += yv[idx[np.argmax(Xv[idx, fi])]] >= 0.5
        rep = {"mae": float(np.abs(pv - yv).mean()), "corr": float(np.corrcoef(pv, yv)[0, 1]),
               "pick_correct_predicted": right_pred / max(n, 1), "pick_correct_quad_fit": right_fit / max(n, 1)}
        report["val"][Path(vr).name] = rep
        print(f"  {Path(vr).name:12s} MAE {rep['mae']:.3f}  corr {rep['corr']:.3f}  best-quad pick correct: "
              f"predicted fit {rep['pick_correct_predicted']:.3f} vs quad_fit {rep['pick_correct_quad_fit']:.3f}")
    out = resolve_path(out or cfg.cascade.quality.model_path)
    joblib.dump({"model": est, "feature_names": feature_names(cfg), "sklearn_version": sklearn.__version__,
                 "kind": "quality_iou_regressor"}, out, compress=3)
    print(f"saved quality model -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return report


# ----------------------------------------------------------------------------
# stage 3: DL tie-breaker head (A6.1)
# ----------------------------------------------------------------------------
def _embed_pairs(rows: List[dict], split_root: Path, pairs: np.ndarray, cfg) -> np.ndarray:
    """MobileNet embeddings of the (row, candidate) pairs' thumbnails (each scene read once)."""
    from tqdm import tqdm
    from . import dl_tiebreak
    size = int(cfg.cascade.dl.input_size)
    out = np.zeros((len(pairs), 576), np.float32)
    by_row: Dict[int, List[int]] = {}
    for k, (ri, _) in enumerate(pairs):
        by_row.setdefault(int(ri), []).append(k)
    for ri, ks in tqdm(sorted(by_row.items()), desc=f"embed {split_root.name}"):
        img = read_image(Path(rows[ri].get("root", split_root)) / "scenes" / f"{rows[ri]['scene_id']}.jpg")
        thumbs = [dl_tiebreak.square_thumbnail(img, rows[ri]["quads"][pairs[k][1]], size) for k in ks]
        out[ks] = dl_tiebreak.embed(thumbs, cfg)
    return out


def train_dl_head(train_root, val_root, cfg, workers: int = 1, cache_dir=None, ignore=None) -> dict:
    """Train the stage-3 head on the TRAIN candidates that stage 2 finds ambiguous under
    out-of-fold predictions (stage 2 has seen the train scenes, so its own train predictions are
    overconfident), then compare heuristic_ml vs full (with stage 3) on val."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from .dl_tiebreak import DLHead

    c = cfg.cascade
    model = classifier.load_model(resolve_path(c.ml.model_path), feature_names(cfg))
    kind = model.get("model_type", "hgb")
    tr_rows = build_dataset(train_root, cfg, workers, cache_dir)
    if ignore:
        ignore_subtypes(tr_rows, ignore)
    va_rows = build_dataset(val_root, cfg, workers, cache_dir)
    X, y, idx = _train_xy(tr_rows, cfg, with_index=True)

    p_oof = np.zeros(len(y))
    for fit_i, pred_i in GroupKFold(int(c.dl.train.cv_folds)).split(X, y, groups=idx[:, 0]):
        est = _fit(kind, X[fit_i], y[fit_i], cfg)
        p_oof[pred_i] = classifier.predict_proba_batch({"model": est}, X[pred_i])
    amb = (p_oof > c.ml.reject_lo) & (p_oof < c.ml.accept_hi)
    log.info("train: %d ambiguous stage-2 candidates (%d documents) of %d", int(amb.sum()), int(y[amb].sum()), len(y))
    if len(np.unique(y[amb])) < 2:
        raise RuntimeError("ambiguous training set needs both classes")
    first = train_root[0] if isinstance(train_root, (list, tuple)) else train_root
    emb = _embed_pairs(tr_rows, Path(first), idx[amb], cfg)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=float(c.dl.train.C), class_weight="balanced",
                                                            max_iter=5000, random_state=int(cfg.seed)))
    head = DLHead(lr.fit(DLHead.inputs(emb, p_oof[amb]), y[amb]),
                  {"backbone": c.dl.backbone, "input_size": int(c.dl.input_size), "n_train": int(amb.sum()),
                   "stage2_model_type": kind})

    # val: ambiguous candidates under the saved stage-2 model, embedded once
    pairs, pm = [], []
    for ri, row in enumerate(va_rows):
        cands = _cands(row)
        surv = [ci for ci, (f, cd) in enumerate(zip(row["feats"], cands)) if heuristic_stage(f, cd, cfg) is None]
        if not surv:
            continue
        p = classifier.predict_proba_batch(model, row["feats"][surv])
        for ci, pv in zip(surv, p):
            if c.ml.reject_lo < pv < c.ml.accept_hi:
                pairs.append((ri, ci))
                pm.append(pv)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    va_emb = _embed_pairs(va_rows, Path(val_root), pairs, cfg)
    p_dl = head.predict_from_embeddings(va_emb, np.asarray(pm))
    lookup = {(int(r), int(ci)): float(v) for (r, ci), v in zip(pairs, p_dl)}

    def dl_for_row(ri):
        return lambda cand_idx, p_ml: np.array([lookup.get((ri, int(ci)), float(pv)) for ci, pv in zip(cand_idx, p_ml)])

    report = {"n_train_ambiguous": int(amb.sum()), "n_val_ambiguous": int(len(pairs)),
              "val": {"heuristic_ml": evaluate_rows(va_rows, cfg, model, "heuristic_ml"),
                      "full": evaluate_rows(va_rows, cfg, model, "full", dl_for_row)}}
    sweep = {}
    old_thr = c.dl.accept_thresh
    for thr in (0.3, 0.4, 0.5, 0.6):  # stage-3 threshold: evaluation only (val is the tuning split)
        c.dl.accept_thresh = thr
        m = evaluate_rows(va_rows, cfg, model, "full", dl_for_row)
        sweep[thr] = {"all": m["rejection"], "T0": m["by_tier"].get("T0", {})}
        print(f"  dl.accept_thresh {thr:.1f}: " + _fmt("full", m)
              + f"  | T0 P {sweep[thr]['T0'].get('precision', 0):.3f} R {sweep[thr]['T0'].get('recall', 0):.3f}")
    c.dl.accept_thresh = old_thr
    report["dl_thresh_sweep"] = {str(k): v for k, v in sweep.items()}
    print(f"ambiguous candidates: train {int(amb.sum())}, val {len(pairs)}")
    print(_fmt("heuristic_ml", report["val"]["heuristic_ml"]))
    print(_fmt("full (+dl)", report["val"]["full"]))
    for name in ("heuristic_ml", "full"):
        t0 = report["val"][name]["by_tier"].get("T0", {})
        print(f"  {name} T0: P {t0.get('precision', 0):.3f} R {t0.get('recall', 0):.3f}  by stage:",
              {k: f"n={v['n']} acc={v['acc']:.3f}" for k, v in report["val"][name]["by_stage"].items() if v["n"]})
    out = head.save(resolve_path(c.dl.head_path))
    report["head_path"] = str(out)
    print(f"saved DL head -> {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the cascade's ML stage (PLAN A4)")
    ap.add_argument("--train", action="append", default=None, help="repeatable: several training splits")
    ap.add_argument("--val", default="data/synth/val")
    ap.add_argument("--out", default=None, help="default: cascade.ml.model_path")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cache-dir", default="data/cache", help="'' disables the candidate cache")
    ap.add_argument("--n-train", type=int, default=None, help="use only the first N training scenes")
    ap.add_argument("--report", default="results/train_cascade_report.json")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dl-head", action="store_true", help="train the stage-3 DL head (needs the stage-2 model)")
    ap.add_argument("--ignore-subtypes", default="", help="comma list: candidates on these distractor subtypes are not negatives")
    ap.add_argument("--quality", action="store_true", help="train the fit-quality regressor (cascade.quality)")
    ap.add_argument("--quality-val", nargs="*", default=None, help="extra val splits for the quality report")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    c = load_config(a.config)
    cache = resolve_path(a.cache_dir) if a.cache_dir else None
    if a.quality:
        trains = [resolve_path(t) for t in (a.train or ["data/synth/train"])]
        vals = [resolve_path(v) for v in ([a.val] + (a.quality_val or []))]
        rep = train_quality(trains if len(trains) > 1 else trains[0], vals, c, a.workers, cache)
    elif a.dl_head:
        trains = [resolve_path(t) for t in (a.train or ["data/synth/train"])]
        rep = train_dl_head(trains if len(trains) > 1 else trains[0], resolve_path(a.val), c, a.workers, cache,
                            ignore=[t for t in a.ignore_subtypes.split(",") if t])
    else:
        trains = [resolve_path(t) for t in (a.train or ["data/synth/train"])]
        rep = train(trains if len(trains) > 1 else trains[0], resolve_path(a.val), a.out or c.cascade.ml.model_path, c,
                    a.workers, cache, a.n_train, ignore=[t for t in a.ignore_subtypes.split(",") if t])
    write_json(resolve_path(a.report), rep)
    print("report ->", resolve_path(a.report))
