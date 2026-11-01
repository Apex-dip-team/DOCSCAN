"""
Member B owns this file.  Runs everything on a split and writes the report.

    python -m docscan.eval.benchmark --split test --run-id r1 [--config path.yaml]
        [--split-root PATH]      # any split root instead of data/synth/<split> (fixtures, midv_real)
        [--oracle]               # GT detections: isolates B's stages
        [--stages all|detect]    # detect = detection metrics only (cascade / overlap ablations)
        [--set key=value ...]    # config overrides, e.g. --set cascade.mode=heuristic_only
        [--limit N] [--workers N] [--gallery 12]
    python -m docscan.eval.benchmark --dibco --run-id d1     # illumination x binarization grid
    python -m docscan.eval.benchmark --compare r_full r_heur --run-id abl1   # ablation table

Writes results/<run_id>/metrics.json and results/<run_id>/report.md (PLAN B6).
Per-document metrics are computed in memory through process_scene(..., on_doc=...);
images are saved only for the gallery scenes (save_images=False elsewhere).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import yaml

from ..config import Config, load_config, resolve_path
from ..data.annotations import list_annotations, load_annotation, oracle_detections
from ..geometry import quad_bbox, quad_iou, scale_quad
from ..io_utils import ensure_dir, read_image, read_json, write_json
from ..pipeline import process_scene, processed_size
from ..types import TIERS, SceneAnnotation, detection_from_dict
from .detection_metrics import aggregate, evaluate_scene
from .dibco_experiment import _init_worker
from .enhance_metrics import aspect_ratio_err, rectification_ssim, residual_skew_from_gt, upright_rotation_k
from .ocr_eval import cer, run_ocr, tesseract_available

TEXT_SUBTYPES = ("note", "receipt")  # documents whose exact text is known (OCR check)
N_BOOT = 1000


# ----------------------------------------------------------------------------
# one scene
# ----------------------------------------------------------------------------
def _peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB (snapshots would miss short peaks)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1024.0 if sys.platform != "darwin" else peak / 1024.0 ** 2  # KiB on Linux, bytes on macOS
    except ImportError:  # Windows
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024.0 ** 2


def _scaled_annotation(ann: SceneAnnotation, cfg) -> SceneAnnotation:
    """GT in the frame the pipeline works in (big photos are downscaled first)."""
    nw, nh = processed_size(ann.width, ann.height, int(getattr(cfg.get("pipeline"), "max_scene_side", 2000)))
    if (nw, nh) == (ann.width, ann.height):
        return ann
    sx, sy = nw / ann.width, nh / ann.height
    objs = [dataclasses.replace(o, quad=scale_quad(o.quad, sx, sy)) for o in ann.objects]
    return dataclasses.replace(ann, width=nw, height=nh, objects=objs)


def _failed_eval(ann: SceneAnnotation, cfg) -> dict:
    """Scene that crashed: every required document counts as missed."""
    n_req = sum(1 for o in ann.objects if o.kind == "document" and o.visible_fraction >= cfg.eval.min_visible_fraction)
    return {"scene_id": ann.scene_id, "tier": ann.tier, "n_gt_required": n_req, "n_pred": 0, "tp": 0, "fp": 0,
            "fn": n_req, "matches": [], "n_candidates": 0, "cand_hit": 0, "cand_rows": []}


class DocScorer:
    """on_doc callback: scores each accepted document against the GT document it overlaps most."""

    def __init__(self, ann: SceneAnnotation, cfg, ocr: bool = False):
        self.cfg, self.ann, self.ocr = cfg, ann, ocr
        thr, vis = float(cfg.eval.iou_thresh), float(cfg.eval.min_visible_fraction)
        self.thr = thr
        self.gt = [o for o in ann.objects if o.kind == "document" and o.visible_fraction >= vis]
        self.docs: List[dict] = []
        self._scene: Optional[np.ndarray] = None

    def _bbox_crop(self, quad: np.ndarray) -> np.ndarray:
        """The no-processing baseline: the axis-aligned box around the GT quad, in gray."""
        if self._scene is None:
            img = read_image(self.ann.image_path)
            if img.shape[1::-1] != (self.ann.width, self.ann.height):  # same frame as the scaled GT
                img = cv2.resize(img, (self.ann.width, self.ann.height), interpolation=cv2.INTER_AREA)
            self._scene = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = quad_bbox(quad)
        h, w = self._scene.shape
        return self._scene[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]

    def _ocr_by_stage(self, o, rect, enh, bins, k: int) -> Dict[str, float]:
        """CER after each stage, all read at the GT orientation (so only the image quality varies)."""
        d = np.asarray(o.quad[1], np.float64) - np.asarray(o.quad[0], np.float64)  # page top edge
        k_box = int(round(np.degrees(np.arctan2(d[1], d[0])) / 90.0)) % 4           # nearest quarter turn
        stages = {"bbox_crop": (self._bbox_crop(o.quad), k_box),
                  "rectified": (cv2.cvtColor(rect.image, cv2.COLOR_BGR2GRAY), k),
                  "illum": (enh.gray, k)}
        stages.update({f"bin_{m}": (b.binary, k) for m, b in bins.items()})
        return {name: cer(o.text, run_ocr(img, self.cfg, kk)[0]) for name, (img, kk) in stages.items()}

    def __call__(self, det, rect, enh, bins) -> None:
        if not self.gt:
            return
        ious = [quad_iou(det.quad, o.quad) for o in self.gt]
        j = int(np.argmax(ious))
        if ious[j] < self.thr:
            return  # false positive: nothing to compare with
        o = self.gt[j]
        k = upright_rotation_k(rect.quad, o.quad)
        m = {"det_id": int(det.det_id), "obj_id": int(o.obj_id), "subtype": o.subtype,
             "visible_fraction": float(o.visible_fraction), "k": int(k),
             "skew_gt_deg": residual_skew_from_gt(rect.H, o.quad)}
        if o.template_path and Path(o.template_path).exists():
            tpl = read_image(o.template_path)
            m["ssim"] = rectification_ssim(rect.image, tpl, k)
            m["aspect_err"] = aspect_ratio_err(rect.image.shape[1::-1], tpl.shape[1::-1], k)
        if self.ocr and o.text and o.subtype in TEXT_SUBTYPES:
            m["cer"] = self._ocr_by_stage(o, rect, enh, bins, k)
        self.docs.append(m)


def run_scene(json_path, cfg, out_root, oracle: bool, stages: str, save_images: bool,
              ocr: bool = False) -> dict:
    """Pipeline + metrics for one annotated scene. Never raises: a crash is recorded instead."""
    ann = load_annotation(json_path)
    gt = _scaled_annotation(ann, cfg)
    scorer = DocScorer(gt, cfg, ocr=ocr)
    rec: Dict = {"scene_id": ann.scene_id, "tier": ann.tier, "ok": True, "docs": [], "timings_s": {}}
    try:
        res = process_scene(ann.image_path, cfg, out_root, oracle_detections(ann) if oracle else None,
                            save_images=save_images, on_doc=scorer if stages == "all" else None,
                            enhance=stages == "all")
        scene_dir = Path(res.out_dir)
        final = [detection_from_dict(o) for o in read_json(scene_dir / "detections.json")]
        ev = evaluate_scene(final, gt, cfg)
        raw_path = scene_dir / "detections_raw.json"
        if raw_path.exists():  # rejection P/R and candidate recall describe the cascade itself
            raw = evaluate_scene([detection_from_dict(o) for o in read_json(raw_path)], gt, cfg)
            ev.update({k: raw[k] for k in ("n_candidates", "cand_hit", "cand_rows")})
        # keep only documents that the one-to-one matching also paired (drops duplicate hits)
        matched = {(m["det_id"], m["obj_id"]) for m in ev["matches"]}
        rec["docs"] = [d for d in scorer.docs if (d["det_id"], d["obj_id"]) in matched]
        rec["timings_s"] = res.timings_s
    except Exception:
        rec["ok"] = False
        rec["error"] = traceback.format_exc()
        ev = _failed_eval(gt, cfg)
    rec["eval"] = ev
    rec["peak_rss_mb"] = _peak_rss_mb()
    return rec


def _run_one(args) -> dict:
    json_path, cfg_dict, out_root, oracle, stages, save, ocr = args
    return run_scene(json_path, Config(cfg_dict), out_root, oracle, stages, save, ocr)


# ----------------------------------------------------------------------------
# summary + report
# ----------------------------------------------------------------------------
def _stats(values: Sequence[float]) -> dict:
    v = np.asarray([x for x in values if x is not None], np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90))}


def _prf_from(tp, fp, fn):
    """Same formulas as detection_metrics (max(n, 1) denominators)."""
    p, r = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    return 2 * p * r / np.maximum(p + r, 1e-9)


def bootstrap(records: List[dict], seed: int, n_boot: int = N_BOOT) -> dict:
    """95% confidence intervals by resampling SCENES with replacement. Counts are summed per
    resample, so the numbers match aggregate() exactly on the full set."""
    if not records:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(records), size=(n_boot, len(records)))

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    def counts(evs):
        det = np.array([[e["tp"], e["fp"], e["fn"]] for e in evs], np.float64).reshape(-1, 3)
        rej = np.zeros((len(evs), 3))  # per scene: tp, fp, fn of the accept/reject decisions
        for i, e in enumerate(evs):
            for row in e["cand_rows"]:
                y, a = row["label"], row["accepted"]
                if y < 0:
                    continue  # ignored (optional document or duplicate)
                if y and a:
                    rej[i, 0] += 1
                elif a:
                    rej[i, 1] += 1
                elif y:
                    rej[i, 2] += 1
        return det, rej

    det, rej = counts([r["eval"] for r in records])
    out = {"detection_f1": ci(_prf_from(*det[idx].sum(1).T)), "rejection_f1": ci(_prf_from(*rej[idx].sum(1).T)),
           "detection_f1_by_tier": {}, "mean_cer": {}}
    tiers = np.array([r["tier"] for r in records])
    for t in TIERS:
        sel = np.flatnonzero(tiers == t)
        if sel.size:
            sub = rng.integers(0, sel.size, size=(n_boot, sel.size))
            out["detection_f1_by_tier"][t] = ci(_prf_from(*det[sel][sub].sum(1).T))
    stages = sorted({k for r in records for d in r["docs"] for k in d.get("cer", {})})
    for st in stages:  # mean CER over documents, resampling whole scenes
        sums = np.array([sum(d["cer"][st] for d in r["docs"] if st in d.get("cer", {})) for r in records])
        cnts = np.array([sum(1 for d in r["docs"] if st in d.get("cer", {})) for r in records])
        S, C = sums[idx].sum(1), cnts[idx].sum(1)
        out["mean_cer"][st] = ci(S[C > 0] / C[C > 0])
    return out


def _upright(docs: List[dict]) -> dict:
    out = {"all": float(np.mean([d["k"] == 0 for d in docs])) if docs else None, "n": len(docs)}
    for st in sorted({d["subtype"] for d in docs}):
        sub = [d for d in docs if d["subtype"] == st]
        out[st] = float(np.mean([d["k"] == 0 for d in sub]))
    return out


def summarize(records: List[dict], seed: int = 0) -> dict:
    docs = [d for r in records for d in r["docs"]]
    full = [d for d in docs if d["visible_fraction"] >= 1.0]
    part = [d for d in docs if d["visible_fraction"] < 1.0]
    totals = [r["timings_s"].get("total") for r in records if r["ok"] and r["timings_s"]]
    return {"detection": aggregate([r["eval"] for r in records]),
            "rectification": {"ssim_all": _stats([d.get("ssim") for d in docs]),
                              "ssim_fully_visible": _stats([d.get("ssim") for d in full]),
                              "ssim_partly_covered": _stats([d.get("ssim") for d in part]),
                              "aspect_err": _stats([d.get("aspect_err") for d in docs]),
                              "skew_gt_deg": _stats([d["skew_gt_deg"] for d in docs]),
                              # share of documents that come out upright (k = 0 quarter turns left)
                              "upright_frac": _upright(docs)},
            "ocr_cer": {st: _stats([d["cer"][st] for d in docs if st in d.get("cer", {})])
                        for st in sorted({k for d in docs for k in d.get("cer", {})})},
            "ci95": bootstrap(records, seed),
            "runtime": {"total_s_per_scene": _stats(totals),
                        "peak_rss_mb": max((r["peak_rss_mb"] for r in records), default=0.0)},
            "failed_scenes": [{"scene_id": r["scene_id"], "error": r["error"].strip().splitlines()[-1]}
                              for r in records if not r["ok"]]}


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def to_markdown(run: dict) -> str:
    s, a = run["summary"], run["args"]
    det = s["detection"]
    L = [f"# Benchmark `{a['run_id']}`", "",
         f"Split: `{a['split_root']}` | scenes: {det['n_scenes']} | detections: "
         f"{'ORACLE (ground truth)' if a['oracle'] else 'real detector'} | stages: {a['stages']}"
         + (f" | overrides: {', '.join(a['set'])}" if a["set"] else ""), ""]
    if s["failed_scenes"]:
        L += [f"**{len(s['failed_scenes'])} scene(s) failed** (counted as missed): "
              + ", ".join(f["scene_id"] for f in s["failed_scenes"]), ""]
    L += ["## 1. Detection (IoU >= %.2f)" % run["config"]["eval"]["iou_thresh"], "",
          "| tier | scenes | P | R | F1 | F1 95% CI | TP | FP | FN | exact count | corner err (diag) | edge angle err (deg) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ci = s.get("ci95", {})
    ci_of = {"all": ci.get("detection_f1"), **ci.get("detection_f1_by_tier", {})}
    rows = [("all", det["n_scenes"], det["detection"])] + \
           [(t, det["by_tier"][t]["n_scenes"], det["by_tier"][t]["detection"]) for t in TIERS if det["by_tier"][t]["n_scenes"]]
    for name, n, d in rows:
        c = ci_of.get(name)
        L.append(f"| {name} | {n} | {_f(d['precision'])} | {_f(d['recall'])} | {_f(d['f1'])} | "
                 f"{f'{c[0]:.3f}-{c[1]:.3f}' if c else '-'} | {d['tp']} | {d['fp']} | "
                 f"{d['fn']} | {_f(d['exact_count_acc'])} | {_f(d['mean_corner_err_norm'], 4)} | {_f(d['mean_edge_angle_err_deg'], 2)} |")
    r = det["rejection"]
    L += ["", f"Candidate recall (ceiling for the cascade): {_f(det['candidate_recall'])}", "",
          "## 2. Rejection cascade", "",
          f"P {_f(r['precision'])} | R {_f(r['recall'])} | F1 {_f(r['f1'])}"
          + (f" (95% CI {ci['rejection_f1'][0]:.3f}-{ci['rejection_f1'][1]:.3f})" if ci.get("rejection_f1") else "")
          + f" | TP {r['tp']} FP {r['fp']} FN {r['fn']} TN {r['tn']}", "",
          "| stage | decisions | accuracy |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} | {_f(v['acc']) if v['n'] else '-'} |" for k, v in r["by_stage"].items()]
    if a["stages"] == "all":
        rc = s["rectification"]
        L += ["", "## 4. Rectification (matched documents)", "", "| metric | n | median | 90th pct |", "|---|---|---|---|"]
        for key, label in (("ssim_all", "SSIM vs template"), ("ssim_fully_visible", "SSIM, fully visible"),
                           ("ssim_partly_covered", "SSIM, partly covered"), ("aspect_err", "aspect-ratio error"),
                           ("skew_gt_deg", "residual skew from GT (deg)")):
            st = rc[key]
            L.append(f"| {label} | {st['n']} | {_f(st.get('median'))} | {_f(st.get('p90'))} |")
        up = rc.get("upright_frac") or {}
        if up.get("all") is not None:
            per = ", ".join(f"{k} {_f(v)}" for k, v in up.items() if k not in ("all", "n"))
            L += ["", f"Upright after rectification (no quarter turn left): {_f(up['all'])} of {up['n']} ({per})."]
    if s.get("ocr_cer"):
        order = ["bbox_crop", "rectified", "illum"] + sorted(k for k in s["ocr_cer"] if k.startswith("bin_"))
        L += ["", "## 6. OCR character error rate by stage (note / receipt documents, GT orientation)", "",
              "| stage | docs | mean CER | 95% CI | median CER |", "|---|---|---|---|---|"]
        for k in order:
            st, c = s["ocr_cer"].get(k), ci.get("mean_cer", {}).get(k)
            if st and st["n"]:
                L.append(f"| {k} | {st['n']} | {_f(st['mean'])} | {f'{c[0]:.3f}-{c[1]:.3f}' if c else '-'} | {_f(st['median'])} |")
    elif a["stages"] == "all":
        L += ["", "## 6. OCR", "", "Skipped (--no-ocr, or Tesseract is not installed)."]
    rt = s["runtime"]
    st = rt["total_s_per_scene"]
    if run.get("gallery"):
        L += ["", f"Examples: `{run['gallery']}` (overlay, then rectified | `bin_{run['config']['binarize']['primary']}` "
              "for each document)."]
    L += ["", "## 7. Runtime", "",
          f"Per scene (pipeline only, metrics excluded): median {_f(st.get('median'), 2)} s, "
          f"90th pct {_f(st.get('p90'), 2)} s. Peak memory: {rt['peak_rss_mb']:.0f} MB"
          + (" (per worker process)" if a["workers"] > 1 else "") + "."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# ablations: compare finished runs
# ----------------------------------------------------------------------------
def _scene_counts(run: dict) -> Dict[str, np.ndarray]:
    return {r["scene_id"]: np.array([r["eval"]["tp"], r["eval"]["fp"], r["eval"]["fn"]], np.float64)
            for r in run["scenes"]}


def paired_f1_diff(base: dict, other: dict, seed: int = 0, n_boot: int = N_BOOT) -> dict:
    """Detection F1 of `other` minus `base` over the scenes both ran, with a paired bootstrap
    CI (the same resampled scenes for both runs, so scene difficulty cancels out)."""
    a, b = _scene_counts(base), _scene_counts(other)
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n_scenes": 0}
    A, B = np.stack([a[i] for i in ids]), np.stack([b[i] for i in ids])
    diff = float(_prf_from(*B.sum(0)) - _prf_from(*A.sum(0)))
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    boots = _prf_from(*B[idx].sum(1).T) - _prf_from(*A[idx].sum(1).T)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_scenes": len(ids), "diff": diff, "ci95": [float(lo), float(hi)]}


def compare_runs(run_ids: Sequence[str], results_root: Path, seed: int = 0) -> str:
    """Side-by-side table of finished runs (the first one is the baseline for the differences)."""
    runs = [read_json(results_root / r / "metrics.json") for r in run_ids]
    L = ["# Ablation: " + " vs ".join(f"`{r}`" for r in run_ids), "",
         "| run | overrides | det P | det R | det F1 | F1 vs first (95% CI) | T0 F1 | T1 F1 | T2 F1 | rej F1 | cand recall |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, run in zip(run_ids, runs):
        d = run["summary"]["detection"]
        dd, bt = d["detection"], d["by_tier"]
        cmp = paired_f1_diff(runs[0], run, seed) if run is not runs[0] else None
        cell = (f"{cmp['diff']:+.3f} ({cmp['ci95'][0]:+.3f}, {cmp['ci95'][1]:+.3f})" if cmp and cmp.get("n_scenes") else "-")
        tier = [_f(bt[t]["detection"]["f1"]) if bt[t]["n_scenes"] else "-" for t in TIERS]
        L.append(f"| {rid} | {', '.join(run['args']['set']) or '-'} | {_f(dd['precision'])} | {_f(dd['recall'])} | "
                 f"{_f(dd['f1'])} | {cell} | {' | '.join(tier)} | {_f(d['rejection']['f1'])} | {_f(d['candidate_recall'])} |")
    stages = sorted({k for run in runs for k in run["summary"].get("ocr_cer", {})})
    if stages:
        L += ["", "Mean OCR CER by stage:", "", "| run | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
        for rid, run in zip(run_ids, runs):
            oc = run["summary"].get("ocr_cer", {})
            L.append(f"| {rid} | " + " | ".join(_f(oc[k].get("mean")) if k in oc else "-" for k in stages) + " |")
    L += ["", "A difference whose CI includes 0 is not distinguishable from noise on these scenes."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_overrides(items: Sequence[str]) -> dict:
    """['cascade.mode=heuristic_only', 'overlap.enabled=true'] -> typed dict (YAML parsing)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def _fit(img: np.ndarray, h: int) -> np.ndarray:
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    return cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def make_gallery(scenes_dir: Path, primary: str, out_path: Path, row_h: int = 260,
                 docs_per_row: int = 2, max_width: int = 2400) -> Optional[Path]:
    """One row per saved scene: the detection overlay, then (rectified | binarized) pairs for
    its first documents. Only scenes whose images were saved (the gallery ones) appear."""
    rows = []
    for scene in sorted(p for p in scenes_dir.iterdir() if (p / "overlay.jpg").exists()):
        tiles = [_fit(read_image(scene / "overlay.jpg"), row_h)]
        res = read_json(scene / "result.json")
        for d in res["docs"][:docs_per_row]:
            f = d["files"]
            if "rectified" in f and f"bin_{primary}" in f:
                tiles += [_fit(read_image(scene / f["rectified"]), row_h),
                          _fit(cv2.imread(str(scene / f[f"bin_{primary}"]), cv2.IMREAD_GRAYSCALE), row_h)]
        row = np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in tiles])
        rows.append(row[:, :max_width])
    if not rows:
        return None
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path


def run_benchmark(split_root, run_id: str, cfg, *, oracle=False, stages="all", limit=None,
                  workers=1, gallery=12, overrides: Sequence[str] = (), ocr: bool = True) -> dict:
    split_root = Path(split_root)
    jsons = list_annotations(split_root)[:limit] if limit else list_annotations(split_root)
    if not jsons:
        raise SystemExit(f"no annotations under {split_root}/annotations")
    out = ensure_dir(resolve_path(cfg.paths.results_root) / run_id)
    scenes_dir = ensure_dir(out / "scenes")
    ocr = ocr and stages == "all" and tesseract_available()
    jobs = [(str(j), cfg.to_dict(), str(scenes_dir), oracle, stages, i < gallery and stages == "all", ocr)
            for i, j in enumerate(jsons)]
    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            records = list(ex.map(_run_one, jobs))
    else:
        records = [_run_one(j) for j in jobs]
    run = {"args": {"run_id": run_id, "split_root": str(split_root), "oracle": oracle, "stages": stages,
                    "limit": limit, "workers": workers, "set": list(overrides), "ocr": ocr},
           "config": cfg.to_dict(), "wall_time_s": time.perf_counter() - t0,
           "summary": summarize(records, int(cfg.seed)), "scenes": records}
    if stages == "all" and gallery > 0:
        g = make_gallery(scenes_dir, str(cfg.binarize.primary), out / "gallery.jpg")
        run["gallery"] = g.name if g else None
    write_json(out / "metrics.json", run)
    (out / "report.md").write_text(to_markdown(run))
    return run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark the whole pipeline on a split (PLAN B6)")
    ap.add_argument("--split", default="val", choices=("train", "val", "test"))
    ap.add_argument("--split-root", default=None, help="default <paths.data_root>/synth/<split>")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override")
    ap.add_argument("--oracle", action="store_true", help="use the GT documents as detections")
    ap.add_argument("--stages", default="all", choices=("all", "detect"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gallery", type=int, default=12, help="scenes whose images are saved")
    ap.add_argument("--no-ocr", action="store_true", help="skip the OCR check (it is the slow part)")
    ap.add_argument("--dibco", action="store_true", help="run the DIBCO binarization table instead")
    ap.add_argument("--compare", nargs="+", metavar="RUN_ID",
                    help="compare finished runs (first = baseline); writes results/<run-id>/ablation.md")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, overrides=parse_overrides(a.set))
    if a.compare:
        md = compare_runs(a.compare, resolve_path(cfg.paths.results_root), int(cfg.seed))
        out = ensure_dir(resolve_path(cfg.paths.results_root) / a.run_id)
        (out / "ablation.md").write_text(md)
        print(md)
        return
    if a.dibco:
        from . import dibco_experiment
        tune_json = resolve_path(cfg.paths.results_root) / "dibco" / "tune.json"
        args = ["table", "--out", str(resolve_path(cfg.paths.results_root) / a.run_id), "--workers", str(max(1, a.workers))]
        if tune_json.exists():
            args += ["--params", str(tune_json)]
        dibco_experiment.main(args + (["--config", a.config] if a.config else []))
        return
    split_root = Path(a.split_root) if a.split_root else resolve_path(cfg.paths.data_root) / "synth" / a.split
    run = run_benchmark(split_root, a.run_id, cfg, oracle=a.oracle, stages=a.stages, limit=a.limit,
                        workers=a.workers, gallery=a.gallery, overrides=a.set, ocr=not a.no_ocr)
    print(to_markdown(run))
    print(f"-> {resolve_path(cfg.paths.results_root) / a.run_id}  ({run['wall_time_s']:.0f} s)")


if __name__ == "__main__":
    main()
