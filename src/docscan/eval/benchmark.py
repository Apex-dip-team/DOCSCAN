"""
Member B owns this file.  Runs everything on a split and writes the report.

    python -m docscan.eval.benchmark --split test --run-id r1 [--config path.yaml]
        [--split-root PATH]      # any split root instead of data/synth/<split> (fixtures, midv_real)
        [--oracle]               # GT detections: isolates B's stages
        [--stages all|detect]    # detect = detection metrics only (cascade / overlap ablations)
        [--set key=value ...]    # config overrides, e.g. --set cascade.mode=heuristic_only
        [--limit N] [--workers N] [--gallery 12]
    python -m docscan.eval.benchmark --dibco --run-id d1     # illumination x binarization grid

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
from typing import Dict, List, Sequence

import numpy as np
import yaml

from ..config import Config, load_config, resolve_path
from ..data.annotations import list_annotations, load_annotation, oracle_detections
from ..geometry import quad_iou, scale_quad
from ..io_utils import ensure_dir, read_image, read_json, write_json
from ..pipeline import process_scene, processed_size
from ..types import TIERS, SceneAnnotation, detection_from_dict
from .detection_metrics import aggregate, evaluate_scene
from .enhance_metrics import aspect_ratio_err, rectification_ssim, residual_skew_from_gt, upright_rotation_k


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

    def __init__(self, ann: SceneAnnotation, cfg):
        self.cfg = cfg
        thr, vis = float(cfg.eval.iou_thresh), float(cfg.eval.min_visible_fraction)
        self.thr = thr
        self.gt = [o for o in ann.objects if o.kind == "document" and o.visible_fraction >= vis]
        self.docs: List[dict] = []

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
        self.docs.append(m)


def run_scene(json_path, cfg, out_root, oracle: bool, stages: str, save_images: bool) -> dict:
    """Pipeline + metrics for one annotated scene. Never raises: a crash is recorded instead."""
    ann = load_annotation(json_path)
    gt = _scaled_annotation(ann, cfg)
    scorer = DocScorer(gt, cfg)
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


def _init_worker() -> None:
    import cv2
    cv2.setNumThreads(1)  # one scene per process; library threads would oversubscribe the CPU


def _run_one(args) -> dict:
    json_path, cfg_dict, out_root, oracle, stages, save = args
    return run_scene(json_path, Config(cfg_dict), out_root, oracle, stages, save)


# ----------------------------------------------------------------------------
# summary + report
# ----------------------------------------------------------------------------
def _stats(values: Sequence[float]) -> dict:
    v = np.asarray([x for x in values if x is not None], np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90))}


def summarize(records: List[dict]) -> dict:
    docs = [d for r in records for d in r["docs"]]
    full = [d for d in docs if d["visible_fraction"] >= 1.0]
    part = [d for d in docs if d["visible_fraction"] < 1.0]
    totals = [r["timings_s"].get("total") for r in records if r["ok"] and r["timings_s"]]
    return {"detection": aggregate([r["eval"] for r in records]),
            "rectification": {"ssim_all": _stats([d.get("ssim") for d in docs]),
                              "ssim_fully_visible": _stats([d.get("ssim") for d in full]),
                              "ssim_partly_covered": _stats([d.get("ssim") for d in part]),
                              "aspect_err": _stats([d.get("aspect_err") for d in docs]),
                              "skew_gt_deg": _stats([d["skew_gt_deg"] for d in docs])},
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
          "| tier | scenes | P | R | F1 | TP | FP | FN | exact count | corner err (diag) | edge angle err (deg) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("all", det["n_scenes"], det["detection"])] + \
           [(t, det["by_tier"][t]["n_scenes"], det["by_tier"][t]["detection"]) for t in TIERS if det["by_tier"][t]["n_scenes"]]
    for name, n, d in rows:
        L.append(f"| {name} | {n} | {_f(d['precision'])} | {_f(d['recall'])} | {_f(d['f1'])} | {d['tp']} | {d['fp']} | "
                 f"{d['fn']} | {_f(d['exact_count_acc'])} | {_f(d['mean_corner_err_norm'], 4)} | {_f(d['mean_edge_angle_err_deg'], 2)} |")
    r = det["rejection"]
    L += ["", f"Candidate recall (ceiling for the cascade): {_f(det['candidate_recall'])}", "",
          "## 2. Rejection cascade", "",
          f"P {_f(r['precision'])} | R {_f(r['recall'])} | F1 {_f(r['f1'])} | TP {r['tp']} FP {r['fp']} FN {r['fn']} TN {r['tn']}", "",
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
    rt = s["runtime"]
    st = rt["total_s_per_scene"]
    L += ["", "## 7. Runtime", "",
          f"Per scene (pipeline only, metrics excluded): median {_f(st.get('median'), 2)} s, "
          f"90th pct {_f(st.get('p90'), 2)} s. Peak memory: {rt['peak_rss_mb']:.0f} MB"
          + (" (per worker process)" if a["workers"] > 1 else "") + "."]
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


def run_benchmark(split_root, run_id: str, cfg, *, oracle=False, stages="all", limit=None,
                  workers=1, gallery=12, overrides: Sequence[str] = ()) -> dict:
    split_root = Path(split_root)
    jsons = list_annotations(split_root)[:limit] if limit else list_annotations(split_root)
    if not jsons:
        raise SystemExit(f"no annotations under {split_root}/annotations")
    out = ensure_dir(resolve_path(cfg.paths.results_root) / run_id)
    scenes_dir = ensure_dir(out / "scenes")
    jobs = [(str(j), cfg.to_dict(), str(scenes_dir), oracle, stages, i < gallery and stages == "all")
            for i, j in enumerate(jsons)]
    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            records = list(ex.map(_run_one, jobs))
    else:
        records = [_run_one(j) for j in jobs]
    run = {"args": {"run_id": run_id, "split_root": str(split_root), "oracle": oracle, "stages": stages,
                    "limit": limit, "workers": workers, "set": list(overrides)},
           "config": cfg.to_dict(), "wall_time_s": time.perf_counter() - t0,
           "summary": summarize(records), "scenes": records}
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
    ap.add_argument("--dibco", action="store_true", help="run the DIBCO binarization table instead")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, overrides=parse_overrides(a.set))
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
                        workers=a.workers, gallery=a.gallery, overrides=a.set)
    print(to_markdown(run))
    print(f"-> {resolve_path(cfg.paths.results_root) / a.run_id}  ({run['wall_time_s']:.0f} s)")


if __name__ == "__main__":
    main()
