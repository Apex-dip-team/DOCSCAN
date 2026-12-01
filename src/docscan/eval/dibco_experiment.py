"""
Member B. DIBCO experiments for the binarization + illumination comparison (PLAN B3 / B6).

    python -m docscan.eval.dibco_experiment tune  [--years 2009-2013] [--out results/dibco/tune.json]
    python -m docscan.eval.dibco_experiment table [--years 2014-2019] [--params results/dibco/tune.json]
                                                  [--out results/dibco/table]

tune:  grid search on the TUNING years for every method that has parameters (sauvola, niblack,
       tuned), so the comparison is fair: "tuned wins" must not just mean "tuned had its
       parameters tuned". The input is what the pipeline feeds the binarizer (--illum, default
       the config's illum.method). Best = highest mean F-measure over the images.
table: scores on the HELD-OUT years: every method with default and with tuned parameters,
       for illumination none / bgsub / homomorphic, on the clean images and on copies with
       synthetic uneven lighting (degrade_illumination, seeded per image). Writes
       metrics.json (per-image numbers) and table.md.
The years are split, never the images of one year.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config, load_config, resolve_path
from ..data.dibco import DibcoItem, degrade_illumination, fade_ink, list_dibco, load_dibco
from ..enhance.binarize import binarize_gray, niblack_ink, sauvola_ink, tuned_ink, wolf_ink, _to_binary
from ..enhance.illumination import bgsub, homomorphic
from ..io_utils import ensure_dir, get_rng, write_json
from .enhance_metrics import fmeasure, psnr

ILLUMS = ("none", "bgsub", "homomorphic")
# the "default params" rows use these published / textbook values, NOT the config, so the table
# keeps meaning the same thing after tuned values are written into configs/default.yaml
LITERATURE_DEFAULTS = {"sauvola": {"window": 25, "k": 0.2, "r": 128},     # Sauvola & Pietikainen 2000
                       "niblack": {"window": 25, "k": 0.2},               # Niblack 1986 (skimage sign)
                       "tuned": {"scale_mode": "fixed", "windows": [15, 31, 61], "k": 0.2, "r": 128,
                                 "min_local_std": 0, "min_component_px": 6, "close_ksize": 0},
                       "wolf": {"window": 41, "k": 0.5}}                   # Wolf & Jolion 2004
DEGRADE_SEVERITY = 0.7

# parameter grids (all windows odd). Check the tune output: a best value at the edge of its
# range means the range should grow.
SAUVOLA_GRID = {"window": [15, 25, 35, 51, 75, 101, 151], "k": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]}
WOLF_GRID = {"window": [15, 25, 41, 61, 101, 151], "k": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
CONDITIONS = (False, True, "faded")   # clean, uneven lighting (degraded), faded ink (P6)
NIBLACK_GRID = {"window": [51, 101, 201, 301, 451, 701, 1001], "k": [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]}
TUNED_GRID = {"scale_mode": ["text"],   # resolution-adaptive: DIBCO scans and our small crops differ a lot
              "window_mults": [[0.15, 0.3, 0.6], [0.2, 0.4, 0.8], [0.25, 0.5, 1], [0.35, 0.7, 1.4], [0.5, 1, 2], [1, 2, 4]],
              "k": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
              "min_local_std": [0, 2, 4],
              "min_component_frac": [0, 0.02, 0.05, 0.1, 0.2],
              "close_ksize": [0, 2]}


def parse_years(spec: str) -> List[int]:
    """'2009-2013,2016' -> [2009, 2010, 2011, 2012, 2013, 2016]"""
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    return out


def grid(spec: Dict[str, list]) -> List[dict]:
    keys = list(spec)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec[k] for k in keys))]


def prepare(item: DibcoItem, illum: str, cfg, degrade: bool, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """(gray fed to the binarizer, ground truth) for one image under one condition."""
    gray, gt = load_dibco(item)
    if degrade == "faded":
        gray = fade_ink(gray, get_rng(seed + 7 + zlib.crc32(item.name.encode())))
    elif degrade:
        # seed from the image name: every run degrades each image exactly the same way
        gray = degrade_illumination(gray, get_rng(seed + zlib.crc32(item.name.encode())), DEGRADE_SEVERITY)
    if illum == "bgsub":
        gray = bgsub(gray, cfg)[0]
    elif illum == "homomorphic":
        gray = homomorphic(gray, cfg)[0]
    return gray, gt


def _init_worker() -> None:
    """One job per process: cap OpenCV's and numpy's own threads, or N workers x M threads
    oversubscribe the CPU. threadpoolctl caps the pools already loaded (numpy's BLAS);
    OMP_NUM_THREADS caps the ones loaded later, like scikit-learn's when the cascade model is
    first read (without it each worker ran the classifier on every core: 10x slower)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2
    from threadpoolctl import threadpool_limits
    # 2, not 1: OpenCV 4.14's single-threaded Canny (setNumThreads 0 or 1) corrupts the heap on some
    # image sizes (reproduced on a 99 x 128 feature thumbnail: "free(): invalid next size", the worker
    # dies, BrokenProcessPool). Two threads take OpenCV's parallel path, which is fine.
    cv2.setNumThreads(2)
    threadpool_limits(1)


def _tune_one(args) -> Dict[str, List[float]]:
    """F-measure of every grid point on one image (runs in a worker)."""
    item, illum, cfg_dict, seed = args
    cfg = Config(cfg_dict)
    gray, gt = prepare(item, illum, cfg, degrade=False, seed=seed)
    r = float(cfg.binarize.sauvola.r)
    out = {"sauvola": [fmeasure(_to_binary(sauvola_ink(gray, p["window"], p["k"], r)), gt) for p in grid(SAUVOLA_GRID)],
           "niblack": [fmeasure(_to_binary(niblack_ink(gray, p["window"], p["k"])), gt) for p in grid(NIBLACK_GRID)],
           "wolf": [fmeasure(_to_binary(wolf_ink(gray, p["window"], p["k"])), gt) for p in grid(WOLF_GRID)]}
    base = cfg.binarize.tuned.to_dict()
    cache: dict = {}
    out["tuned"] = [fmeasure(_to_binary(tuned_ink(gray, Config({**base, **p}), cache)), gt) for p in grid(TUNED_GRID)]
    return out


def _pool(workers: int):
    return ProcessPoolExecutor(max_workers=max(1, workers), initializer=_init_worker)


def tune(items: Sequence[DibcoItem], cfg, illum: str, workers: int, seed: int = 0) -> dict:
    """Best parameters per method on `items` (mean F-measure), plus the full score lists."""
    jobs = [(it, illum, cfg.to_dict(), seed) for it in items]
    if workers > 1:
        with _pool(workers) as ex:
            per_image = list(ex.map(_tune_one, jobs))
    else:
        per_image = [_tune_one(j) for j in jobs]
    result = {"illum": illum, "years": sorted({it.year for it in items}), "n_images": len(items), "best": {}}
    for method, spec in (("sauvola", SAUVOLA_GRID), ("niblack", NIBLACK_GRID), ("tuned", TUNED_GRID),
                         ("wolf", WOLF_GRID)):
        mean_f = np.mean([pi[method] for pi in per_image], axis=0)
        i = int(np.argmax(mean_f))
        result["best"][method] = {"params": grid(spec)[i], "mean_fmeasure": float(mean_f[i]),
                                  "n_grid_points": len(mean_f)}
    return result


def apply_params(cfg, best: Dict[str, dict]):
    """A copy of cfg with the tuned parameters written into cfg.binarize.<method>."""
    d = cfg.to_dict()
    for method, b in best.items():
        d["binarize"].setdefault(method, {}).update(b["params"])
    return Config(d)


def _table_one(args) -> List[dict]:
    """Every (illum, degraded, method, param set) row for one image (runs in a worker)."""
    item, cfg_dicts, seed, methods = args
    cfgs = {name: Config(c) for name, c in cfg_dicts.items()}
    rows = []
    for illum in ILLUMS:
        for degraded in CONDITIONS:
            gray, gt = prepare(item, illum, cfgs["default"], degraded, seed)
            for pset, cfg in cfgs.items():
                for m in methods:
                    if m == "otsu" and pset != "default":
                        continue  # nothing to tune
                    b = binarize_gray(gray, m, cfg)
                    rows.append({"image": item.name, "year": item.year, "illum": illum, "degraded": degraded,
                                 "method": m, "params": pset, "fmeasure": fmeasure(b, gt), "psnr": psnr(b, gt)})
    return rows


def table(items: Sequence[DibcoItem], cfg, tuned_best: Optional[Dict[str, dict]], workers: int,
          seed: int = 0, methods: Sequence[str] = ("otsu", "sauvola", "niblack", "tuned", "wolf")) -> List[dict]:
    cfg_dicts = {"default": apply_params(cfg, {m: {"params": p} for m, p in LITERATURE_DEFAULTS.items()}).to_dict()}
    if tuned_best:
        cfg_dicts["tuned"] = apply_params(cfg, tuned_best).to_dict()
    jobs = [(it, cfg_dicts, seed, list(methods)) for it in items]
    if workers > 1:
        with _pool(workers) as ex:
            return [r for rows in ex.map(_table_one, jobs) for r in rows]
    return [r for j in jobs for r in _table_one(j)]


def summarize(rows: List[dict]) -> Dict[Tuple, Dict[str, float]]:
    """Mean F-measure (%) and PSNR per (method, params, illum, degraded)."""
    groups: Dict[Tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault((r["method"], r["params"], r["illum"], r["degraded"]), []).append(r)
    return {k: {"fmeasure": 100 * float(np.mean([r["fmeasure"] for r in v])),
                "psnr": float(np.mean([r["psnr"] for r in v])), "n": len(v)} for k, v in groups.items()}


def _cond(d) -> str:
    return "faded" if d == "faded" else ("degraded" if d else "clean")


def to_markdown(summary: Dict[Tuple, Dict[str, float]], years: Sequence[int], tuned_info: Optional[dict]) -> str:
    """`years` = the years actually evaluated (DIBCO had no 2015 edition, for example)."""
    lines = [f"# DIBCO binarization (held-out years {', '.join(map(str, years))})", "",
             "F-measure in % / PSNR in dB, averaged over images. \"tuned params\" = grid search on the "
             "tuning years only" + (f" ({', '.join(map(str, tuned_info['years']))}, illum={tuned_info['illum']})."
                                     if tuned_info else "."), "",
             "| method | params | " + " | ".join(f"{i} {_cond(d)}" for d in CONDITIONS for i in ILLUMS) + " |",
             "|---|---|" + "---|" * (len(ILLUMS) * len(CONDITIONS))]
    for (m, pset) in sorted({(k[0], k[1]) for k in summary}, key=lambda x: (x[0], x[1] != "default")):
        cells = []
        for d in CONDITIONS:
            for i in ILLUMS:
                s = summary.get((m, pset, i, d))
                cells.append(f"{s['fmeasure']:.1f} / {s['psnr']:.2f}" if s else "-")
        lines.append(f"| {m} | {pset} | " + " | ".join(cells) + " |")
    if tuned_info:
        lines += ["", "Tuned parameters:", ""]
        lines += [f"- {m}: {b['params']} (tuning-years mean F {100 * b['mean_fmeasure']:.1f}%, "
                  f"{b['n_grid_points']} combinations tried)" for m, b in tuned_info["best"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="DIBCO binarization experiments")
    ap.add_argument("command", choices=("tune", "table"))
    ap.add_argument("--root", default=None, help="default <paths.data_root>/raw/dibco")
    ap.add_argument("--years", default=None, help="tune: 2009-2013 (default), table: 2014-2019 (default)")
    ap.add_argument("--illum", default=None, choices=ILLUMS, help="tune only; default cfg.illum.method")
    ap.add_argument("--params", default=None, help="table only: tune.json to compare against")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    root = Path(a.root) if a.root else resolve_path(cfg.paths.data_root) / "raw" / "dibco"
    years = parse_years(a.years or ("2009-2013" if a.command == "tune" else "2014-2019"))
    items = list_dibco(root, years)
    if not items:
        raise SystemExit(f"no DIBCO images for years {years} under {root}")
    t0 = time.perf_counter()
    if a.command == "tune":
        res = tune(items, cfg, a.illum or str(cfg.illum.method), a.workers, int(cfg.seed))
        out = Path(a.out) if a.out else resolve_path(cfg.paths.results_root) / "dibco" / "tune.json"
        write_json(out, res)
        for m, b in res["best"].items():
            print(f"{m:8s} best {b['params']}  mean F {100 * b['mean_fmeasure']:.2f}%")
    else:
        info = json.loads(Path(a.params).read_text()) if a.params else None
        rows = table(items, cfg, info["best"] if info else None, a.workers, int(cfg.seed))
        out = ensure_dir(Path(a.out) if a.out else resolve_path(cfg.paths.results_root) / "dibco" / "table")
        write_json(out / "metrics.json", {"years": sorted({it.year for it in items}), "rows": rows, "tuned": info})
        md = to_markdown(summarize(rows), sorted({it.year for it in items}), info)
        (out / "table.md").write_text(md)
        print(md)
    print(f"{len(items)} images, {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
