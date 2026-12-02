"""Figures for the DocScan report, made by running the current pipeline (models/ as shipped).

    python report/make_figures.py            # writes report/figs/*.png|pdf (or name some: real stages mapquads binarize dark)

Every image here is real pipeline output; nothing is drawn by hand except arrows and labels.
The web-app screenshots in figs/ (app_*.png, limit_column.png) were taken by hand.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from docscan.config import load_config  # noqa: E402
from docscan.data.dibco import degrade_illumination, list_dibco, load_dibco  # noqa: E402
from docscan.detect.api import classify_candidates, find_candidates  # noqa: E402
from docscan.detect.candidates import _downscale, edge_maps, preprocess  # noqa: E402
from docscan.detect.docseg import predict_maps  # noqa: E402
from docscan.detect.map_quads import map_candidates  # noqa: E402
from docscan.enhance.binarize import binarize_gray  # noqa: E402
from docscan.enhance.illumination import bgsub  # noqa: E402
from docscan.eval.enhance_metrics import fmeasure  # noqa: E402
from docscan.pipeline import process_scene  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figs"
WIKI = ROOT / "data" / "real" / "wikimedia24" / "scenes"
DESK = ROOT / "report" / "photos"   # our own desk photographs (inputs of fig_mapquads)
RED = (20, 20, 229)
ORANGE = (26, 140, 255)
BLUE = (240, 200, 70)
OLD = {"detect.learned.map_quads.enabled": False, "cascade.map_trust.enabled": False}   # before P8
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8})


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr


def run(path: Path, cfg):
    """Pipeline on one photo -> (scene, accepted dets in photo pixels, [(rect, gray, bin)])."""
    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        res = process_scene(path, cfg, Path(tmp), save_images=False,
                            on_doc=lambda d, r, e, b: docs.append((d, r.image, e.gray, b[str(cfg.binarize.primary)].binary)))
        meta = json.load(open(Path(res.out_dir) / "result.json"))
        dets = json.load(open(Path(res.out_dir) / "detections.json"))
    sx, sy = meta["scene_scale"]
    scene = cv2.imread(str(path))
    acc = [np.asarray(d["quad"]) / [sx, sy] for d in dets if d["accepted"]]
    return scene, acc, docs, dets, (sx, sy)


def outline(scene, quads, color=RED, w=None):
    img = scene.copy()
    w = w or max(3, max(img.shape[:2]) // 250)
    for q in quads:
        cv2.polylines(img, [np.round(q).astype(np.int32)], True, color, w, cv2.LINE_AA)
    return img


def fig_real(cfg):
    """Real photos -> outlines, straightened page, tuned black-and-white page."""
    names = ["r01_receipt_vienna", "r18_ticket_shinkansen", "r13_bizcards_pstw", "r20_ticket_ryhope"]
    fig, axes = plt.subplots(len(names), 3, figsize=(7.0, 2.05 * len(names)),
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for row, n in zip(axes, names):
        scene, acc, docs, _, _ = run(WIKI / f"{n}.jpg", cfg)
        row[0].imshow(rgb(outline(scene, acc)))
        if docs:
            k = max(range(len(docs)), key=lambda i: docs[i][1].size)   # the largest page
            row[1].imshow(rgb(docs[k][1]))
            row[2].imshow(docs[k][3], cmap="gray", vmin=0, vmax=255)
        for a in row:
            a.axis("off")
        row[0].set_title(f"{n.split('_')[0]}: {len(acc)} document(s) found", loc="left")
    axes[0][1].set_title("rectified (largest page)")
    axes[0][2].set_title("binarized (tuned)")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "real_results.png", dpi=220)
    plt.close(fig)


def fig_stages(cfg, path: Path):
    """What the candidate search sees: edge maps, learned map, candidates, decisions."""
    scene = cv2.imread(str(path))
    small, _ = _downscale(scene, int(cfg.detect.max_side))
    gray, _ = preprocess(small, int(cfg.detect.max_side), int(cfg.detect.blur_ksize))
    maps = edge_maps(gray, cfg, small_bgr=small)
    interior, border = predict_maps(small, cfg)
    cands = find_candidates(scene, cfg)
    dets = classify_candidates(scene, cands, cfg)
    s = small.shape[1] / scene.shape[1]
    heat = cv2.applyColorMap((interior * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (0.75 * interior)[..., None]
    learned = (small * (1 - a) + heat * a).astype(np.uint8)
    learned[border >= 0.5] = (255, 255, 255)
    cimg = small.copy()
    for c in sorted(cands, key=lambda c: c.source == "map"):   # map pages on top
        cv2.polylines(cimg, [np.round(c.quad * s).astype(np.int32)], True,
                      {"map": ORANGE, "hough": BLUE}.get(c.source, (255, 255, 255)),
                      3 if c.source == "map" else 1, cv2.LINE_AA)
    dimg = small.copy()
    for d in sorted(dets, key=lambda d: d.accepted):
        cv2.polylines(dimg, [np.round(d.quad * s).astype(np.int32)], True,
                      RED if d.accepted else (150, 150, 150), 3 if d.accepted else 1, cv2.LINE_AA)
    panels = [("(a) input photo", rgb(small)), ("(b) auto-Canny", 255 - maps[0]), ("(c) strong Canny", 255 - maps[1]),
              ("(d) morph. gradient", 255 - maps[2]), ("(e) text-free borders", 255 - maps[3]), ("(f) paper regions (HSV)", 255 - maps[4]),
              ("(g) learned map (interior, border)", rgb(learned)), (f"(h) {len(cands)} candidates", rgb(cimg)),
              (f"(i) kept: {sum(d.accepted for d in dets)} (red)", rgb(dimg))]
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 4.25))
    for ax, (t, im) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(t, loc="left")
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "stages.png", dpi=220)
    plt.close(fig)


def fig_binarize(cfg):
    """A held-out DIBCO page with a synthetic shadow: global vs local thresholds, with/without bgsub."""
    items = [it for it in list_dibco(ROOT / "data" / "raw" / "dibco", years=[2016]) ]
    item = sorted(items, key=lambda it: it.name)[3]
    gray, gt = load_dibco(item)
    deg = degrade_illumination(gray, np.random.default_rng(7), 1.0)
    corr, _ = bgsub(deg, cfg)
    rows = [("degraded input", deg, None), ("Otsu on input", binarize_gray(deg, "otsu", cfg), True),
            ("Sauvola on input", binarize_gray(deg, "sauvola", cfg), True),
            ("after bgsub", corr, None), ("bgsub + Otsu", binarize_gray(corr, "otsu", cfg), True),
            ("bgsub + tuned (ours)", binarize_gray(corr, "tuned", cfg), True)]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.3))
    for ax, (t, im, score) in zip(axes.ravel(), rows):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t + (f"  (F = {100 * fmeasure(im, gt):.1f})" if score else ""), loc="left")
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "binarize.png", dpi=220)
    plt.close(fig)
    return item.name


def _regions(small, interior, border, cfg):
    """Page regions of the learned map, one colour each, with their fitted quads (map_quads)."""
    _, pages, labels = map_candidates(interior, border, cfg)
    cols = [ORANGE, BLUE, (160, 214, 6), (111, 71, 239), (102, 209, 255)]
    img = (small * 0.45).astype(np.uint8)
    for k, p in enumerate(pages):
        m = labels == p.label
        img[m] = (0.45 * small[m] + 0.55 * np.array(cols[k % len(cols)])).astype(np.uint8)
    for k, p in enumerate(pages):
        cv2.polylines(img, [np.round(p.quad).astype(np.int32)], True, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.polylines(img, [np.round(p.quad).astype(np.int32)], True, cols[k % len(cols)], 3, cv2.LINE_AA)
    return img


def _cands_and_kept(scene, cfg):
    cands = find_candidates(scene, cfg)
    kept = [d.quad for d in classify_candidates(scene, cands, cfg) if d.accepted]
    img = scene.copy()
    for c in sorted(cands, key=lambda c: c.source == "map"):
        cv2.polylines(img, [np.round(c.quad).astype(np.int32)], True,
                      {"map": ORANGE, "hough": BLUE}.get(c.source, (255, 255, 255)), 7 if c.source == "map" else 3, cv2.LINE_AA)
    return img, cands, outline(scene, kept, w=9), kept


def fig_mapquads(cfg):
    """P8 on our desk photographs: before (classical + learned-map contours) and after (page regions)."""
    old = load_config(overrides=OLD)
    panels = []
    for name, tag, full in (("desk_a.jpg", "A", True), ("desk_b.jpg", "B", False)):
        scene = cv2.imread(str(DESK / name))
        c_old, n_old, k_old, kept_old = _cands_and_kept(scene, old)
        c_new, n_new, k_new, kept_new = _cands_and_kept(scene, cfg)
        if full:
            small, _ = _downscale(scene, int(cfg.detect.max_side))
            interior, border = predict_maps(small, cfg)
            regions = cv2.resize(_regions(small, interior, border, cfg), scene.shape[1::-1])
            panels += [(f"{tag} before: {len(n_old)} cand.", c_old), (f"{tag} before: kept {len(kept_old)}", k_old),
                       (f"{tag}: map as pages", regions), (f"{tag} after: {len(n_new)} cand.", c_new),
                       (f"{tag} after: kept {len(kept_new)}", k_new)]
        else:
            panels += [(f"{tag} before: kept {len(kept_old)}", k_old), (f"{tag} after: kept {len(kept_new)}", k_new)]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(rgb(im))
        ax.set_title(t, fontsize=6.5)
        ax.axis("off")
    fig.tight_layout(pad=0.3, w_pad=0.2)
    fig.savefig(OUT / "mapquads.png", dpi=220, bbox_inches="tight", pad_inches=0.03)   # keep the titles
    plt.close(fig)


def fig_dark(exp_json: Path):
    """Detection on darkened Wikimedia photos, with and without brightness correction."""
    res = json.load(open(exp_json))
    levels = sorted({r[0] for r in res}, reverse=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for norm, style, label in [("none", "-o", "no correction"), ("levels", "--s", "auto-levels"), ("clahe", ":^", "CLAHE")]:
        ys = [sum(r[3] for r in res if r[0] == k and r[1] == norm) for k in levels]
        ax.plot([100 * k for k in levels], ys, style, label=label, color={"none": "#c00", "levels": "#555", "clahe": "#999"}[norm], ms=4)
    tot = sum(r[4] for r in res if r[0] == levels[0] and r[1] == "none")
    ax.set_xscale("log")
    ax.set_xticks([100 * k for k in levels])
    ax.set_xticklabels([f"{100 * k:g}%" for k in levels])
    ax.invert_xaxis()
    ax.set_ylim(8, tot + 1)
    ax.set_xlabel("exposure (linear light)")
    ax.set_ylabel(f"pages found (of {tot})")
    ax.grid(alpha=.3)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "darkness.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    which = set(sys.argv[1:]) or {"real", "stages", "mapquads", "binarize", "dark"}
    if "real" in which:
        fig_real(cfg)
    if "stages" in which:
        fig_stages(cfg, ROOT / "data" / "synth" / "val" / "scenes" / "scene_010013.jpg")
    if "mapquads" in which:
        fig_mapquads(cfg)
    if "binarize" in which:
        print("DIBCO image:", fig_binarize(cfg))
    if "dark" in which:
        fig_dark(Path(sys.argv[0]).resolve().parent / "dark_exp.json")
    print("figures in", OUT)
