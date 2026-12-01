"""
docscan.data.crop_split -- a split whose documents run out of the photo (evaluation of P5).

    python -m docscan.data.crop_split --src data/synth/val --out data/synth/val_clip [--seed 0]

Synthetic scenes keep every object 95% inside the canvas, so pages cut by the photo edge (a common
phone shot, and a failure on real photos) are never tested. Each scene here is a crop of a source
scene (60-85% of each side) placed so that at least one document is cut by the new border while
keeping at least half of it in view; ground-truth quads are shifted (corners may lie outside the
image) and visible_fraction is multiplied by the share of the quad inside the crop. Templates are
shared with the source split through a symlink.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from ..geometry import quad_area
from ..io_utils import ensure_dir, read_image, read_json, write_json
from ..types import annotation_to_dict
from .annotations import list_annotations, load_annotation


def _inside(q: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    inter, _ = cv2.intersectConvexConvex(np.ascontiguousarray(q, np.float32), box)
    return float(inter) / max(quad_area(q), 1e-6)


def build(src: Path, out: Path, seed: int = 0, tries: int = 200) -> int:
    rng = np.random.default_rng(seed)
    ensure_dir(out / "scenes")
    ensure_dir(out / "annotations")
    if not (out / "templates").exists():
        os.symlink((src / "templates").resolve(), out / "templates")
    n = 0
    for f in list_annotations(src):
        ann = load_annotation(f)
        W, H = ann.width, ann.height
        docs = [o for o in ann.objects if o.kind == "document"]
        best = None
        for _ in range(tries):
            cw, ch = W * rng.uniform(0.6, 0.85), H * rng.uniform(0.6, 0.85)
            x0, y0 = rng.uniform(0, W - cw), rng.uniform(0, H - ch)
            fr = [_inside(o.quad, x0, y0, x0 + cw, y0 + ch) for o in docs]
            cut = [v for v in fr if 0.5 <= v <= 0.92]      # cut by the border, still mostly in view
            if cut and not any(0.05 < v < 0.5 for v in fr):  # no document left barely visible
                best = (x0, y0, cw, ch)
                break
        if best is None:
            continue
        x0, y0, cw, ch = (int(round(v)) for v in best)
        img = read_image(ann.image_path)[y0:y0 + ch, x0:x0 + cw]
        objs = []
        for o in ann.objects:
            fr = _inside(o.quad, x0, y0, x0 + cw, y0 + ch)
            if fr <= 0.0:
                continue
            o.quad = (o.quad - np.array([x0, y0], np.float32)).astype(np.float32)
            o.visible_fraction = float(o.visible_fraction * fr)
            objs.append(o)
        ann.objects, ann.width, ann.height = objs, cw, ch
        ann.image_path = f"scenes/{ann.scene_id}.jpg"
        cv2.imwrite(str(out / ann.image_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        d = annotation_to_dict(ann)
        write_json(out / "annotations" / f"{ann.scene_id}.json", d)
        n += 1
    man = read_json(src / "manifest.json") if (src / "manifest.json").exists() else {}
    write_json(out / "manifest.json", {**man, "n_scenes": n, "cropped_from": str(src), "crop_seed": seed})
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Crop a split so documents run out of the frame")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(build(Path(a.src), Path(a.out), a.seed), "scenes ->", a.out)
