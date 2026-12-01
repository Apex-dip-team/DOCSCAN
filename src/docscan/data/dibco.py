"""
Member B owns this file.  Loader + degradation tools for DIBCO.

PUBLIC CONTRACT (used only by B):
    list_dibco(root, years=None)  -> List[DibcoItem]     # (name, year, img_path, gt_path)
    load_dibco(item)              -> (gray uint8, gt uint8 {0,255} with 0=ink)
    degrade_illumination(gray, rng, severity) -> gray    # synthetic shadows / gradients

Expected layout: one folder per year under the root, named so it contains the year
(e.g. data/raw/dibco/2009/, DIBCO2011/, H-DIBCO2016/). Inside, anything goes: every image is
paired with its ground truth by name ("12.bmp" + "12_gt.bmp", "H01.tif" + "H01_estGT.tiff",
or the same name inside a folder whose name has a "GT" part). Skeleton ground truths
("H01_skelGT") are recognised and not mistaken for images. Unpaired files are skipped with a warning.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from ..io_utils import read_gray

log = logging.getLogger("docscan.data.dibco")

IMG_EXT = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}
_GT_TOKEN = re.compile(r"(?:[_\-\s.]?(?:est)?gt)$|^gt[_\-\s.]", re.IGNORECASE)
_SKEL_TOKEN = re.compile(r"[_\-\s.]?skel(?:eton)?[_\-\s.]?gt$", re.IGNORECASE)   # 2010: H01_skelGT


@dataclass(frozen=True)
class DibcoItem:
    name: str
    year: int
    img_path: Path
    gt_path: Path


def _year_of(name: str) -> Optional[int]:
    """2009..2019 from a folder name: '2011', 'DIBCO2011', 'H-DIBCO2016', 'dibco_13' ..."""
    m = re.search(r"(20[01]\d)", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(?<!\d)(09|1\d)(?!\d)", name)
    return 2000 + int(m.group(1)) if m else None


def _key(path: Path) -> str:
    """Name with any ground-truth marker removed, so an image and its GT get the same key."""
    return _GT_TOKEN.sub("", _SKEL_TOKEN.sub("", path.stem)).lower()


def _is_gt_dir(name: str) -> bool:
    """'gt', 'GT', 'ground_truth', 'GTimages', 'DIBCO2009-GT-Test-images_handwritten', ..."""
    for tok in re.split(r"[^a-z0-9]+", name.lower()):
        if tok in ("gt", "gts", "groundtruth") or (tok.startswith("gt") and tok[2:].isalpha()):
            return True
    return "ground" in name.lower() and "truth" in name.lower()


def _kind(path: Path, ydir: Path) -> str:
    """'skel' (skeleton GT, for the pseudo-F-measure), 'gt' or 'img'."""
    if _SKEL_TOKEN.search(path.stem):
        return "skel"
    if _GT_TOKEN.search(path.stem) or any(_is_gt_dir(d) for d in path.relative_to(ydir).parts[:-1]):
        return "gt"
    return "img"


def list_dibco(root, years: Optional[Iterable[int]] = None) -> List[DibcoItem]:
    """Every (image, ground truth) pair under root, sorted by (year, name)."""
    root = Path(root)
    wanted = set(int(y) for y in years) if years is not None else None
    items: List[DibcoItem] = []
    if not root.is_dir():
        return items
    for ydir in sorted(p for p in root.iterdir() if p.is_dir()):
        year = _year_of(ydir.name)
        if year is None or (wanted is not None and year not in wanted):
            continue
        found: Dict[str, Dict[str, Path]] = {"img": {}, "gt": {}, "skel": {}}
        for f in sorted(ydir.rglob("*")):
            if f.suffix.lower() not in IMG_EXT or not f.is_file():
                continue
            kind, key = _kind(f, ydir), _key(f)
            if key in found[kind]:  # never let one file silently replace another
                log.warning("DIBCO %s: %s and %s both look like the %s of %r; keeping the first",
                            year, found[kind][key].name, f.name, kind, key)
                continue
            found[kind][key] = f
        imgs, gts = found["img"], found["gt"]
        for k in sorted(imgs):
            if k in gts:
                items.append(DibcoItem(name=f"{year}/{k}", year=year, img_path=imgs[k], gt_path=gts[k]))
            else:
                log.warning("DIBCO %s: no ground truth for %s", year, imgs[k].name)
    # folder names don't sort by year ("2013" < "DIBCO2011"), so sort the result explicitly
    return sorted(items, key=lambda i: (i.year, i.name))


def load_dibco(item: DibcoItem) -> Tuple[np.ndarray, np.ndarray]:
    """(gray, gt): uint8, same shape; gt in {0, 255} with 0 = ink."""
    gray = read_gray(item.img_path)
    gt = read_gray(item.gt_path)
    if gt.shape != gray.shape:
        raise ValueError(f"{item.name}: image {gray.shape} and ground truth {gt.shape} differ in size")
    gt = np.where(gt > 127, 255, 0).astype(np.uint8)
    if np.mean(gt == 0) > 0.5:
        gt = 255 - gt  # stored the other way round: ink is always the minority
    return gray, gt


def fade_ink(gray: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Faded print (an old thermal receipt): ink contrast cut to 25-40% (60-75% gone at strength 1),
    a light blur and sensor noise. The ground truth is unchanged."""
    keep = 1.0 - (0.6 + 0.15 * rng.random()) * float(np.clip(strength, 0.0, 1.0))
    g = 255.0 - (255.0 - gray.astype(np.float32)) * keep
    g = cv2.GaussianBlur(g, (0, 0), 0.7) + rng.normal(0, 3.0, g.shape).astype(np.float32)
    return np.clip(g, 0, 255).astype(np.uint8)


def degrade_illumination(gray: np.ndarray, rng: np.random.Generator, severity: float = 1.0) -> np.ndarray:
    """Multiply the page by a smooth lighting field: a linear gradient, one or two dark blobs
    and one blurred hard-edged cast shadow. severity in [0, 1] sets how dark the darkest spot
    gets (field minimum 1 - depth, depth from 0.3 to 0.8). Same rng seed, same result."""
    h, w = gray.shape
    depth = 0.3 + 0.5 * float(np.clip(severity, 0.0, 1.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(h - 1, 1)
    xx /= max(w - 1, 1)

    ang = rng.uniform(0, 2 * np.pi)                      # gradient, darkest along a random direction
    t = (np.cos(ang) * xx + np.sin(ang) * yy)
    t = (t - t.min()) / max(float(t.max() - t.min()), 1e-6)
    field = 1.0 - rng.uniform(0.4, 1.0) * depth * t
    for _ in range(int(rng.integers(1, 3))):             # soft dark blobs
        cy, cx, s = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.15, 0.35)
        field *= 1.0 - rng.uniform(0.5, 1.0) * depth * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    # cast shadow: a random polygon cut in from one side, blurred so its edge is soft but visible
    pts = np.stack([rng.uniform(-0.2, 0.6, 4) * w, rng.uniform(-0.2, 1.2, 4) * h], axis=1)
    if rng.random() < 0.5:
        pts[:, 0] = w - pts[:, 0]
    mask = np.zeros((h, w), np.float32)
    cv2.fillPoly(mask, [cv2.convexHull(pts.astype(np.int32))], 1.0)
    sigma = max(1.0, 0.01 * max(h, w))
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    field *= 1.0 - rng.uniform(0.3, 0.7) * depth * mask
    field = np.maximum(field, 1.0 - depth)
    return np.clip(gray.astype(np.float32) * field, 0, 255).astype(np.uint8)
