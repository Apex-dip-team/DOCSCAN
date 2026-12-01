"""
docscan.data.doccorner -- real photos with document corners (DocCornerDataset) for the learned map.

    python -m docscan.data.doccorner --out data/raw/doccorner [--splits train val test]

DocCornerDataset (https://huggingface.co/datasets/mapo80/DocCornerDataset, "license: other": compiled
from MIDV-500 / MIDV-2019 / SmartDoc (research use) and Roboflow sets (see the card)) holds 48,265
real photos, ONE document quad per photo (corners as fractions of the image size, clockwise from
top-left) or a negative without a document (COCO). 11 GB of parquet: each file is downloaded,
every photo shrunk to SIDE px on its long side and re-encoded as JPEG, the parquet deleted, and the
next file fetched, so the disk never holds more than one raw file. Output per split:
    <out>/<split>_parts/<file>.npz   jpg (object array of bytes), corners (N,4,2) float32 in [0,1]
                                     (NaN for negatives), source (str prefix of the file name)
Resumable: finished files are listed in <out>/<split>.done.
Needs pyarrow (not a project dependency: pip install pyarrow, or point PYTHONPATH at it).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger("docscan.data.doccorner")

REPO = "https://huggingface.co/datasets/mapo80/DocCornerDataset"
SIDE = 512
_SPLIT_DIR = {"train": "train", "val": "val", "test": "test"}
_CORNERS = ("tl", "tr", "br", "bl")


def list_files(split: str) -> List[str]:
    url = f"https://huggingface.co/api/datasets/mapo80/DocCornerDataset/tree/main/{_SPLIT_DIR[split]}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return sorted(f["path"] for f in json.load(r) if f["path"].endswith(".parquet"))


def _download(path: str, dst: Path, attempts: int = 3) -> Path:
    for k in range(attempts):
        try:
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(f"{REPO}/resolve/main/{path}", tmp)
            tmp.rename(dst)
            return dst
        except OSError as e:
            log.warning("download %s failed (%s), retry %d", path, e, k + 1)
            time.sleep(5 * (k + 1))
    raise OSError(f"cannot download {path}")


def _shrink(img_bytes: bytes, side: int = SIDE, quality: int = 90):
    """Decoded, shrunk to `side` on the long side, re-encoded; None if it cannot be decoded."""
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 16:
        return None
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def convert_split(split: str, out: Path) -> int:
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / f"{split}.done"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    parts = out / f"{split}_parts"
    parts.mkdir(exist_ok=True)
    for path in list_files(split):
        name = Path(path).stem
        if name in done:
            continue
        raw = _download(path, out / f"{split}_{name}.parquet")
        t = pq.read_table(raw)
        jpg, corners, source = [], [], []
        for row in t.to_pylist():
            b = _shrink(row["image"]["bytes"])
            if b is None:
                continue
            jpg.append(b)
            if row["is_negative"]:
                corners.append(np.full((4, 2), np.nan, np.float32))
            else:
                corners.append(np.array([[row[f"corner_{c}_x"], row[f"corner_{c}_y"]] for c in _CORNERS], np.float32))
            fn = str(row["filename"])
            source.append(fn.rsplit("_", 1)[0] if "_" in fn else fn)
        np.savez(parts / f"{name}.npz", jpg=np.array(jpg, dtype=object), corners=np.stack(corners),
                 source=np.array(source))
        raw.unlink()  # the raw parquet is never kept
        done.add(name)
        done_file.write_text("\n".join(sorted(done)))
        log.info("%s %s: %d photos", split, name, len(jpg))
    return len(load_split(out, split)[0])


def load_split(out, split: str):
    """(jpg bytes list, corners (N,4,2) fractions or NaN, source names) of a converted split
    (read from its per-file parts, so the data is never stored twice)."""
    zs = [np.load(f, allow_pickle=True) for f in sorted((Path(out) / f"{split}_parts").glob("*.npz"))]
    if not zs:
        raise FileNotFoundError(f"no converted {split} files under {out}")
    return (list(np.concatenate([z["jpg"] for z in zs])), np.concatenate([z["corners"] for z in zs]),
            np.concatenate([z["source"] for z in zs]))


def render_targets_quad(corners_frac: np.ndarray, w: int, h: int, border_px: int = 2):
    """Interior / border targets (uint8 {0,1}) for ONE document quad given as fractions (or a
    negative: NaN corners -> empty targets). Same meaning as docseg.render_targets."""
    inter = np.zeros((h, w), np.uint8)
    border = np.zeros((h, w), np.uint8)
    if np.all(np.isfinite(corners_frac)):
        q = np.round(corners_frac * np.array([w, h], np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(inter, [q], 1)
        cv2.polylines(border, [q], True, 1, max(1, border_px), cv2.LINE_8)
    return inter, border


# ----------------------------------------------------------------------------
# export as a standard split (scenes/, annotations/, manifest.json) for train_cascade / benchmark
# ----------------------------------------------------------------------------
# MIDV-500 / MIDV-2019 frames are ALWAYS left out: the converted data keeps only the source prefix
# ("midv500"), not the card type or the clip, so frames of our MIDV test types and of the CA/CS
# clutter setups (the real test photos) cannot be told apart. MIDV enters training only through
# midv.py's own export, which knows the types and setups.
# Two Roboflow ID sets re-share MIDV-500 clutter frames: a thumbnail check against the CA/CS frames of
# our val + test card types (2026-12-01) found 167 matches, nearly all exact copies in id_detections,
# and id_card_skew holds the same frames warped / re-contrasted (0.84-0.89, below any safe per-photo
# threshold). Both sources are therefore left out whole, like MIDV itself.
ALWAYS_EXCLUDED = ("midv", "id_detections", "id_card_skew")
# Left out by default (export_scenes(exclude_extra=())) to include them): the synthetic scenes treat
# books as distractors, and DocCorner labels an open book sometimes as one page, sometimes as the
# whole spread.
DEFAULT_EXTRA_EXCLUDED = ("book_",)
NEGATIVE_SOURCES = ("negative_coco",)
_SUBTYPE_RULES = (  # first match wins, on the lower-case source name
    (("business_card",), "card"),
    (("id_", "idcard", "card_corner", "card_4_class", "passport", "ktp"), "id"),
    (("receipt", "bill", "invoice", "segrec"), "receipt"),
)


def doc_subtype(source: str) -> str:
    """DOC_SUBTYPES entry for a DocCorner source name (only used in per-subtype reports)."""
    s = source.lower()
    for keys, sub in _SUBTYPE_RULES:
        if any(k in s for k in keys):
            return sub
    return "note"


def _visible_frac(q: np.ndarray, w: int, h: int) -> float:
    area = abs(float(cv2.contourArea(q.astype(np.float32))))
    if area <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(q.astype(np.float32),
                                         np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return float(min(1.0, inter / area))


def _thumb(jpg: bytes, side: int = 24) -> np.ndarray:
    g = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    t = cv2.resize(g, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    return t


def _unit(t: np.ndarray) -> np.ndarray:
    v = t.ravel() - t.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def near_duplicates(root, split: str, ref_split: str = "train", thresh: float = 0.9,
                    chunk: int = 4000) -> np.ndarray:
    """Best similarity of every photo of `split` with any photo of `ref_split` (correlation of 24x24
    grey thumbnails, max over the 8 flips / quarter turns). DocCorner's splits are NOT disjoint:
    about a quarter of the test photos are byte-for-byte the same as a train photo (checked by eye,
    2026-12-01), more are the same scene re-shot. Returns the (N,) similarities; >= thresh counts as
    a duplicate. A lower bound: crops and colour changes are not caught."""
    jq, _, _ = load_split(root, split)
    jr, _, _ = load_split(root, ref_split)
    R = np.stack([_unit(_thumb(b)) for b in jr])
    best = np.full(len(jq), -1.0, np.float32)
    Q = [_thumb(b) for b in jq]
    for k in range(8):  # dihedral variants of the query thumbnails
        V = np.stack([_unit(np.rot90(np.fliplr(t) if k >= 4 else t, k % 4)) for t in Q])
        for s in range(0, len(R), chunk):
            best = np.maximum(best, (V @ R[s:s + chunk].T).max(1))
    return best


def export_scenes(root, split: str, out_root, n: Optional[int] = None, seed: int = 0,
                  exclude_extra: Sequence[str] = DEFAULT_EXTRA_EXCLUDED, min_area_frac: float = 0.002,
                  dedupe_against: Optional[str] = None, dup_thresh: float = 0.9) -> Path:
    """Write converted DocCorner photos of `split` as a standard split folder (the layout of the
    synthetic and MIDV splits), so train_cascade can use it as one more `--train` folder and the
    benchmark can score on it unchanged.

    Each photo becomes one T0 scene: a photo with a labelled document gets ONE `document` object
    (its quad in pixels, corners as labelled: TL, TR, BR, BL in the photo's frame, NOT necessarily
    the text's own order, so upright / rectification metrics on these splits mean little;
    `visible_fraction` = share of the quad inside the photo); a COCO negative gets no object, so all
    its candidates are negatives. Any OTHER document in a photo is unlabelled and becomes a
    negative too (label noise; DocCorner has one labelled document per photo).
    Left out: MIDV frames (always), `exclude_extra` sources, labels that are not a convex quad of at
    least `min_area_frac` of the photo. `n`: a seeded random subset of what is left (None = all).
    `dedupe_against`: also leave out photos with a near-duplicate in that split (see near_duplicates);
    use dedupe_against="train" for every val / test export once DocCorner train is used in training.
    Photos are written as stored by convert_split (long side SIDE px). Resumable."""
    from ..geometry import is_convex_quad, quad_area
    from ..io_utils import ensure_dir, write_json
    from ..types import CONTRACT_VERSION, SceneAnnotation, SceneObject, annotation_to_dict

    jpg, corners, source = load_split(root, split)
    if dedupe_against is not None and dedupe_against == split:
        raise ValueError("dedupe_against must be another split")
    dup = near_duplicates(root, split, dedupe_against) >= dup_thresh if dedupe_against else np.zeros(len(jpg), bool)
    excluded = tuple(ALWAYS_EXCLUDED) + tuple(exclude_extra)
    keep, dropped = [], {"excluded_source": 0, "bad_label": 0, "unreadable_image": 0, "near_duplicate": 0}
    for i, s in enumerate(source):
        s = str(s).lower()
        c = corners[i]
        if any(s.startswith(e) for e in excluded):
            dropped["excluded_source"] += 1
        elif dup[i]:
            dropped["near_duplicate"] += 1
        elif np.all(np.isfinite(c)) and not (is_convex_quad(c) and quad_area(c) >= min_area_frac):
            dropped["bad_label"] += 1   # checked in fractions (before the subset), the photo size does not matter
        else:
            keep.append(i)
    if n is not None and n < len(keep):
        keep = sorted(np.random.default_rng(seed).choice(keep, n, replace=False).tolist())
    out = ensure_dir(out_root)
    ensure_dir(out / "scenes")
    ensure_dir(out / "annotations")
    n_doc = n_neg = 0
    for i in keep:
        src = str(source[i])
        sid = f"dc_{split}_{i:05d}"
        ann_path = out / "annotations" / f"{sid}.json"
        is_neg = any(src.lower().startswith(p) for p in NEGATIVE_SOURCES) or not np.all(np.isfinite(corners[i]))
        if ann_path.exists():
            n_neg += is_neg
            n_doc += not is_neg
            continue
        img = cv2.imdecode(np.frombuffer(jpg[i], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            dropped["unreadable_image"] += 1
            continue
        h, w = img.shape[:2]
        objects = []
        if not is_neg:
            q = (corners[i] * np.array([w, h], np.float32)).astype(np.float32)
            objects.append(SceneObject(obj_id=0, kind="document", subtype=doc_subtype(src), quad=q, z_order=0,
                                       visible_fraction=_visible_frac(q, w, h), source=f"doccorner/{src}/{i}"))
        (out / "scenes" / f"{sid}.jpg").write_bytes(bytes(jpg[i]))  # as stored: no second JPEG pass
        ann = SceneAnnotation(scene_id=sid, image_path=f"scenes/{sid}.jpg", width=w, height=h, tier="T0",
                              seed=int(i), objects=objects)
        write_json(ann_path, annotation_to_dict(ann))  # last: marks the photo done
        n_neg += is_neg
        n_doc += not is_neg
    write_json(out / "manifest.json", {
        "version": "doccorner_v1", "split": split, "n_scenes": n_doc + n_neg, "n_with_document": n_doc,
        "n_negative": n_neg, "seed_offset": 0, "subset_seed": seed, "subset_n": n, "config_hash": "",
        "contract_version": CONTRACT_VERSION, "excluded_sources": list(excluded), "dropped": dropped,
        "dedupe_against": dedupe_against, "dup_thresh": float(dup_thresh) if dedupe_against else None,
        "background_ids": [],
    })
    log.info("exported %d DocCorner %s photos (%d with a document, %d negatives; dropped %s) to %s",
             n_doc + n_neg, split, n_doc, n_neg, dropped, out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download + shrink DocCornerDataset (real photos, one quad each), "
                                             "or export a converted split as scenes/annotations (--export)")
    ap.add_argument("--out", default="data/raw/doccorner", help="converted dataset folder")
    ap.add_argument("--splits", nargs="+", default=["val", "train", "test"])
    ap.add_argument("--export", default=None, metavar="DIR",
                    help="write the (single) --splits split as a standard split folder into DIR")
    ap.add_argument("--n", type=int, default=None, help="--export: seeded random subset of this many photos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-books", action="store_true", help="--export: keep the book_* sources")
    ap.add_argument("--dedupe-against", default=None, metavar="SPLIT",
                    help="--export: drop photos with a near-duplicate in SPLIT (use 'train' for val/test exports)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.export:
        if len(a.splits) != 1:
            ap.error("--export takes exactly one split, e.g. --splits train")
        print(export_scenes(a.out, a.splits[0], a.export, n=a.n, seed=a.seed,
                            exclude_extra=() if a.include_books else DEFAULT_EXTRA_EXCLUDED,
                            dedupe_against=a.dedupe_against))
    else:
        for sp in a.splits:
            print(sp, convert_split(sp, Path(a.out)), "photos")
