"""
docscan.data.midv -- Member A. Loader for the raw MIDV-500 (and MIDV-2019) download (PLAN A1.1).

PUBLIC (used only inside A's generator):
    index_midv(raw_root)                -> List[MidvDoc]     # one entry per document type
    rectified_template(midv_doc, rng)   -> np.ndarray (BGR)  # clean upright document image
    split_midv(docs, fracs, seed)       -> Dict[split, List[MidvDoc]]
    export_midv_real(raw_root, out_root, every_nth=3) -> Path   # A1.7 real-photo test split
CLI:
    python -m docscan.data.midv --download data/raw/midv500
    python -m docscan.data.midv --export-real --out data/midv_real/test
    python -m docscan.data.midv --export-real --split val --out data/midv_real/val   # dev set
    python -m docscan.data.midv --export-real --split train --out data/midv_real/train  # training photos

Expected layout (one folder per document type, e.g. after unzipping `01_alb_id.zip`):

    <raw_root>/.../01_alb_id/
        images/01_alb_id.tif            template image of the clean document
        images/<CLIP>/<CLIP>01_01.tif   video frames, CLIP in TS TA KS KA HS HA PS PA CS CA
        ground_truth/01_alb_id.json     {"quad": [[x,y] x4]} of the document in the template
        ground_truth/<CLIP>/<CLIP>01_01.json

Download: `python -m docscan.data.midv --download data/raw/midv500` (resumable, plain ftplib).
VERIFIED on the real download (2026-10-14; 36 doc types by 2026-10-19): templates ship as
`images/<doc_id>.tif` and ARE the clean document
(no border), and the template json holds per-field boxes ("field01", "photo", ...), not a document
quad, so the whole template image is used. Clips TS TA KS KA HS HA PS PA CS CA (T=table,
K=keyboard, H=hand, P=partial, C=clutter; S/A = Samsung / Apple), 30 `.tif` frames each, 1080x1920.
Frame GT is {"quad": [[x,y] x4]} in the document's OWN TL,TR,BR,BL order (it follows the card's
rotation). Each zip also carries a `videos/` folder that nothing here uses. Some GT json files are
malformed (the midv500 package mentions 29_irn_drvlic): `read_quad` returns None for those.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..geometry import quad_edge_lengths
from ..io_utils import read_json

log = logging.getLogger("docscan.data.midv")

_DOC_DIR = re.compile(r"^(\d{2})_([a-z]{3})_(\w+)$")

# All 50 MIDV-500 document types. The train/val/test split is computed over THIS list, so it
# does not change when only part of the dataset is on disk (a partial download must never move
# a document type into another split).
MIDV500_DOC_IDS = (
    "01_alb_id", "02_aut_drvlic_new", "03_aut_id_old", "04_aut_id", "05_aze_passport",
    "06_bra_passport", "07_chl_id", "08_chn_homereturn", "09_chn_id", "10_cze_id",
    "11_cze_passport", "12_deu_drvlic_new", "13_deu_drvlic_old", "14_deu_id_new", "15_deu_id_old",
    "16_deu_passport_new", "17_deu_passport_old", "18_dza_passport", "19_esp_drvlic", "20_esp_id_new",
    "21_esp_id_old", "22_est_id", "23_fin_drvlic", "24_fin_id", "25_grc_passport",
    "26_hrv_drvlic", "27_hrv_passport", "28_hun_passport", "29_irn_drvlic", "30_ita_drvlic",
    "31_jpn_drvlic", "32_lva_passport", "33_mac_id", "34_mda_passport", "35_nor_drvlic",
    "36_pol_drvlic", "37_prt_id", "38_rou_drvlic", "39_rus_internalpassport", "40_srb_id",
    "41_srb_passport", "42_svk_id", "43_tur_id", "44_ukr_id", "45_ukr_passport",
    "46_ury_passport", "47_usa_bordercrossing", "48_usa_passportcard", "49_usa_ssn82", "50_xpo_id",
)
_FRAME_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
_TEMPLATE_LONG_SIDE = (800, 1000)  # PLAN A1.1


@dataclass
class MidvDoc:
    """One MIDV document type (e.g. `01_alb_id`)."""
    doc_id: str
    country: str
    doc_type: str                               # "id", "passport", "drvlic", ...
    root: Path
    template_image: Optional[Path] = None
    template_gt: Optional[Path] = None
    clips: Dict[str, List[Tuple[Path, Path]]] = field(default_factory=dict)  # clip -> [(frame, gt)]


def _find_image(folder: Path, stem: str) -> Optional[Path]:
    for ext in _FRAME_EXTS:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def index_midv(raw_root) -> List[MidvDoc]:
    """Find every MIDV document folder under `raw_root` (sorted by doc_id; [] if none)."""
    raw_root = Path(raw_root)
    if not raw_root.exists():
        log.warning("MIDV root %s does not exist", raw_root)
        return []
    docs: Dict[str, MidvDoc] = {}
    for gt_dir in sorted(raw_root.rglob("ground_truth")):
        root = gt_dir.parent
        m = _DOC_DIR.match(root.name)
        if not gt_dir.is_dir() or not m or root.name in docs:
            continue
        img_dir = root / "images"
        doc = MidvDoc(doc_id=root.name, country=m.group(2), doc_type=m.group(3), root=root,
                      template_image=_find_image(img_dir, root.name),
                      template_gt=(gt_dir / f"{root.name}.json") if (gt_dir / f"{root.name}.json").exists() else None)
        for clip_gt in sorted(p for p in gt_dir.iterdir() if p.is_dir()):
            pairs = []
            for gj in sorted(clip_gt.glob("*.json")):
                fr = _find_image(img_dir / clip_gt.name, gj.stem)
                if fr is not None:
                    pairs.append((fr, gj))
            if pairs:
                doc.clips[clip_gt.name] = pairs
        docs[doc.doc_id] = doc
    if not docs:
        log.warning("no MIDV document folders found under %s", raw_root)
    return [docs[k] for k in sorted(docs)]


def split_midv(docs: Sequence[MidvDoc], fracs: Sequence[float] = (0.70, 0.15, 0.15),
               seed: int = 42) -> Dict[str, List[MidvDoc]]:
    """Fixed split by document TYPE (no leakage of a document across splits).

    The canonical MIDV-500 ids (plus any extra ids found, e.g. MIDV-2019) are shuffled with
    `seed` and cut 70/15/15, THEN filtered to the documents present: the assignment of a
    document type never depends on how much of the dataset has been downloaded."""
    by_id = {d.doc_id: d for d in docs}
    ids = sorted(set(MIDV500_DOC_IDS) | set(by_id))
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_tr = int(round(fracs[0] * len(ids)))
    n_va = int(round(fracs[1] * len(ids)))
    order = [ids[int(i)] for i in perm]
    parts = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}
    return {k: [by_id[i] for i in sorted(v) if i in by_id] for k, v in parts.items()}


def read_quad(gt_json: Path) -> Optional[np.ndarray]:
    """GT quad (4,2) float32 from a MIDV json, or None if missing / malformed."""
    try:
        q = np.asarray(read_json(gt_json)["quad"], dtype=np.float32).reshape(4, 2)
    except (KeyError, ValueError, OSError, TypeError):
        return None
    return q if np.all(np.isfinite(q)) else None


def _warp_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp the quad (document order TL,TR,BR,BL) to an upright rectangle."""
    e = quad_edge_lengths(quad)
    w, h = int(round(max(e[0], e[2]))), int(round(max(e[1], e[3])))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _fit_long_side(img: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Clamp the long side into [lo, hi] (deterministic: templates are stored once per doc)."""
    long_side = max(img.shape[:2])
    target = min(max(long_side, lo), hi)
    if target == long_side:
        return img
    s = target / long_side
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))),
                      interpolation=interp)


def _frame_fallback(doc: MidvDoc) -> Optional[np.ndarray]:
    """No template: warp the largest fully visible document from a table clip (clean condition)."""
    best, best_area = None, 0.0
    clips = [c for c in sorted(doc.clips) if c.startswith("T")] or sorted(doc.clips)
    for clip in clips:
        for frame_path, gt in doc.clips[clip]:
            q = read_quad(gt)
            if q is None:
                continue
            img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if not np.all((q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)):
                continue
            area = float(cv2.contourArea(q))
            if area > best_area:
                best, best_area = _warp_quad(img, q), area
    return best


def rectified_template(midv_doc: MidvDoc, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Clean upright document image (BGR), long side clamped into [800, 1000] px.

    Deterministic for a given document (the generator stores each template ONCE and it must
    be the exact image that was composited); `rng` is accepted for the frozen signature.
    Raises FileNotFoundError when neither a template nor a usable frame exists.
    """
    img = None
    if midv_doc.template_image is not None:
        img = cv2.imread(str(midv_doc.template_image), cv2.IMREAD_COLOR)
        q = read_quad(midv_doc.template_gt) if midv_doc.template_gt is not None else None
        if img is not None and q is not None:
            img = _warp_quad(img, q)
    if img is None:
        img = _frame_fallback(midv_doc)
    if img is None:
        raise FileNotFoundError(f"MIDV {midv_doc.doc_id}: no template image and no usable frame")
    return _fit_long_side(img, *_TEMPLATE_LONG_SIDE)


REAL_CLIPS = ("CS", "CA")  # the two "clutter" clips per document type (Samsung, Apple)
# Real photos for TRAINING: table, keyboard and hand clips only. The clutter clips (CS/CA) are the
# desk and props of the real val/test photos, so training on them (even for other document types)
# would teach the classifier that desk and inflate the real-photo scores. The "partial" clips (PS/PA)
# are left out too: checked by eye (2026-12-01), most PS and several PA clips were filmed on that
# same cluttered desk or with its props (sticky flags, highlighter, scissors, the printed page).
TRAIN_CLIPS = ("TS", "TA", "KS", "KA", "HS", "HA")
_DESK_CLIPS = REAL_CLIPS + ("PS", "PA")  # never in a training export


def _visible_in_frame(q: np.ndarray, w: int, h: int) -> float:
    """Fraction of the quad's area inside the frame (cards may be partly out of view)."""
    area = abs(float(cv2.contourArea(q.astype(np.float32))))
    if area < 1e-6:
        return 0.0
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], 1)
    return float(min(1.0, m.sum() / area))


def export_midv_real(raw_root, out_root, every_nth: int = 3, *, cfg=None,
                     clips: Optional[Sequence[str]] = None, max_side: int = 2000,
                     jpeg_quality: int = 95, split: str = "test") -> Path:
    """A1.7: real cluttered photos of the TEST-split document types (no leakage into training),
    written in the standard split layout (scenes/, annotations/, templates/, manifest.json), so the
    benchmark runs on it unchanged. One `document` object per frame: the MIDV GT quad (document's
    own corner order), tier T0, `visible_fraction` = fraction of the quad inside the frame, the
    shared MIDV template, `source="midv500/<doc>/<frame>"`. Frames over `max_side` are downscaled
    (quads too). Other paper visible in a frame is unlabelled, so it counts as a false positive.
    Resumable: finished frames are skipped.
    split="val": the same for the val-split types, a real-photo DEV set for tuning (the test
    photos stay untouched).
    split="train": real photos of the TRAIN-split types for training the classifier (one more
    `--train` folder). Only TRAIN_CLIPS by default; clutter clips are refused (see TRAIN_CLIPS).
    clips: None = REAL_CLIPS for val/test, TRAIN_CLIPS for train."""
    from ..config import load_config
    from ..io_utils import ensure_dir, write_json
    from ..types import CONTRACT_VERSION, SceneAnnotation, SceneObject, annotation_to_dict

    cfg = cfg or load_config()
    s = cfg.synth
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train|val|test, got {split!r}")
    if clips is None:
        clips = TRAIN_CLIPS if split == "train" else REAL_CLIPS
    clutter = sorted(set(clips) & set(_DESK_CLIPS))
    if split == "train" and clutter:
        raise ValueError(f"clips {clutter} (clutter / partial) share the desk of the real val/test photos: "
                         "not allowed in a training export")
    docs = split_midv(index_midv(raw_root), tuple(s.split_fracs), int(s.split_seed))[split]
    if not docs:
        raise FileNotFoundError(f"no {split}-split MIDV document types under {raw_root}")
    out = ensure_dir(out_root)
    for sub in ("scenes", "annotations", "templates/midv"):
        ensure_dir(out / sub)
    n, skipped = 0, 0
    for doc in docs:
        tpl_rel = f"templates/midv/{doc.doc_id}.png"
        if not (out / tpl_rel).exists():
            cv2.imwrite(str(out / tpl_rel), rectified_template(doc))
        for clip in clips:
            for k, (frame, gt) in enumerate(doc.clips.get(clip, [])):
                if k % max(1, every_nth):
                    continue
                sid = f"{doc.doc_id}_{frame.stem}"
                if (out / "annotations" / f"{sid}.json").exists():
                    n += 1
                    continue
                q = read_quad(gt)
                img = cv2.imread(str(frame), cv2.IMREAD_COLOR) if q is not None else None
                if img is None:
                    skipped += 1  # malformed GT json or unreadable frame
                    continue
                h, w = img.shape[:2]
                sc = min(1.0, max_side / max(h, w))
                if sc < 1.0:
                    img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
                    q = q * np.float32(sc)
                    h, w = img.shape[:2]
                cv2.imwrite(str(out / "scenes" / f"{sid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
                obj = SceneObject(obj_id=0, kind="document", subtype="id", quad=q.astype(np.float32), z_order=0,
                                  visible_fraction=_visible_in_frame(q, w, h),
                                  source=f"midv500/{doc.doc_id}/{frame.stem}", template_path=tpl_rel)
                ann = SceneAnnotation(scene_id=sid, image_path=f"scenes/{sid}.jpg", width=w, height=h,
                                      tier="T0", seed=0, objects=[obj])
                write_json(out / "annotations" / f"{sid}.json", annotation_to_dict(ann))  # last: marks done
                n += 1
    write_json(out / "manifest.json", {
        "version": "midv_real_v1", "split": split, "n_scenes": n, "seed_offset": 0,
        "config_hash": "", "contract_version": CONTRACT_VERSION, "clips": list(clips), "every_nth": int(every_nth),
        "midv_doc_ids": [d.doc_id for d in docs], "background_ids": [], "skipped_frames": skipped,
    })
    log.info("exported %d real frames of %d %s types (%d skipped) to %s", n, len(docs), split, skipped, out)
    return out


MIDV_FTP_HOST = "smartengines.com"
MIDV_FTP_DIR = "midv-500/dataset"


def _ftp_fetch(name: str, dst: Path, timeout: float = 60.0) -> Path:
    """Download <name>.zip into dst/<name>.zip.part, RESUMING a partial file (FTP REST), then
    rename to .zip once the size matches the server's. Plain ftplib: urllib's FTP handler
    (used by the midv500 package) fails on this server's "229 Extended Passive Mode" replies."""
    import ftplib
    part = dst / f"{name}.zip.part"
    with ftplib.FTP(MIDV_FTP_HOST, timeout=timeout) as ftp:
        ftp.login()
        ftp.cwd(MIDV_FTP_DIR)
        ftp.voidcmd("TYPE I")  # SIZE needs binary mode on some servers
        size = ftp.size(f"{name}.zip")
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have > size:  # corrupt leftover: start over
            part.unlink()
            have = 0
        if size is None or have < size:
            with open(part, "ab") as fh:
                ftp.retrbinary(f"RETR {name}.zip", fh.write, blocksize=1 << 16, rest=have or None)
    got = part.stat().st_size
    if size is not None and got != size:
        raise OSError(f"{name}: {got} of {size} bytes")
    final = dst / f"{name}.zip"
    part.replace(final)
    return final


def download_midv500(dst, attempts: int = 3) -> List[str]:
    """Resumable MIDV-500 download into `dst` (50 zips of ~650 MB from Smart Engines' FTP).

    Skips document folders that are already extracted; an interrupted zip continues where it
    stopped. Each file is tried `attempts` times; on the first file the server keeps refusing
    the function stops (the server has blocked us for days after a few GB) and returns the doc
    ids still missing, so a caller can wait and retry later."""
    import time
    import zipfile

    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in MIDV500_DOC_IDS:
        if (dst / name / "ground_truth").is_dir():
            continue
        for attempt in range(1, attempts + 1):
            try:
                zp = _ftp_fetch(name, dst)
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(dst)
                zp.unlink()
                log.info("MIDV %s ok", name)
                break
            except Exception as e:  # network errors come in many types (socket, ftplib, IOError)
                log.warning("MIDV %s attempt %d failed: %r", name, attempt, e)
                time.sleep(30 * attempt)
        else:
            break
    return [n for n in MIDV500_DOC_IDS if not (dst / n / "ground_truth").is_dir()]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="MIDV-500 helpers")
    ap.add_argument("--download", metavar="DST", help="resumable download into DST (e.g. data/raw/midv500)")
    ap.add_argument("--export-real", action="store_true", help="A1.7: real clutter frames of the test types")
    ap.add_argument("--raw-root", default="data/raw/midv500")
    ap.add_argument("--out", default="data/midv_real/test")
    ap.add_argument("--every-nth", type=int, default=3)
    ap.add_argument("--split", default="test", choices=("train", "val", "test"),
                    help="document types to export (val = real-photo dev set for tuning, "
                         "train = real training photos: table, keyboard and hand clips only)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if a.download:
        missing = download_midv500(a.download)
        print("all 50 documents present" if not missing else f"{len(missing)} still missing, first: {missing[0]}")
    elif a.export_real:
        from ..config import resolve_path
        print("wrote", export_midv_real(resolve_path(a.raw_root), resolve_path(a.out), a.every_nth,
                                            split=a.split))
    else:
        ap.print_help()
