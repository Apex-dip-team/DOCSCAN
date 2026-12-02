"""
docscan.collect -- the web app's own training / test photos (handheld pages, walls, ...). Owner: B.

Two split folders in the usual layout (scenes/, annotations/, manifest.json), labelled with the
labelling page (docscan.label):

    <root>/handheld_test     never trained on; the score the app reports
    <root>/handheld_train    extra --train split for the classifier and the learned map

Photos are grouped in sessions (one place / set of documents, e.g. "bedroom white wall"). A session
lives in ONE split only: shots of the same paper on the same wall in both splits would make the test
score measure memory, not detection (the DocCorner leak, again). The scene id is
"<session>__<nnn>", so the session of every photo is known without extra files.

    add_photo(root, split, session, data) -> scene id
    delete_photo(root, split, sid)
    summary(root)                         -> counts per split and session
"""
from __future__ import annotations

import re
import tempfile
import threading
from pathlib import Path
from typing import Dict

import cv2

from .io_utils import ensure_dir, read_image, read_json, write_json
from .label import MAX_SIDE, write_manifest

SPLITS = {"test": "handheld_test", "train": "handheld_train"}
_lock = threading.Lock()


class CollectError(ValueError):
    """A request the user can fix (bad session name, session already in the other split, ...)."""


def split_dir(root, split: str) -> Path:
    if split not in SPLITS:
        raise CollectError(f"split must be one of {sorted(SPLITS)}")
    return Path(root) / SPLITS[split]


def session_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    if not slug:
        raise CollectError("give the session a name, e.g. 'bedroom white wall'")
    return slug[:40]


def session_of(sid: str) -> str:
    return sid.split("__")[0]


def _sessions(folder: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for p in (folder / "scenes").glob("*.jpg") if (folder / "scenes").exists() else []:
        out[session_of(p.stem)] = out.get(session_of(p.stem), 0) + 1
    return out


def add_photo(root, split: str, session: str, data: bytes, name: str = "") -> str:
    """Store one photo (EXIF rotation applied, long side <= MAX_SIDE) in the split; returns its id."""
    folder, slug = split_dir(root, split), session_slug(session)
    other = [s for s in SPLITS if s != split][0]
    if slug in _sessions(split_dir(root, other)):
        raise CollectError(f"session '{slug}' already has photos in the {other} set; a session (same place, "
                           f"same documents) must stay in one set, or the test score is not honest")
    if not data:
        raise CollectError("empty upload")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "photo"
        p.write_bytes(data)
        try:
            img = read_image(p)
        except FileNotFoundError:
            raise CollectError("could not read that file as an image") from None
    h, w = img.shape[:2]
    sc = min(1.0, MAX_SIDE / max(h, w))
    if sc < 1.0:
        img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
    with _lock:
        ensure_dir(folder / "scenes")
        ensure_dir(folder / "annotations")
        used = [int(q.stem.split("__")[1]) for q in (folder / "scenes").glob(f"{slug}__*.jpg")
                if q.stem.split("__")[1].isdigit()]
        sid = f"{slug}__{max(used, default=0) + 1:03d}"
        cv2.imwrite(str(folder / "scenes" / f"{sid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        src_file = folder / "sources.json"
        sources = read_json(src_file) if src_file.exists() else {}
        sources[sid] = name or f"{sid}.jpg"
        write_json(src_file, sources)
        write_manifest(folder)
    return sid


def delete_photo(root, split: str, sid: str) -> None:
    folder = split_dir(root, split)
    if not re.fullmatch(r"[a-z0-9-]+__\d+", sid or ""):
        raise CollectError(f"unknown photo {sid!r}")
    img = folder / "scenes" / f"{sid}.jpg"
    if not img.exists():
        raise CollectError(f"unknown photo {sid!r}")
    with _lock:
        img.unlink()
        (folder / "annotations" / f"{sid}.json").unlink(missing_ok=True)
        src_file = folder / "sources.json"
        if src_file.exists():
            sources = read_json(src_file)
            sources.pop(sid, None)
            write_json(src_file, sources)
        write_manifest(folder)


def summary(root) -> Dict:
    out = {}
    for split in SPLITS:
        folder = split_dir(root, split)
        sessions: Dict[str, Dict] = {}
        n_pages = n_empty = 0
        for p in sorted((folder / "scenes").glob("*.jpg")) if (folder / "scenes").exists() else []:
            s = sessions.setdefault(session_of(p.stem), {"photos": 0, "labelled": 0, "ids": []})
            s["photos"] += 1
            s["ids"].append(p.stem)
            ann = folder / "annotations" / f"{p.stem}.json"
            if ann.exists():
                s["labelled"] += 1
                k = len(read_json(ann)["objects"])
                n_pages += k
                n_empty += k == 0
        out[split] = {"folder": str(folder), "photos": sum(s["photos"] for s in sessions.values()),
                      "labelled": sum(s["labelled"] for s in sessions.values()), "pages": n_pages,
                      "no_document": n_empty, "sessions": sessions}
    return out
