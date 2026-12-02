"""
docscan.label -- a small local web app for labelling real photos. Owner: B.

    python -m docscan.label --photos data/raw/real_photos --out data/real/test [--port 8001] [--no-browser]

Copies the photos into a split folder (scenes/, annotations/, manifest.json, the same layout as
the synthetic and MIDV splits) and opens a page where you click the four corners of every page in
each photo. Each saved photo becomes one annotation file, so the benchmark scores the detector on
real photos unchanged:

    python -m docscan.eval.benchmark --split-root data/real/test --run-id real1 --no-ocr

Corners are clicked in the page's own order (top-left of the text first, then clockwise), which
the rectification metrics need. The detector's guesses are deliberately not shown while
labelling: starting from them would pull the labels towards the detector's mistakes.
Listens on localhost only. Labels are saved as you go; restarting continues where you left off.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from .data.annotations import list_annotations
from .data.synth import overlap_ratio
from .geometry import is_convex_quad, quad_area
from .io_utils import ensure_dir, read_json, write_json
from .types import CONTRACT_VERSION, DOC_SUBTYPES, SceneAnnotation, SceneObject, annotation_from_dict, annotation_to_dict

log = logging.getLogger("docscan.label")

PAGE = Path(__file__).with_name("label_page.html")
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MAX_SIDE = 2000              # photos are stored at most this large (as in the MIDV real split)
THUMB_SIDE = 160
# how much of a page the labeller says is visible -> visible_fraction. Below eval.min_visible_fraction
# (0.5) a page is optional: finding it is not required, and finding it is not a false positive.
VISIBILITY = {"full": 1.0, "most": 0.75, "little": 0.3}
_lock = threading.Lock()     # one write at a time (annotations + manifest)


class LabelError(ValueError):
    """A problem with what was sent (bad corners, unknown photo); shown to the user as is."""


# ----------------------------------------------------------------------------
# the split folder
# ----------------------------------------------------------------------------
def _scene_id(stem: str, taken: set) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "photo"
    sid, i = base, 2
    while sid in taken:
        sid, i = f"{base}_{i}", i + 1
    taken.add(sid)
    return sid


def import_photos(photos_dir, out_root, max_side: int = MAX_SIDE) -> List[str]:
    """Copy new photos from `photos_dir` into `out_root/scenes` as JPEGs (EXIF rotation applied,
    long side at most `max_side`). Photos already imported (same source name) are skipped, so
    this can be re-run after adding photos. Returns the scene ids imported now."""
    out = Path(out_root)
    ensure_dir(out / "scenes")
    ensure_dir(out / "annotations")
    sources_file = out / "sources.json"
    sources: Dict[str, str] = read_json(sources_file) if sources_file.exists() else {}  # scene id -> file name
    known, taken, new = set(sources.values()), set(sources), []
    for p in sorted(Path(photos_dir).iterdir()):
        if p.suffix.lower() not in PHOTO_EXTS or p.name in known:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)   # applies the EXIF orientation
        if img is None:
            log.warning("cannot read %s, skipped", p.name)
            continue
        h, w = img.shape[:2]
        sc = min(1.0, max_side / max(h, w))
        if sc < 1.0:
            img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        sid = _scene_id(p.stem, taken)
        cv2.imwrite(str(out / "scenes" / f"{sid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        sources[sid] = p.name
        new.append(sid)
    write_json(sources_file, sources)
    write_manifest(out)
    return new


def write_manifest(out_root) -> None:
    out = Path(out_root)
    anns = [annotation_from_dict(read_json(p)) for p in list_annotations(out)]
    write_json(out / "manifest.json", {
        "version": "real_v1", "split": "test", "n_scenes": len(anns), "seed_offset": 0, "config_hash": "",
        "contract_version": CONTRACT_VERSION, "n_documents": sum(len(a.objects) for a in anns),
        "tiers": {t: sum(a.tier == t for a in anns) for t in ("T0", "T1", "T2")},
        "midv_doc_ids": [], "background_ids": []})


def scene_tier(quads: List[np.ndarray]) -> str:
    """The generator's tier rule (overlap area / smaller page, PLAN 5.3), from the labelled pages:
    T0 no overlap (under 1%), T1 up to 20%, T2 above."""
    worst = max((overlap_ratio(a, b) for a, b in combinations(quads, 2)), default=0.0)
    return "T0" if worst < 0.01 else "T1" if worst <= 0.20 else "T2"


def page_quad(corners, w: int, h: int) -> np.ndarray:
    """Clicked corners -> the annotation quad. The first corner stays first (the page's top-left);
    the order is made clockwise on screen if it was clicked the other way round."""
    q = np.asarray(corners, np.float64)
    if q.shape != (4, 2) or not np.all(np.isfinite(q)):
        raise LabelError("each page needs exactly 4 corners")
    if np.any(q < -0.25 * max(w, h)) or np.any(q[:, 0] > w * 1.25) or np.any(q[:, 1] > h * 1.25):
        raise LabelError("a corner is far outside the photo")
    x, y = q[:, 0], q[:, 1]
    if float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) < 0:   # counter-clockwise on screen
        q = q[[0, 3, 2, 1]]
    q = q.astype(np.float32)
    if not is_convex_quad(q) or quad_area(q) < 1e-4 * w * h:
        raise LabelError("the corners don't make a proper four-sided page (clicked out of order?)")
    return q


def save_labels(out_root, sid: str, pages: List[dict], empty: bool = False) -> Optional[dict]:
    """Write the annotation of one photo. `pages`: [{"corners": [[x,y]*4], "subtype", "visibility"}].
    No pages and not `empty` removes the annotation (back to unlabelled); `empty` saves a photo
    that has no documents in it (anything found there is a false positive)."""
    out = Path(out_root)
    img_path = out / "scenes" / f"{sid}.jpg"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or not img_path.exists():
        raise LabelError(f"unknown photo {sid!r}")
    ann_path = out / "annotations" / f"{sid}.json"
    if not pages and not empty:
        with _lock:
            ann_path.unlink(missing_ok=True)
            write_manifest(out)
        return None
    h, w = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).shape[:2]
    objs = []
    for i, pg in enumerate(pages):
        sub, vis = pg.get("subtype", "note"), pg.get("visibility", "full")
        if sub not in DOC_SUBTYPES:
            raise LabelError(f"unknown kind {sub!r}")
        if vis not in VISIBILITY:
            raise LabelError(f"unknown visibility {vis!r}")
        objs.append(SceneObject(obj_id=i, kind="document", subtype=sub, quad=page_quad(pg.get("corners"), w, h),
                                z_order=0, visible_fraction=VISIBILITY[vis], source=f"real/{sid}"))
    for o in objs:   # more visible pages are taken to lie on top
        o.z_order = int(sum(p.visible_fraction < o.visible_fraction for p in objs))
    ann = SceneAnnotation(scene_id=sid, image_path=f"scenes/{sid}.jpg", width=w, height=h,
                          tier=scene_tier([o.quad for o in objs]), seed=0, objects=objs)
    with _lock:
        write_json(ann_path, annotation_to_dict(ann))
        write_manifest(out)
    return {"tier": ann.tier, "n_pages": len(objs)}


def load_labels(out_root, sid: str) -> Optional[dict]:
    """The saved pages of one photo in the page's format, or None if it is not labelled yet."""
    p = Path(out_root) / "annotations" / f"{sid}.json"
    if not p.exists():
        return None
    ann = annotation_from_dict(read_json(p))
    back = {v: k for k, v in VISIBILITY.items()}
    return {"empty": not ann.objects, "tier": ann.tier,
            "pages": [{"corners": o.quad.tolist(), "subtype": o.subtype,
                       "visibility": back.get(round(o.visible_fraction, 2), "full")} for o in ann.objects]}


def list_photos(out_root) -> List[dict]:
    out = Path(out_root)
    sources = read_json(out / "sources.json") if (out / "sources.json").exists() else {}
    rows = []
    for img in sorted((out / "scenes").glob("*.jpg")):
        sid, ann = img.stem, out / "annotations" / f"{img.stem}.json"
        n = len(read_json(ann)["objects"]) if ann.exists() else 0
        rows.append({"id": sid, "name": sources.get(sid, img.name), "done": ann.exists(), "n_pages": n})
    return rows


# ----------------------------------------------------------------------------
# the web app
# ----------------------------------------------------------------------------
def _thumb(path: Path) -> bytes:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    sc = THUMB_SIDE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def _photo(out: Path, sid: str) -> Path:
    p = out / "scenes" / f"{sid}.jpg"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or not p.exists():
        raise LabelError(f"unknown photo {sid!r}")
    return p


def route(method: str, path: str, body: bytes, out_root):
    """One request of the labelling page -> (status, body bytes, content type). `path` is relative to
    where the page is served ("" or "index.html" = the page), so the demo app can mount it under a
    prefix (/label/<split>/) and the page's relative URLs keep working."""
    out = Path(out_root)
    path = path.strip("/")
    js = lambda code, obj: (code, json.dumps(obj).encode(), "application/json")
    if method == "GET":
        try:
            if path in ("", "index.html"):
                return 200, PAGE.read_bytes(), "text/html; charset=utf-8"
            if path == "api/photos":
                return js(200, {"photos": list_photos(out), "out": str(out)})
            kind, _, sid = path.partition("/")
            if kind == "img":
                return 200, _photo(out, sid).read_bytes(), "image/jpeg"
            if kind == "thumb":
                return 200, _thumb(_photo(out, sid)), "image/jpeg"
            if kind == "labels":
                _photo(out, sid)
                return js(200, {"labels": load_labels(out, sid)})
            return 404, b"not found", "text/plain"
        except LabelError as e:
            return js(404, {"ok": False, "error": str(e)})
    kind, _, sid = path.partition("/")
    if method != "POST" or kind != "labels":
        return 404, b"not found", "text/plain"
    try:
        req = json.loads(body or b"{}")
        pages = req.get("pages") or []
        if not isinstance(pages, list):
            raise LabelError("pages must be a list")
        return js(200, {"ok": True, "saved": save_labels(out, sid, pages, empty=bool(req.get("empty")))})
    except (LabelError, json.JSONDecodeError, AttributeError) as e:
        return js(400, {"ok": False, "error": str(e)})
    except Exception as e:
        log.exception("save failed")
        return js(500, {"ok": False, "error": f"save failed: {type(e).__name__}: {e}"})


def make_server(host: str, port: int, out_root) -> ThreadingHTTPServer:
    out = Path(out_root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # keep the terminal quiet
            log.debug(fmt, *args)

        def _reply(self, method: str, body: bytes = b"") -> None:
            code, data, ctype = route(method, unquote(urlparse(self.path).path), body, out)
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._reply("GET")

        def do_POST(self):
            self._reply("POST", self.rfile.read(int(self.headers.get("Content-Length") or 0)))

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m docscan.label")
    ap.add_argument("--photos", default=None, help="folder of photos to add (optional on later runs)")
    ap.add_argument("--out", default="data/real/test", help="split folder the labels go to")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out = ensure_dir(a.out)
    if a.photos:
        print(f"imported {len(import_photos(a.photos, out))} new photos into {out}/scenes")
    else:
        ensure_dir(out / "scenes")
        ensure_dir(out / "annotations")
    srv = make_server(a.host, a.port, out)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{srv.server_port}/"
    print(f"docscan labeller running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
