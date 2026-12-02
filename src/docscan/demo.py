"""
docscan.demo -- a small local web app for trying the pipeline on your own photos. Owner: B.

    python -m docscan.demo [--port 8000] [--config path.yaml] [--no-browser] [--samples DIR]
                           [--host 0.0.0.0]   # also reachable from a phone on the same Wi-Fi

Opens a page in the browser: drop a photo (or take one with a phone), see every outline the
detector considered and, for each accepted document, the straightened page, the lighting-corrected
page and the black-and-white page (every binarization method). Outlines can be dragged, removed or
drawn by hand and the back half of the pipeline re-run on them. Pages can be read with Tesseract
(/api/ocr) and saved together as one PDF (built in the page). --samples DIR shows the photos in DIR
as one-click examples. Uses only the standard library's HTTP server and listens on localhost
unless --host says otherwise; photos are processed in a temporary folder and not kept.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import tempfile
import time
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from .config import load_config, resolve_path
from .geometry import order_quad
from .io_utils import read_image, read_json
from .pipeline import process_scene
from .detect.features import feature_names
from .quality import page_hints, page_quality, photo_hints, white_background_hint
from . import collect, label
from .types import Detection

log = logging.getLogger("docscan.demo")

PAGE = Path(__file__).with_name("demo_page.html")
MAX_UPLOAD_MB = 40
PREVIEW_SIDE = 1600          # the scene preview the page draws outlines on and takes clicks on
SAMPLE_THUMB_SIDE = 480      # sample photos are listed as thumbnails this big
SAMPLE_BANNER_SIDE = 1400    # ... and the featured one this big (?big=1)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_lock = threading.Lock()     # one scan at a time: keeps memory at one photo's worth


class ScanError(ValueError):
    """A problem with the request (bad image, bad corners); shown to the user as is."""


def _data_url(img: np.ndarray, png: bool = False) -> str:
    ok, buf = cv2.imencode(".png" if png else ".jpg", img, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("image encoding failed")
    return ("data:image/png;base64," if png else "data:image/jpeg;base64,") + base64.b64encode(buf).decode()


def _manual_detections(quads: Sequence[Sequence[Sequence[float]]], w: int, h: int) -> List[Detection]:
    dets = []
    for i, q in enumerate(quads):
        q = np.asarray(q, np.float32)
        if q.shape != (4, 2) or not np.all(np.isfinite(q)):
            raise ScanError("each page needs exactly 4 corners")
        if np.any(q < -0.05 * max(w, h)) or np.any(q[:, 0] > 1.05 * w) or np.any(q[:, 1] > 1.05 * h):
            raise ScanError("a corner is outside the photo")
        # pipeline contract labels; the page reports these pages as marked by hand
        dets.append(Detection(det_id=i, quad=order_quad(q), score=1.0, accepted=True,
                              decided_by="heuristic", source="contour", contour=None, quad_fit=1.0))
    return dets


def _decode(data: bytes) -> np.ndarray:
    if not data:
        raise ScanError("empty upload")
    with tempfile.TemporaryDirectory(prefix="docscan_demo_") as tmp:
        photo = Path(tmp) / "photo"
        photo.write_bytes(data)
        try:
            return read_image(photo)
        except FileNotFoundError:
            raise ScanError("could not read that file as an image") from None


def scan_bytes(data: bytes, cfg, quads: Optional[list] = None) -> Dict:
    """Run the pipeline on one encoded image. `quads` (corner lists in original photo pixels)
    replace the detector. Returns everything the page shows, images as data URLs."""
    if not data:
        raise ScanError("empty upload")
    with tempfile.TemporaryDirectory(prefix="docscan_demo_") as tmp:
        photo = Path(tmp) / "photo"
        photo.write_bytes(data)
        try:
            scene = read_image(photo)    # same reader as the pipeline, so EXIF rotation matches
        except FileNotFoundError:
            raise ScanError("could not read that file as an image (JPEG, PNG, BMP or TIFF; "
                            "iPhone HEIC photos need converting first)") from None
        h, w = scene.shape[:2]
        override = _manual_detections(quads, w, h) if quads is not None else None

        docs: List[Dict] = []
        primary = str(cfg.binarize.primary)

        def keep(det, rect, enh, bins):
            b = bins.get(primary) or next(iter(bins.values()))
            docs.append({"det_id": int(det.det_id),
                         "size": [int(rect.image.shape[1]), int(rect.image.shape[0])],
                         "quality": page_quality(rect.image, enh.gray, b.binary),
                         "images": {"rectified": _data_url(rect.image), "gray": _data_url(enh.gray, png=True),
                                    **{f"bin_{m}": _data_url(b.binary, png=True) for m, b in bins.items()}}})

        res = process_scene(photo, cfg, Path(tmp) / "out", detections_override=override,
                            save_images=False, on_doc=keep, save_features=True)
        meta = read_json(Path(res.out_dir) / "result.json")
        doc_times = {r.det_id: r.timings_s for r in res.docs}
        sx, sy = meta["scene_scale"]
        dets = read_json(Path(res.out_dir) / "detections.json")

    for d in dets:   # processed frame -> original photo pixels
        d["quad"] = (np.asarray(d["quad"]) / [sx, sy]).round(1).tolist()
    by_id = {d["det_id"]: d for d in dets}
    for doc in docs:
        doc.update({k: by_id[doc["det_id"]][k] for k in ("quad", "score", "decided_by", "source")})
        doc["timings"] = {k: round(v, 3) for k, v in doc_times.get(doc["det_id"], {}).items()}
    docs.sort(key=lambda doc: (doc["quad"][0][1], doc["quad"][0][0]))   # reading order, roughly
    hints = photo_hints(w, h)
    if not docs and quads is None:
        hints += white_background_hint(scene, cfg)
    for i, doc in enumerate(docs):
        hints += page_hints(doc["quality"], i + 1)
    stages: Dict[str, float] = {"detect": res.timings_s.get("detect", 0.0)}
    if "overlap" in res.timings_s:
        stages["overlap"] = res.timings_s["overlap"]
    for t in doc_times.values():
        for k, v in t.items():
            stages[k] = stages.get(k, 0.0) + v

    s = min(1.0, PREVIEW_SIDE / max(h, w))
    preview = cv2.resize(scene, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else scene
    return {"ok": True, "mode": "manual" if quads is not None else "auto",
            "photo": {"w": w, "h": h}, "preview": _data_url(preview), "preview_scale": s,
            "n_candidates": res.n_candidates, "n_accepted": res.n_accepted,
            "detections": [{**{k: d[k] for k in ("det_id", "quad", "score", "accepted", "decided_by", "source", "quad_fit")},
                            "features": [round(v, 4) for v in d.get("features", [])]} for d in dets],
            "feature_names": list(feature_names(cfg)) if quads is None else [],
            "docs": docs, "binarize_methods": list(cfg.binarize.methods),
            "primary_method": primary, "hints": hints, "binarize_params": _binarize_params(cfg),
            "timings": {k: round(v, 3) for k, v in stages.items()},
            "thresholds": {"reject_lo": float(cfg.cascade.ml.reject_lo), "accept_hi": float(cfg.cascade.ml.accept_hi),
                           "dl_accept": float(cfg.cascade.dl.accept_thresh),
                           "map_trust": bool(getattr(getattr(cfg.cascade, "map_trust", None), "enabled", False))},
            "time_s": round(res.timings_s["total"], 2)}


_REGION_COLORS = np.array([(26, 140, 255), (240, 201, 76), (160, 214, 6), (111, 71, 239), (102, 209, 255),
                           (229, 93, 155), (249, 187, 0), (181, 91, 241)], np.uint8)   # BGR; the first is the page's orange


def _regions_image(small: np.ndarray, interior: np.ndarray, border: np.ndarray, cfg) -> Dict:
    """The learned map read as separate pages (detect/map_quads.py): each page region in its own
    colour, with the four-sided outline fitted to it."""
    from .detect.map_quads import map_candidates
    _, pages, labels = map_candidates(interior, border, cfg)
    over = (small * 0.45).astype(np.uint8)
    for k, p in enumerate(pages):
        m = labels == p.label
        over[m] = (0.45 * small[m] + 0.55 * _REGION_COLORS[k % len(_REGION_COLORS)]).astype(np.uint8)
    lw = max(2, int(round(max(small.shape[:2]) / 300)))
    for k, p in enumerate(pages):
        q = np.round(p.quad).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(over, [q], True, (255, 255, 255), lw + 2, cv2.LINE_AA)
        cv2.polylines(over, [q], True, tuple(int(v) for v in _REGION_COLORS[k % len(_REGION_COLORS)]), lw, cv2.LINE_AA)
    return {"image": _data_url(over), "n": len(pages), "n_confident": sum(p.confident for p in pages)}


def explain_bytes(data: bytes, cfg) -> Dict:
    """What the candidate search sees (detect/candidates.py), for the page's under-the-hood view:
    the edge maps on the downscaled photo and the learned document map, as images."""
    from .detect.candidates import _downscale, edge_maps, preprocess
    from .detect.docseg import predict_maps
    scene = _decode(data)
    d = cfg.detect
    small, _ = _downscale(scene, int(d.max_side))
    t = time.perf_counter()
    gray, _ = preprocess(small, int(d.max_side), int(d.blur_ksize))
    maps = edge_maps(gray, cfg, small_bgr=small)
    t_edges = time.perf_counter() - t
    names = ["canny", "canny_strong", "gradient"] + (["text_free"] if d.text_free.enabled else []) + ["paper"]
    out = [{"key": k, "image": _data_url(255 - m, png=True)} for k, m in zip(names, maps)]   # ink on paper
    learned = None
    if bool(getattr(d.learned, "enabled", False)):
        t = time.perf_counter()
        pm = predict_maps(small, cfg)
        if pm is not None:
            interior, border = pm
            heat = cv2.applyColorMap((np.clip(interior, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            a = (0.75 * np.clip(interior, 0, 1))[..., None]            # photo untouched where no page is seen
            over = (small * (1 - a) + heat * a).astype(np.uint8)
            over[border >= float(d.learned.border_thresh)] = (255, 255, 255)
            learned = {"image": _data_url(over), "time_s": round(time.perf_counter() - t, 3)}
            mq = getattr(d.learned, "map_quads", None)
            if mq is not None and bool(mq.enabled):
                learned["regions"] = _regions_image(small, interior, border, cfg)
    return {"ok": True, "size": [int(small.shape[1]), int(small.shape[0])], "maps": out,
            "edges_time_s": round(t_edges, 3), "learned": learned}


def _binarize_params(cfg) -> Dict:
    """The settings the sliders start from (the configured ones)."""
    b = cfg.binarize
    out = {"otsu": {"offset": 0}, "tuned": {"k": float(b.tuned.k), "window_scale": 1.0,
                                           "min_component_frac": float(b.tuned.min_component_frac)}}
    for m in ("sauvola", "niblack", "wolf"):
        sec = b.get(m)
        if sec is not None:
            out[m] = {"window": int(sec.window), "k": float(sec.k)}
    return out


BINARIZE_PARAMS = {   # what the page's sliders may change, with limits
    "sauvola": {"window": (5, 301), "k": (0.0, 1.0)},
    "niblack": {"window": (5, 2001), "k": (-1.0, 3.0)},
    "wolf": {"window": (5, 301), "k": (0.0, 1.0)},
    "tuned": {"k": (0.0, 1.0), "window_scale": (0.25, 4.0), "min_component_frac": (0.0, 0.2)},
    "otsu": {"offset": (-80, 80)},
}


def binarize_bytes(data: bytes, method: str, params: Dict, config: Optional[str] = None) -> Dict:
    """Re-run one binarization method on a page's lighting-corrected grey image with new settings."""
    from .enhance.binarize import binarize_gray
    if method not in BINARIZE_PARAMS:
        raise ScanError(f"unknown method {method!r}")
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if gray is None:
        raise ScanError("could not read that page image")
    lim = BINARIZE_PARAMS[method]
    vals = {}
    for k, v in params.items():
        if k not in lim:
            raise ScanError(f"{method} has no setting {k!r}")
        lo, hi = lim[k]
        if not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ScanError(f"{k} must be between {lo} and {hi}")
        vals[k] = float(v)
    t = time.perf_counter()
    if method == "otsu":
        thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(np.clip(thr + vals.get("offset", 0.0), 0, 255))
        binary = np.where(gray > thr, 255, 0).astype(np.uint8)
    else:
        ov: Dict = {}
        if method == "tuned":
            base = load_config(config).binarize.tuned
            if "k" in vals:
                ov["binarize.tuned.k"] = vals["k"]
            if "window_scale" in vals:
                ov["binarize.tuned.window_mults"] = [float(m) * vals["window_scale"] for m in base.window_mults]
            if "min_component_frac" in vals:
                ov["binarize.tuned.min_component_frac"] = vals["min_component_frac"]
        else:
            if "window" in vals:
                ov[f"binarize.{method}.window"] = int(vals["window"]) | 1
            if "k" in vals:
                ov[f"binarize.{method}.k"] = vals["k"]
        cfg = load_config(config, overrides=ov)
        binary = binarize_gray(gray, method, cfg)
    return {"ok": True, "image": _data_url(binary, png=True), "ink": round(float((binary == 0).mean()), 4),
            "time_s": round(time.perf_counter() - t, 3)}


def ocr_bytes(data: bytes, cfg, words: bool = False) -> Dict:
    """Read the text of one page image (the page sends its black-and-white page, already upright).
    words=True also returns every word's box in image pixels (the searchable PDF's text layer)."""
    from .eval.ocr_eval import run_ocr, tesseract_available
    if not tesseract_available():
        raise ScanError("text reading needs the Tesseract program (Ubuntu: sudo apt install tesseract-ocr)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if img is None:
        raise ScanError("could not read that page image")
    text, conf = run_ocr(img, cfg, k=0)
    out = {"ok": True, "text": text, "confidence": round(conf, 1), "size": [int(img.shape[1]), int(img.shape[0])]}
    if words:
        import pytesseract
        d = pytesseract.image_to_data(img, lang=str(cfg.eval.ocr.lang), config=f"--psm {int(cfg.eval.ocr.psm)}",
                                      output_type=pytesseract.Output.DICT)
        out["words"] = [{"t": t.strip(), "x": d["left"][i], "y": d["top"][i], "w": d["width"][i], "h": d["height"][i]}
                        for i, t in enumerate(d["text"]) if (t or "").strip() and float(d["conf"][i]) >= 0]
    return out


def list_samples(folder: Optional[Path]) -> List[Path]:
    if folder is None or not Path(folder).is_dir():
        return []
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())


def make_server(host: str = "127.0.0.1", port: int = 8000, config: Optional[str] = None,
                samples: Optional[Path] = None, data_root: Optional[Path] = None) -> ThreadingHTTPServer:
    sample_files = {p.name: p for p in list_samples(samples)}
    data_root = Path(data_root) if data_root is not None else resolve_path("data/real")
    thumbs: Dict[tuple, bytes] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # keep the terminal quiet; errors are logged below
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Dict) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _label(self, method: str, path: str, body: bytes = b"") -> bool:
            """/label/<split>/... -> the labelling page and its API for that split."""
            parts = path.split("/", 3)          # "", "label", split, rest
            if len(parts) < 3 or parts[1] != "label":
                return False
            if len(parts) == 3:                 # /label/test -> /label/test/ (relative URLs need the slash)
                self.send_response(301); self.send_header("Location", path + "/"); self.end_headers()
                return True
            try:
                folder = collect.split_dir(data_root, parts[2])
            except collect.CollectError as e:
                self._json(404, {"ok": False, "error": str(e)})
                return True
            self._send(*label.route(method, parts[3], body, folder))
            return True

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/data":
                return self._json(200, {"ok": True, **collect.summary(data_root)})
            if self._label("GET", path):
                return
            if path == "/api/samples":
                return self._json(200, {"samples": list(sample_files)})
            kind, _, name = path.lstrip("/").partition("/")
            if kind in ("sample", "sample-thumb") and name in sample_files:   # only listed files
                if kind == "sample":
                    return self._send(200, sample_files[name].read_bytes(), "application/octet-stream")
                side = SAMPLE_BANNER_SIDE if parse_qs(urlparse(self.path).query).get("big") else SAMPLE_THUMB_SIDE
                if (name, side) not in thumbs:
                    img = read_image(sample_files[name])
                    s = min(1.0, side / max(img.shape[:2]))
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
                    thumbs[(name, side)] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes()
                return self._send(200, thumbs[(name, side)], "image/jpeg")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            url = urlparse(self.path)
            path = unquote(url.path)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD_MB * 2 ** 20:
                return self._json(413, {"ok": False, "error": f"photo is larger than {MAX_UPLOAD_MB} MB"})
            if path.startswith("/label/"):
                return self._label("POST", path, self.rfile.read(n)) or self._send(404, b"not found", "text/plain")
            if path not in ("/api/scan", "/api/ocr", "/api/explain", "/api/binarize", "/api/data/add", "/api/data/delete"):
                return self._send(404, b"not found", "text/plain")
            data = self.rfile.read(n)
            q = parse_qs(url.query)
            arg = lambda k: q.get(k, [""])[0]
            try:
                if path == "/api/data/add":
                    sid = collect.add_photo(data_root, arg("split"), arg("session"), data, arg("name"))
                    return self._json(200, {"ok": True, "id": sid, **collect.summary(data_root)})
                if path == "/api/data/delete":
                    collect.delete_photo(data_root, arg("split"), arg("id"))
                    return self._json(200, {"ok": True, **collect.summary(data_root)})
                if url.path != "/api/scan":
                    cfg = load_config(config)
                    with _lock:
                        if url.path == "/api/ocr":
                            return self._json(200, ocr_bytes(data, cfg, words=q.get("words", ["0"])[0] == "1"))
                        if url.path == "/api/explain":
                            return self._json(200, explain_bytes(data, cfg))
                        params = json.loads(q.get("params", ["{}"])[0])
                        if not isinstance(params, dict):
                            raise ScanError("params must be a JSON object")
                        return self._json(200, binarize_bytes(data, q.get("method", [""])[0], params, config))
                quads = json.loads(q["quads"][0]) if "quads" in q else None
                if quads is not None and (not isinstance(quads, list) or not quads):
                    raise ScanError("mark at least one page")
                overrides = {"overlap.enabled": q.get("overlap", ["0"])[0] == "1"}
                cfg = load_config(config, overrides=overrides)
                with _lock:
                    out = scan_bytes(data, cfg, quads)
                self._json(200, out)
            except (ScanError, collect.CollectError, json.JSONDecodeError) as e:
                self._json(400, {"ok": False, "error": str(e)})
            except Exception as e:   # show it on the page instead of a dead request
                log.exception("%s failed", url.path)
                self._json(500, {"ok": False, "error": f"failed: {type(e).__name__}: {e}"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m docscan.demo")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="where the app's own training / test photos go (default data/real)")
    ap.add_argument("--samples", type=Path, default=None,
                    help="folder of photos shown as one-click examples (e.g. data/fixtures/scenes)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if a.samples is not None and not list_samples(a.samples):
        print(f"note: no photos found in {a.samples}; the page will show no examples")
    srv = make_server(a.host, a.port, a.config, a.samples, a.data_root)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{srv.server_port}/"
    print(f"docscan demo running at {url}  (Ctrl+C to stop)")
    if a.host == "0.0.0.0":
        import socket
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
                sk.connect(("10.255.255.255", 1))     # no packet is sent; picks the LAN interface
                print(f"on a phone on the same Wi-Fi: http://{sk.getsockname()[0]}:{srv.server_port}/")
        except OSError:
            pass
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
