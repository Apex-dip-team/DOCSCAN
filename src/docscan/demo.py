"""
docscan.demo -- a small local web app for trying the pipeline on your own photos. Owner: B.

    python -m docscan.demo [--port 8000] [--config path.yaml] [--no-browser]

Opens a page in the browser: drop a photo, see every outline the detector considered and, for
each accepted document, the straightened page, the lighting-corrected page and the binarized
page (all four methods). When the detector misses a page you can click its four corners
yourself and run the rest of the pipeline on them. Uses only the standard library's HTTP server
and listens on localhost only; photos are processed in a temporary folder and not kept.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .config import load_config
from .geometry import order_quad
from .io_utils import read_image, read_json
from .pipeline import process_scene
from .types import Detection

log = logging.getLogger("docscan.demo")

PAGE = Path(__file__).with_name("demo_page.html")
MAX_UPLOAD_MB = 40
PREVIEW_SIDE = 1600          # the scene preview the page draws outlines on and takes clicks on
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

        def keep(det, rect, enh, bins):
            docs.append({"det_id": int(det.det_id),
                         "size": [int(rect.image.shape[1]), int(rect.image.shape[0])],
                         "images": {"rectified": _data_url(rect.image), "gray": _data_url(enh.gray),
                                    **{f"bin_{m}": _data_url(b.binary, png=True) for m, b in bins.items()}}})

        res = process_scene(photo, cfg, Path(tmp) / "out", detections_override=override,
                            save_images=False, on_doc=keep)
        meta = read_json(Path(res.out_dir) / "result.json")
        sx, sy = meta["scene_scale"]
        dets = read_json(Path(res.out_dir) / "detections.json")

    for d in dets:   # processed frame -> original photo pixels
        d["quad"] = (np.asarray(d["quad"]) / [sx, sy]).round(1).tolist()
    by_id = {d["det_id"]: d for d in dets}
    for doc in docs:
        doc.update({k: by_id[doc["det_id"]][k] for k in ("quad", "score", "decided_by", "source")})
    docs.sort(key=lambda doc: (doc["quad"][0][1], doc["quad"][0][0]))   # reading order, roughly

    s = min(1.0, PREVIEW_SIDE / max(h, w))
    preview = cv2.resize(scene, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else scene
    return {"ok": True, "mode": "manual" if quads is not None else "auto",
            "photo": {"w": w, "h": h}, "preview": _data_url(preview), "preview_scale": s,
            "n_candidates": res.n_candidates, "n_accepted": res.n_accepted,
            "detections": [{k: d[k] for k in ("det_id", "quad", "score", "accepted", "decided_by", "source")}
                           for d in dets],
            "docs": docs, "binarize_methods": list(cfg.binarize.methods),
            "primary_method": str(cfg.binarize.primary),
            "time_s": round(res.timings_s["total"], 2)}


def make_server(host: str = "127.0.0.1", port: int = 8000, config: Optional[str] = None) -> ThreadingHTTPServer:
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

        def do_GET(self):
            if urlparse(self.path).path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != "/api/scan":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD_MB * 2 ** 20:
                return self._json(413, {"ok": False, "error": f"photo is larger than {MAX_UPLOAD_MB} MB"})
            data = self.rfile.read(n)
            q = parse_qs(url.query)
            try:
                quads = json.loads(q["quads"][0]) if "quads" in q else None
                if quads is not None and (not isinstance(quads, list) or not quads):
                    raise ScanError("mark at least one page")
                overrides = {"overlap.enabled": q.get("overlap", ["0"])[0] == "1"}
                cfg = load_config(config, overrides=overrides)
                with _lock:
                    out = scan_bytes(data, cfg, quads)
                self._json(200, out)
            except (ScanError, json.JSONDecodeError) as e:
                self._json(400, {"ok": False, "error": str(e)})
            except Exception as e:   # show it on the page instead of a dead request
                log.exception("scan failed")
                self._json(500, {"ok": False, "error": f"scan failed: {type(e).__name__}: {e}"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m docscan.demo")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    srv = make_server(a.host, a.port, a.config)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{srv.server_port}/"
    print(f"docscan demo running at {url}  (Ctrl+C to stop)")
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
