"""
Photo-quality hints for the web app (docscan.demo): what about a photo or a scanned page will make
the scan worse, and how to retake it. Hints only; nothing in the pipeline depends on them.

    page_quality(rect_bgr, gray, binary) -> Dict   # measurements of one scanned page
    page_hints(q, page_no)                -> List[Dict]
    photo_hints(w, h)                     -> List[Dict]

Thresholds were set on the Wikimedia photos and the fixtures, each scanned sharp and again after a
Gaussian blur of sigma 1 and 2 (x long side / 1000):
  sharpness (99.5th percentile of |Laplacian|, long side capped at 1000 px, never upscaled):
      sharp real pages 544..922; blurred (sigma 2) 52..212, (sigma 1) 114..512  -> blurry below 230
  page brightness (median grey of the straightened page): every real page >= 153 -> dim below 110
  glare: largest blob of clipped white (V >= 250, S <= 30) >= 2% of a page that is not white all over
"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

BLURRY_BELOW = 230.0
DIM_BELOW = 110.0
GLARE_MIN_BLOB = 0.02
SMALL_PAGE_PX = 500
SMALL_PHOTO_PX = 1000
WHITE_BACKGROUND_FRAC = 0.5   # share of the photo that looks like paper (bright, colourless). Not a warning on
                              # its own: Wikimedia photos with pages found reach 0.99 (white cards on white).
                              # Shown only when NO page was found; the 3 handheld webcam photos: 0.59-0.64


def sharpness(gray: np.ndarray) -> float:
    s = min(1.0, 1000.0 / max(gray.shape[:2]))
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    lap = np.abs(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=3))
    return float(np.percentile(lap, 99.5))


def page_quality(rect_bgr: np.ndarray, gray: np.ndarray, binary: np.ndarray) -> Dict:
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV) if rect_bgr.ndim == 3 else None
    lum = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY) if rect_bgr.ndim == 3 else rect_bgr
    glare = 0.0
    if hsv is not None:
        clipped = ((hsv[..., 2] >= 250) & (hsv[..., 1] <= 30)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(clipped)
        glare = float(st[1:, cv2.CC_STAT_AREA].max()) / clipped.size if n > 1 else 0.0
    h, w = gray.shape[:2]
    return {"sharpness": round(sharpness(gray), 1), "brightness": float(np.median(lum)),
            "glare": round(glare, 4), "ink": round(float((binary == 0).mean()), 4), "size": [int(w), int(h)]}


def page_hints(q: Dict, page_no: int) -> List[Dict]:
    out = []
    if q["sharpness"] < BLURRY_BELOW:
        out.append({"level": "warn", "page": page_no, "title": f"Page {page_no} looks blurry",
                    "tip": "Hold the camera still, tap the page to focus, or use more light so the shutter is faster."})
    if q["brightness"] < DIM_BELOW:
        out.append({"level": "warn", "page": page_no, "title": f"Page {page_no} is dimly lit",
                    "tip": "Turn on a light or move to a window; dark photos give noisy black-and-white pages."})
    if q["glare"] >= GLARE_MIN_BLOB and q["brightness"] < 250:
        out.append({"level": "warn", "page": page_no, "title": f"Bright reflection on page {page_no}",
                    "tip": "Part of the page is pure white (glare from a lamp or glossy paper). Tilt the phone "
                           "a little or move the light, text under the glare is lost."})
    if max(q["size"]) < SMALL_PAGE_PX:
        out.append({"level": "info", "page": page_no, "title": f"Page {page_no} is small in the photo",
                    "tip": f"Only {q['size'][0]} x {q['size'][1]} px. Move closer or photograph fewer pages at "
                           "once for sharper text."})
    return out


def photo_hints(w: int, h: int) -> List[Dict]:
    if max(w, h) < SMALL_PHOTO_PX:
        return [{"level": "info", "page": None, "title": "Low-resolution photo",
                 "tip": f"{w} x {h} px. A phone photo at full size (3000+ px) keeps small text readable."}]
    return []


def white_background_hint(scene_bgr, cfg) -> List[Dict]:
    """For a photo in which no page was found: is the background itself paper-white? Then the page's
    edges have nothing to stand out against (white page on a white wall or ceiling)."""
    from .detect.candidates import _downscale, edge_maps, preprocess
    small, _ = _downscale(scene_bgr, int(cfg.detect.max_side))
    gray, _ = preprocess(small, int(cfg.detect.max_side), int(cfg.detect.blur_ksize))
    frac = float((edge_maps(gray, cfg, small_bgr=small)[-1] > 0).mean())
    if frac < WHITE_BACKGROUND_FRAC:
        return []
    return [{"level": "warn", "page": None, "title": "Page and background are both white",
             "tip": f"About {round(100 * frac)}% of the photo is as bright and colourless as paper, so the page's "
                    "edges hardly show. Hold it in front of something darker (a door, a shirt, the floor) or put it "
                    "on a table, or mark its corners with \"Fix outlines\"."}]
