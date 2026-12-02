"""
docscan.detect.docseg -- learned document maps for the candidate search (improvement P1).

    DocSegNet                    MobileNetV3-small encoder (ImageNet) + small U-Net decoder
    predict_maps(small_bgr, cfg) -> (interior_prob, border_prob) float32 in [0,1], same size as input
    get_model(cfg)               -> DocSegNet | None   (cached; None when torch / the file is missing)
    render_targets(ann, w, h)    -> (interior uint8 {0,1}, border uint8 {0,1})   training targets

Why: every classical edge map in candidates.py is Canny- or gradient-based. Canny answers strongly
to the text inside a page and weakly to a low-contrast page border (white page on white pages, a
blurry background), which is exactly where pages are missed. Commercial scanners (Dropbox, Readdle,
Genius Scan, Adobe's patent) replace that edge map with a learned one and keep the classical line
fitting and quad scoring. This module is that learned map; candidates.py turns its border map into
contours and Hough quads like any other edge map, and its interior map into page regions.

The network sees the scene at `cfg.detect.learned.input_side` (long side). A photo narrower than 4:3
is also seen enlarged (short side `wide_short_side`), and that map is used if it sees more pages
(see predict_maps). Two output channels:
  interior: pixel belongs to a (visible part of a) DOCUMENT  -- distractors are background
  border:   pixel lies on the visible outline of a document, including where it meets another
            document lying on top of it (so overlapping pages come apart).
"""
from __future__ import annotations

import hashlib
import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import resolve_path

log = logging.getLogger("docscan.detect.docseg")

MODEL_VERSION = "docseg_v1"
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_MAPS: dict = {}   # the last image's maps: candidates, features and the web app ask for the same image
_CACHE: dict = {}
_WARNED: set = set()


def _build_net(pretrained: bool = True):
    import torch
    import torch.nn as nn
    import torchvision as tv

    weights = tv.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    enc = tv.models.mobilenet_v3_small(weights=weights).features

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                             nn.ReLU(inplace=True))

    class Net(nn.Module):
        # encoder taps (stride: channels) for mobilenet_v3_small.features:
        #   [0:2] -> /4: 16   [2:4] -> /8: 24   [4:9] -> /16: 48   [9:13] -> /32: 576
        def __init__(self):
            super().__init__()
            self.s4, self.s8, self.s16, self.s32 = enc[0:2], enc[2:4], enc[4:9], enc[9:13]
            self.lat32 = block(576, 96)
            self.up16 = block(96 + 48, 64)
            self.up8 = block(64 + 24, 48)
            self.up4 = block(48 + 16, 32)
            self.head = nn.Sequential(block(32, 32), nn.Conv2d(32, 2, 1))

        def forward(self, x):
            import torch.nn.functional as F
            f4 = self.s4(x)
            f8 = self.s8(f4)
            f16 = self.s16(f8)
            y = self.lat32(self.s32(f16))
            for skip, conv in ((f16, self.up16), (f8, self.up8), (f4, self.up4)):
                y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                y = conv(torch.cat([y, skip], 1))
            y = self.head(y)
            return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)

    return Net()


def to_tensor(bgr_batch: np.ndarray):
    """(N,H,W,3) uint8 BGR -> normalised (N,3,H,W) float tensor."""
    import torch
    rgb = bgr_batch[..., ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - _MEAN) / _STD).transpose(0, 3, 1, 2).copy())


def input_size(w: int, h: int, side: int, min_short: int = 0, max_long: int = 0) -> Tuple[int, int]:
    """Network input size for a w x h image: long side `side`, both sides multiples of 32.
    With `min_short`, a photo narrower than side x min_short (a 20:9 phone photo against the 4:3
    training scenes) is enlarged until its short side is min_short, the long side at most
    `max_long`: at long side 384 a wide photo has a short side of ~180 px, and pages shot from a
    little further away become too small for the network to see. 4:3 and squarer photos keep the
    plain size."""
    s = side / max(w, h)
    if min_short and min(w, h) * side < min_short * max(w, h):
        s = min_short / min(w, h)
        if max_long:
            s = min(s, max_long / max(w, h))
    return max(32, int(round(w * s / 32)) * 32), max(32, int(round(h * s / 32)) * 32)


def get_model(cfg):
    """Trained net from cfg.detect.learned.model_path (cached per path + mtime), or None."""
    path = resolve_path(cfg.detect.learned.model_path)
    if not path.exists():
        if str(path) not in _WARNED:
            log.warning("no learned document map at %s: classical edge maps only", path)
            _WARNED.add(str(path))
        return None
    key = (str(path), path.stat().st_mtime)
    if key in _CACHE:
        return _CACHE[key]
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if obj.get("version") != MODEL_VERSION:
            raise ValueError(f"version {obj.get('version')!r} != {MODEL_VERSION!r}")
        net = _build_net(pretrained=False)
        net.load_state_dict(obj["state_dict"])
        net.eval()
    except Exception as e:  # torch missing, corrupt file: the candidate search must still run
        if str(path) not in _WARNED:
            log.warning("cannot use learned document map %s (%s)", path, e)
            _WARNED.add(str(path))
        net = None
    _CACHE.clear()
    _CACHE[key] = net
    return net


def _run(net, small_bgr: np.ndarray, size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """The network on `small_bgr` resized to `size`; maps back at the size of `small_bgr`."""
    import torch
    h, w = small_bgr.shape[:2]
    x = cv2.resize(small_bgr, size, interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        p = torch.sigmoid(net(to_tensor(x[None]))).numpy()[0]
    return tuple(cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in p)  # type: ignore


def _pages(maps: Tuple[np.ndarray, np.ndarray], cfg) -> list:
    """The map's page regions (map_quads.MapPage; .confident = a page the map is sure of)."""
    from .map_quads import map_candidates
    return map_candidates(maps[0], maps[1], cfg)[1]


def _sees_more(alt: list, plain: list) -> bool:
    """The enlarged view is sure of more pages and still has every page region the plain one has."""
    from ..geometry import quad_iou
    return (sum(p.confident for p in alt) > sum(p.confident for p in plain)
            and all(any(quad_iou(p.quad, q.quad) >= 0.5 for q in alt) for p in plain))


def predict_maps(small_bgr: np.ndarray, cfg) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(interior, border) probabilities at the size of `small_bgr`, or None without a model.
    The network sees the image at long side input_side, as in training (4:3 scenes, 384 x 288).
    A photo narrower than that (a 20:9 phone photo) has a short side of only ~180 px there, and
    pages shot from a little further away become too small for the network; such a photo is also
    seen with its short side at wide_short_side (long side at most wide_max_side), and that map is
    used if it is sure of more pages and keeps every page region of the plain map (enlarged,
    overlapping sheets can merge). Photos where the plain map works keep it."""
    net = get_model(cfg)
    if net is None:
        return None
    h, w = small_bgr.shape[:2]
    lc = cfg.detect.learned
    side, short, cap = int(lc.input_side), int(getattr(lc, "wide_short_side", 0) or 0), int(getattr(lc, "wide_max_side", 0) or 0)
    key = (small_bgr.shape, hashlib.blake2b(np.ascontiguousarray(small_bgr).tobytes(), digest_size=16).digest(),
           id(net), side, short, cap)
    if key in _MAPS:
        return _MAPS[key]
    plain = input_size(w, h, side)
    maps = _run(net, small_bgr, plain)
    wide = input_size(w, h, side, short, cap) if short else plain
    if wide != plain and getattr(lc, "map_quads", None) is not None:
        alt = _run(net, small_bgr, wide)
        if _sees_more(_pages(alt, cfg), _pages(maps, cfg)):
            maps = alt
    _MAPS.clear()
    _MAPS[key] = maps
    return maps


# ----------------------------------------------------------------------------
# training targets
# ----------------------------------------------------------------------------
def render_targets(ann, w: int, h: int, border_px: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Interior and border targets at w x h for a SceneAnnotation (quads in ann.width x ann.height).
    Objects are painted back to front, so a covered part of a page is not 'interior' and the edge
    of the page lying on top of it is 'border'."""
    sx, sy = w / float(ann.width), h / float(ann.height)
    label = np.zeros((h, w), np.int32)  # 0 = desk, k+1 = object k
    for o in sorted(ann.objects, key=lambda o: o.z_order):
        q = np.round(np.asarray(o.quad, np.float64) * [sx, sy]).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(label, [q], int(o.obj_id) + 1)
    is_doc = np.zeros(len(ann.objects) + 2, bool)
    for o in ann.objects:
        if o.kind == "document" and o.visible_fraction > 0.05:
            is_doc[o.obj_id + 1] = True
    interior = is_doc[label].astype(np.uint8)
    # boundary of every document region: a pixel whose 3x3 neighbourhood holds another label
    k = np.ones((3, 3), np.uint8)
    lab_f = label.astype(np.float32)
    changes = (cv2.dilate(lab_f, k) != lab_f) | (cv2.erode(lab_f, k) != lab_f)
    near_doc = cv2.dilate(interior, k) > 0
    border = (changes & near_doc).astype(np.uint8)
    if border_px > 1:
        border = cv2.dilate(border, np.ones((border_px, border_px), np.uint8))
    return interior, border
