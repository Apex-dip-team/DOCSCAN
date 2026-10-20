"""
docscan.detect.dl_tiebreak -- Member A. Stage 3 of the rejection cascade (PLAN A4 / A6.1, stretch).

    square_thumbnail(scene, quad, size)        -> BGR (size, size, 3)
    embed(thumbnails, cfg)                     -> np.ndarray (N, 576) float32
    DLHead.load(path) / .save(path)
    DLHead.predict_proba(thumbnails, cfg, p_ml) -> np.ndarray P(document)
    get_head(cfg)                              -> DLHead | None   (cached; None if unavailable)

Only candidates that stage 2 finds ambiguous reach this stage. A frozen MobileNetV3-small
(ImageNet weights, downloaded once into cfg.cascade.dl.weights_dir) turns the 128x128 thumbnail
into a 576-d embedding; a logistic-regression head on [embedding, p_ml] decides. If torch or
the weights are unavailable the stage disables itself (the cascade falls back to p_ml).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from ..config import resolve_path
from .features import rectify_thumbnail

log = logging.getLogger("docscan.detect.dl_tiebreak")

HEAD_VERSION = "dl_v1"
_BACKBONE = {}
_HEAD = {}
_warned: set = set()

# ImageNet normalisation (RGB) used by the torchvision weights
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def square_thumbnail(scene: np.ndarray, quad: np.ndarray, size: int = 128) -> np.ndarray:
    """Rectified thumbnail of the quad, resized to size x size (aspect is not kept: the CNN wants
    a fixed input and the aspect ratio is already a stage-2 feature)."""
    t = rectify_thumbnail(scene, quad, size)
    return cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA)


def _backbone(cfg):
    """Frozen MobileNetV3-small up to global pooling (576-d), loaded once per process."""
    name = cfg.cascade.dl.backbone
    if name in _BACKBONE:
        return _BACKBONE[name]
    if name != "mobilenet_v3_small":
        raise ValueError(f"unsupported backbone {name!r}")
    os.environ.setdefault("TORCH_HOME", str(resolve_path(cfg.cascade.dl.weights_dir)))
    import torch
    import torchvision as tv
    m = tv.models.mobilenet_v3_small(weights=tv.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    net = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten()).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    _BACKBONE[name] = net
    return net


def embed(thumbnails: Sequence[np.ndarray], cfg) -> np.ndarray:
    """(N, 576) float32 embeddings of BGR thumbnails (all the same size)."""
    if len(thumbnails) == 0:
        return np.zeros((0, 576), np.float32)
    import torch
    net = _backbone(cfg)
    out = []
    bs = int(cfg.cascade.dl.batch_size)
    for i in range(0, len(thumbnails), bs):
        rgb = np.stack([cv2.cvtColor(t, cv2.COLOR_BGR2RGB) for t in thumbnails[i:i + bs]]).astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - _MEAN) / _STD).transpose(0, 3, 1, 2).copy())
        with torch.no_grad():
            out.append(net(x).numpy().astype(np.float32))
    return np.concatenate(out)


class DLHead:
    """Logistic-regression head on [MobileNetV3 embedding, p_ml]."""

    def __init__(self, head, meta: Optional[dict] = None):
        self.head = head
        self.meta = dict(meta or {})

    @staticmethod
    def inputs(emb: np.ndarray, p_ml: np.ndarray) -> np.ndarray:
        return np.hstack([emb, np.asarray(p_ml, np.float32).reshape(-1, 1)])

    def predict_from_embeddings(self, emb: np.ndarray, p_ml: np.ndarray) -> np.ndarray:
        if len(emb) == 0:
            return np.zeros(0)
        cls = list(self.head.classes_)
        p = self.head.predict_proba(self.inputs(emb, p_ml))[:, cls.index(1)]
        return np.clip(np.nan_to_num(p), 0.0, 1.0)

    def predict_proba(self, thumbnails: Sequence[np.ndarray], cfg, p_ml: np.ndarray) -> np.ndarray:
        return self.predict_from_embeddings(embed(thumbnails, cfg), p_ml)

    def save(self, path) -> Path:
        import joblib
        import sklearn
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"head": self.head, "version": HEAD_VERSION, "sklearn_version": sklearn.__version__,
                     **self.meta}, path, compress=3)
        return path

    @classmethod
    def load(cls, path) -> "DLHead":
        import joblib
        obj = joblib.load(path)
        if obj.get("version") != HEAD_VERSION:
            raise ValueError(f"{path}: head version {obj.get('version')!r} != {HEAD_VERSION!r}")
        head = obj.pop("head")
        return cls(head, obj)


def get_head(cfg) -> Optional[DLHead]:
    """Head from cfg.cascade.dl.head_path with a working backbone, cached; None (with one
    warning) when the file, torch or the ImageNet weights are unavailable."""
    path = resolve_path(cfg.cascade.dl.head_path)
    key = (str(path), path.stat().st_mtime if path.exists() else 0)
    if key in _HEAD:
        return _HEAD[key]
    head = None
    try:
        if not path.exists():
            raise FileNotFoundError(f"no DL head at {path}")
        head = DLHead.load(path)
        _backbone(cfg)  # fail now, not mid-scene, if torch / weights are missing
    except Exception as e:  # ImportError, download errors, corrupt file: the stage is optional
        if str(path) not in _warned:
            log.warning("DL tie-breaker unavailable (%s): ambiguous candidates use p_ml", e)
            _warned.add(str(path))
        head = None
    _HEAD.clear()
    _HEAD[key] = head
    return head
