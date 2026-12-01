"""
docscan.detect.classifier -- Member A. Stage 2 of the rejection cascade (PLAN A4).

    load_model(path)              -> dict   (asserts the feature names, warns on sklearn mismatch)
    get_model(cfg)                -> dict | None   (cached once per process; None if the file is missing)
    predict_proba(model, feats)   -> float  P(document) for one feature vector
    predict_proba_batch(model, X) -> np.ndarray
    save_model(estimator, path, meta) -> Path

File format (joblib, compress=3): {"model": sklearn estimator, "feature_names": FEATURE_NAMES,
"version": "ml_v1", "sklearn_version": ..., plus training metadata}.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import resolve_path
from .features import FEATURE_NAMES, feature_names

log = logging.getLogger("docscan.detect.classifier")

MODEL_VERSION = "ml_v1"
_CACHE: Dict[Tuple[str, float], dict] = {}
_WARNED_MISSING: set = set()


def save_model(estimator, path, meta: Optional[dict] = None, names=None) -> Path:
    import joblib
    import sklearn
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {"model": estimator, "feature_names": list(names or FEATURE_NAMES), "version": MODEL_VERSION,
           "sklearn_version": sklearn.__version__}
    obj.update(meta or {})
    joblib.dump(obj, path, compress=3)
    return path


def load_model(path, names=None) -> dict:
    """Load a saved model dict. Raises ValueError if it was trained on other features than
    `names` (default FEATURE_NAMES; pass feature_names(cfg) when the extended set is on)."""
    import joblib
    import sklearn
    obj = joblib.load(path)
    if list(obj.get("feature_names", [])) != list(names or FEATURE_NAMES):
        raise ValueError(f"{path}: model was trained on different features; retrain it")
    if obj.get("sklearn_version") != sklearn.__version__:
        log.warning("%s was saved with scikit-learn %s, running %s: predictions may differ",
                    path, obj.get("sklearn_version"), sklearn.__version__)
    return obj


def get_model(cfg) -> Optional[dict]:
    """Model from cfg.cascade.ml.model_path, loaded once per process (cache keyed by path and
    modification time, so a retrained file is picked up). None if the file does not exist."""
    path = resolve_path(cfg.cascade.ml.model_path)
    if not path.exists():
        if str(path) not in _WARNED_MISSING:
            log.warning("no cascade model at %s: using the heuristic stage only", path)
            _WARNED_MISSING.add(str(path))
        return None
    key = (str(path), path.stat().st_mtime)
    if key not in _CACHE:
        try:
            model = load_model(path, feature_names(cfg))
        except Exception as e:  # corrupt / incompatible file: detect_all must still never raise
            log.warning("cannot use cascade model %s (%s): using the heuristic stage only", path, e)
            return None
        _CACHE.clear()
        _CACHE[key] = model
    return _CACHE[key]


def predict_proba_batch(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float32)
    X = X.reshape(1, -1) if X.ndim == 1 else X.reshape(len(X), -1)
    if len(X) == 0:
        return np.zeros(0, np.float64)
    est = model["model"]
    cls = list(est.classes_)
    p = est.predict_proba(X)[:, cls.index(1)] if 1 in cls else np.zeros(len(X))
    return np.clip(np.nan_to_num(p.astype(np.float64)), 0.0, 1.0)


def predict_proba(model: dict, feats: np.ndarray) -> float:
    return float(predict_proba_batch(model, np.asarray(feats)[None, :])[0])
