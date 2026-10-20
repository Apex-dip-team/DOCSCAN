"""Member A: stage-3 DL tie-breaker (PLAN A4 / A6.1)."""
from pathlib import Path

import numpy as np
import pytest
from docscan.config import load_config, resolve_path
from docscan.data.assets import render_text_page
from docscan.detect import dl_tiebreak
from docscan.detect.cascade import decide
from docscan.detect.dl_tiebreak import DLHead, get_head, square_thumbnail
from docscan.detect.features import FEATURE_NAMES, extract_features
from docscan.io_utils import get_rng

from test_detect_cascade import _model
from test_detect_features import _scene_with


def _weights_available(cfg) -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    ckpt = resolve_path(cfg.cascade.dl.weights_dir) / "hub" / "checkpoints"
    return ckpt.is_dir() and any(ckpt.glob("mobilenet_v3_small*.pth"))  # tests never download


def test_square_thumbnail_shape():
    scene, cand = _scene_with(render_text_page(get_rng(0), (420, 600), "note")[0])
    t = square_thumbnail(scene, cand.quad, 128)
    assert t.shape == (128, 128, 3) and t.dtype == np.uint8


def test_embed_shape_and_determinism():
    cfg = load_config()
    if not _weights_available(cfg):
        pytest.skip("torch or the MobileNetV3 weights are not available offline")
    scene, cand = _scene_with(render_text_page(get_rng(1), (420, 600), "note")[0])
    t = square_thumbnail(scene, cand.quad, int(cfg.cascade.dl.input_size))
    e1, e2 = dl_tiebreak.embed([t, t], cfg), dl_tiebreak.embed([t], cfg)
    assert e1.shape == (2, 576) and e1.dtype == np.float32 and np.all(np.isfinite(e1))
    assert np.allclose(e1[0], e2[0], atol=1e-5)


def test_head_round_trip(tmp_path):
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    emb, pm = rng.normal(size=(60, 576)).astype(np.float32), rng.uniform(0.6, 0.9, 60)
    y = (emb[:, 0] > 0).astype(int)
    head = DLHead(LogisticRegression(max_iter=500).fit(DLHead.inputs(emb, pm), y), {"backbone": "mobilenet_v3_small"})
    path = head.save(tmp_path / "h.joblib")
    loaded = DLHead.load(path)
    assert loaded.meta["backbone"] == "mobilenet_v3_small"
    assert np.allclose(loaded.predict_from_embeddings(emb, pm), head.predict_from_embeddings(emb, pm))


def test_ambiguous_candidates_go_to_stage3_only_in_full_mode():
    cfg = load_config()
    scene, cand = _scene_with(render_text_page(get_rng(2), (420, 600), "note")[0])
    feats = extract_features(scene, cand, cfg)[None, :]
    p_amb = (cfg.cascade.ml.reject_lo + cfg.cascade.ml.accept_hi) / 2
    seen = []

    def dl_fn(idx, p_ml):
        seen.append((list(idx), list(p_ml)))
        return np.array([0.95])

    cfg.cascade.dl.enabled = True
    cfg.cascade.mode = "full"
    d = decide([cand], feats, cfg, _model(p_amb), dl_fn)[0]
    assert d.decided_by == "dl" and d.accepted and d.score == pytest.approx(0.95)
    assert seen == [([0], [pytest.approx(p_amb)])]
    cfg.cascade.mode = "heuristic_ml"  # ablation: stage 3 off even if enabled
    d = decide([cand], feats, cfg, _model(p_amb), dl_fn)[0]
    assert d.decided_by == "ml"
    cfg.cascade.mode = "full"  # confident stage-2 answers never reach stage 3
    d = decide([cand], feats, cfg, _model(0.99), dl_fn)[0]
    assert d.decided_by == "ml" and len(seen) == 1


def test_missing_head_falls_back(tmp_path):
    cfg = load_config(overrides={"cascade.dl.head_path": str(tmp_path / "none.joblib")})
    assert get_head(cfg) is None  # warns once, never raises
