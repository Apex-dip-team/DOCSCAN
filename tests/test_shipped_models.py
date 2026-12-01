"""The trained files in models/ that the default config uses.

Every other cascade test runs with a missing model or a stand-in estimator, and the loaders fall
back without raising when a file cannot be used (classifier -> heuristic stage only, DL head ->
p_ml). So a retrained model that does not fit the code (other features, other scikit-learn, a
broken file) would ship with every other test green. These tests load the real files, and the
last one runs them on real photos (DocCornerDataset, skipped when it is not downloaded:
python -m docscan.data.doccorner --out data/raw/doccorner --splits test). Whether a retrained
model is BETTER is a benchmark question (eval/benchmark.py on the val splits), not a unit test."""

import cv2
import numpy as np
import pytest
from docscan.config import load_config, resolve_path
from docscan.data.annotations import list_annotations, load_annotation
from docscan.data.fixtures import make_fixtures
from docscan.detect import classifier, dl_tiebreak
from docscan.detect.api import detect_all
from docscan.detect.features import feature_names
from docscan.geometry import match_quads, order_quad, quad_iou
from docscan.io_utils import read_image


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_classifier_file_fits_the_code(cfg):
    import sklearn
    path = resolve_path(cfg.cascade.ml.model_path)
    assert path.exists(), f"{path} is missing"
    m = classifier.load_model(path, feature_names(cfg))      # raises if trained on other features
    assert m["sklearn_version"] == sklearn.__version__, \
        f"model saved with scikit-learn {m['sklearn_version']}, installed {sklearn.__version__} (requirements-lock.txt)"
    assert classifier.get_model(cfg) is not None              # the pipeline really uses it
    X = np.random.default_rng(0).normal(size=(5, len(feature_names(cfg)))).astype(np.float32)
    p = classifier.predict_proba_batch(m, X)
    assert p.shape == (5,) and np.all((p >= 0) & (p <= 1))


def test_dl_head_file_fits_the_code(cfg):
    import sklearn
    head = dl_tiebreak.DLHead.load(resolve_path(cfg.cascade.dl.head_path))
    assert head.meta["backbone"] == "mobilenet_v3_small" and head.meta["input_size"] == int(cfg.cascade.dl.input_size)
    assert head.meta["sklearn_version"] == sklearn.__version__
    p = head.predict_from_embeddings(np.zeros((2, 576), np.float32), np.array([0.65, 0.85]))
    assert p.shape == (2,) and np.all((p >= 0) & (p <= 1))


def test_shipped_cascade_finds_the_fixture_pages(cfg, tmp_path):
    """Full cascade with the shipped files: every page found, the blank sheet and the folder
    rejected, and the decisions come from the classifier (not the heuristic fallback)."""
    root = make_fixtures(tmp_path / "fx", n=3)
    for p in list_annotations(root):
        ann = load_annotation(p)
        dets = detect_all(read_image(ann.image_path), cfg)
        acc = [d for d in dets if d.accepted]
        docs = [o.quad for o in ann.objects if o.kind == "document"]
        distractors = [o.quad for o in ann.objects if o.kind == "distractor"]
        assert len(acc) == len(docs) and len(match_quads([d.quad for d in acc], docs, 0.8)) == len(docs)
        assert match_quads([d.quad for d in acc], distractors, 0.5) == []
        assert all(d.decided_by in ("ml", "dl") for d in acc)


DOCCORNER_PART = resolve_path("data/raw/doccorner/test_parts/data-00000.npz")


@pytest.mark.skipif(not DOCCORNER_PART.exists(), reason="DocCornerDataset test split is not downloaded")
def test_real_photos_doccorner(cfg):
    """20 real photos with one labelled document and 10 without any (COCO), from the held-out
    test split. A sanity gate, not a benchmark (20 photos are far too few to compare models).
    Measured 2026-12-01 (found at IoU >= 0.8 / quads accepted on the 20 / negatives with a detection):
      shipped models 14 / 26 / 2,   previous models (c2eaed4) 7 / 20 / 2,   DL head off 12 / 24 / 3,
      broken cascade (heuristic stage only, what an unusable model file falls back to) 13 / 174 / 10.
    The thresholds catch a cascade that accepts everything or rejects everything."""
    z = np.load(DOCCORNER_PART, allow_pickle=True)
    corners = z["corners"]
    neg = ~np.isfinite(corners).all(axis=(1, 2))
    rng = np.random.default_rng(0)
    pos_idx = rng.choice(np.flatnonzero(~neg), 20, replace=False)
    neg_idx = rng.choice(np.flatnonzero(neg), 10, replace=False)
    photo = lambda i: cv2.imdecode(np.frombuffer(z["jpg"][i], np.uint8), cv2.IMREAD_COLOR)
    found = n_acc = 0
    for i in pos_idx:
        img = photo(i)
        h, w = img.shape[:2]
        gt = order_quad(corners[i] * [w, h]).astype(np.float32)
        acc = [d.quad for d in detect_all(img, cfg) if d.accepted]
        n_acc += len(acc)
        found += any(quad_iou(q, gt) >= 0.8 for q in acc)
    fp = sum(any(d.accepted for d in detect_all(photo(i), cfg)) for i in neg_idx)
    assert found >= 7, f"only {found}/20 real documents found (IoU >= 0.8)"
    assert n_acc <= 60, f"{n_acc} quads accepted on 20 photos with one document each"
    assert fp <= 5, f"{fp}/10 photos without a document got a detection"
