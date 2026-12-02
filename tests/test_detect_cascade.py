"""Member A: rejection cascade (PLAN A4 tests)."""
import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.annotations import list_annotations, load_annotation
from docscan.data.assets import make_distractor, render_text_page
from docscan.data.fixtures import make_fixtures
from docscan.detect import classifier
from docscan.detect.api import classify_candidates, detect_all
from docscan.detect.cascade import decide, is_duplicate, run_cascade
from docscan.detect.features import FEATURE_NAMES, extract_features
from docscan.detect.heuristics import heuristic_stage
from docscan.detect.train_cascade import _labels_standin
from docscan.geometry import match_quads, order_quad, quad_area
from docscan.io_utils import get_rng, read_image
from docscan.types import Candidate, SceneAnnotation, SceneObject
from docscan.validate import validate_detections

from test_detect_features import _scene_with


@pytest.fixture()
def cfg(tmp_path):
    # no model file: the cascade must fall back to the heuristic stage
    return load_config(overrides={"cascade.ml.model_path": str(tmp_path / "missing.joblib")})


class _Const:
    """Stand-in estimator: constant P(document) (lets tests drive the ML stage)."""
    classes_ = np.array([0, 1])

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


def _model(p):
    return {"model": _Const(p), "feature_names": list(FEATURE_NAMES)}


def test_heuristic_rejects_blank_keeps_text(cfg):
    ts, tc = _scene_with(render_text_page(get_rng(1), (420, 600), "note")[0])
    bs, bc = _scene_with(make_distractor(get_rng(2), "blank_paper", (420, 600)))
    assert heuristic_stage(extract_features(ts, tc, cfg), tc, cfg) is None
    assert heuristic_stage(extract_features(bs, bc, cfg), bc, cfg) == "blank"


def test_model_round_trip(tmp_path):
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(FEATURE_NAMES))).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    est = RandomForestClassifier(20, max_depth=4, random_state=0).fit(X, y)
    path = classifier.save_model(est, tmp_path / "m.joblib", {"model_type": "rf"})
    m = classifier.load_model(path)
    assert m["model_type"] == "rf" and "sklearn_version" in m
    assert np.allclose(classifier.predict_proba_batch(m, X), est.predict_proba(X)[:, 1])
    assert isinstance(classifier.predict_proba(m, X[0]), float)


def test_load_model_rejects_other_features(tmp_path):
    import joblib
    joblib.dump({"model": _Const(0.5), "feature_names": ["x"]}, tmp_path / "bad.joblib")
    with pytest.raises(ValueError):
        classifier.load_model(tmp_path / "bad.joblib")


def test_modes_and_thresholds(cfg):
    scene, cand = _scene_with(render_text_page(get_rng(3), (420, 600), "note")[0])
    feats = extract_features(scene, cand, cfg)[None, :]
    cfg.cascade.mode = "heuristic_only"
    d = decide([cand], feats, cfg, _model(0.0))[0]
    assert d.decided_by == "heuristic" and d.accepted
    cfg.cascade.mode = "heuristic_ml"
    ml, thr = cfg.cascade.ml, cfg.cascade.final_accept_thresh
    cases = ((min(1.0, ml.accept_hi + 0.01), True), (max(0.0, ml.reject_lo - 0.01), False),
             (thr + 0.01, True), (thr - 0.01, False))  # the last two lie in the ambiguous band
    assert ml.reject_lo < thr - 0.01 and thr + 0.01 < ml.accept_hi
    for p, acc in cases:
        d = decide([cand], feats, cfg, _model(p))[0]
        assert d.decided_by == "ml" and d.accepted is acc and d.score == pytest.approx(p)


def test_outputs_valid_python_scalars(cfg):
    scene, cand = _scene_with(render_text_page(get_rng(4), (420, 600), "note")[0])
    dets = run_cascade(scene, [cand, cand], cfg, model=_model(0.8))
    validate_detections(dets, scene.shape[:2])
    for d in dets:
        assert type(d.det_id) is int and type(d.accepted) is bool and type(d.score) is float
        assert d.features is not None and d.features.dtype == np.float32
    assert [d.det_id for d in dets] == [0, 1]


def test_empty_and_split_proposals(cfg):
    scene, cand = _scene_with(render_text_page(get_rng(5), (420, 600), "note")[0])
    assert classify_candidates(scene, [], cfg) == []
    prop = Candidate(cand_id=7, quad=cand.quad, contour=None, source="overlap_resolved",
                     area=cand.area, quad_fit=0.6)
    dets = classify_candidates(scene, [prop], cfg)
    assert len(dets) == 1 and dets[0].source == "overlap_resolved" and dets[0].det_id == 0
    validate_detections(dets, scene.shape[:2])
    # stateless: the same call gives the same answer
    again = classify_candidates(scene, [prop], cfg)
    assert again[0].accepted == dets[0].accepted and again[0].score == dets[0].score


def test_no_duplicate_accepted(cfg):
    scene, cand = _scene_with(render_text_page(get_rng(6), (420, 600), "note")[0])
    q = cand.quad
    shifted = Candidate(1, order_quad(q + 3), None, "contour", quad_area(q), 0.9)
    inner_q = order_quad(q.mean(0) + (q - q.mean(0)) * 0.7)  # text block inside the page
    inner = Candidate(2, inner_q, None, "contour", quad_area(inner_q), 0.9)
    dets = run_cascade(scene, [cand, shifted, inner], cfg, model=_model(0.9))
    acc = [d for d in dets if d.accepted]
    assert len(acc) == 1
    for i in range(len(acc)):
        for j in range(i + 1, len(acc)):
            assert not is_duplicate(acc[i].quad, acc[j].quad, cfg)


def test_detect_all_on_fixture_heuristic_fallback(cfg, tmp_path):
    root = make_fixtures(tmp_path / "fx", n=2)
    for p in list_annotations(root):
        ann = load_annotation(p)
        dets = detect_all(read_image(ann.image_path), cfg)
        acc = [d.quad for d in dets if d.accepted]
        docs = [o.quad for o in ann.objects if o.kind == "document"]
        distractors = [o.quad for o in ann.objects if o.kind == "distractor"]
        assert len(match_quads(acc, docs, 0.8)) == len(docs)
        assert match_quads(acc, distractors, 0.5) == []  # blank paper and folder rejected


def test_label_rule():
    cfg = load_config()
    sq = lambda x, y, s=100: np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)
    objs = [SceneObject(0, "document", "note", sq(0, 0), 1, 1.0),
            SceneObject(1, "document", "note", sq(300, 0), 1, 0.3),      # optional (barely visible)
            SceneObject(2, "distractor", "folder", sq(0, 300), 1, 1.0)]
    ann = SceneAnnotation("s", "x.jpg", 600, 600, "T0", 0, objs)
    quads = [sq(0, 0), sq(4, 4), sq(300, 0), sq(0, 300), sq(450, 450)]
    assert _labels_standin(quads, ann, cfg, "ignore") == [1, -1, -1, 0, 0]
    assert _labels_standin(quads, ann, cfg, "positive") == [1, 1, -1, 0, 0]


class _Seq(_Const):
    """Stand-in estimator: the given P(document) per row, in order."""

    def predict_proba(self, X):
        p = np.asarray(self.p[:len(X)], float)
        return np.stack([1 - p, p], axis=1)


@pytest.mark.parametrize("keep_container,container_fit,winner", [
    (False, 1.0, "piece"),       # default rule: the higher score wins
    (True, 1.0, "container"),    # a clean larger outline replaces a piece of itself
    (True, 0.6, "piece"),        # a badly fitting container (merged pages) does not
])
def test_piece_inside_container(cfg, keep_container, container_fit, winner):
    from docscan.detect.cascade import decide
    scene, cand = _scene_with(render_text_page(get_rng(7), (420, 600), "note")[0])
    q = cand.quad
    # left third of the page (IoU ~0.33 with it, like the card pieces seen on real photos)
    half = order_quad(np.array([q[0], q[0] + (q[1] - q[0]) / 3, q[3] + (q[2] - q[3]) / 3, q[3]], np.float32))
    piece = Candidate(0, half, None, "contour", quad_area(half), 0.95)
    container = Candidate(1, q, None, "contour", quad_area(q), container_fit)
    feats = np.stack([extract_features(scene, c, cfg) for c in (piece, container)])
    cfg.cascade.dedup_keep_container = keep_container
    dets = decide([piece, container], feats, cfg, {"model": _Seq([0.97, 0.95]), "feature_names": list(FEATURE_NAMES)})
    acc = [d for d in dets if d.accepted]
    assert len(acc) == 1
    assert np.allclose(acc[0].quad, (half if winner == "piece" else q))


@pytest.mark.parametrize("clean_piece,piece_p,winner", [
    (False, 0.95, "container"),  # default: the higher score wins
    (True, 0.95, "piece"),       # a confident clean outline beats the poor outline around it
    (True, 0.85, "container"),   # ... but not a borderline one (the photo area of a card)
])
def test_clean_piece_beats_poor_container(cfg, clean_piece, piece_p, winner):
    from docscan.detect.cascade import decide
    scene, cand = _scene_with(render_text_page(get_rng(9), (420, 600), "note")[0])
    q = cand.quad
    c = q.mean(0)
    big = order_quad(c + (q - c) * 1.25)  # an edge chain that ran past the page into the desk
    piece = Candidate(0, q, None, "contour", quad_area(q), 1.0)
    container = Candidate(1, big, None, "contour", quad_area(big), 0.5)
    feats = np.stack([extract_features(scene, k, cfg) for k in (piece, container)])
    cfg.cascade.dedup_keep_container = True
    cfg.cascade.dedup_clean_piece = clean_piece
    dets = decide([piece, container], feats, cfg, {"model": _Seq([piece_p, 0.97]), "feature_names": list(FEATURE_NAMES)})
    acc = [d for d in dets if d.accepted]
    assert len(acc) == 1
    assert np.allclose(acc[0].quad, (q if winner == "piece" else big))


@pytest.mark.parametrize("cand_score,swapped", [(0.97, True), (0.5, False)])
def test_swap_poor_outline_for_trusted_clean_one(cand_score, swapped):
    from docscan.detect.cascade import swap_poor_outlines
    from docscan.types import Detection
    cfg = load_config()
    sq = np.array([[100, 100], [400, 100], [400, 300], [100, 300]], np.float32)
    wedge = np.array([[100, 100], [400, 100], [430, 360], [100, 300]], np.float32)  # one corner pulled out
    poor = Detection(det_id=0, quad=wedge, score=0.99, accepted=True, decided_by="ml", source="contour", quad_fit=0.6)
    clean = Detection(det_id=1, quad=sq, score=cand_score, accepted=False, decided_by="ml", source="contour", quad_fit=1.0)
    out = swap_poor_outlines([poor, clean], cfg)
    acc = [d for d in out if d.accepted]
    assert len(acc) == 1
    assert np.allclose(acc[0].quad, sq if swapped else wedge)
    assert [d.det_id for d in out] == [0, 1]


def test_container_replaces_several_pieces(cfg):
    """Two pieces (left and right third) inside one clean outline: both give way to it."""
    from docscan.detect.cascade import decide
    scene, cand = _scene_with(render_text_page(get_rng(8), (420, 600), "note")[0])
    q = cand.quad
    left = order_quad(np.array([q[0], q[0] + (q[1] - q[0]) / 3, q[3] + (q[2] - q[3]) / 3, q[3]], np.float32))
    right = order_quad(np.array([q[1] - (q[1] - q[0]) / 3, q[1], q[2], q[2] - (q[2] - q[3]) / 3], np.float32))
    cands = [Candidate(0, left, None, "contour", quad_area(left), 0.95),
             Candidate(1, right, None, "contour", quad_area(right), 0.95),
             Candidate(2, q, None, "contour", quad_area(q), 1.0)]
    feats = np.stack([extract_features(scene, c, cfg) for c in cands])
    cfg.cascade.dedup_keep_container = True
    dets = decide(cands, feats, cfg, {"model": _Seq([0.98, 0.97, 0.96]), "feature_names": list(FEATURE_NAMES)})
    acc = [d for d in dets if d.accepted]
    assert len(acc) == 1 and np.allclose(acc[0].quad, q)
