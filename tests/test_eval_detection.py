"""PLAN B0: detection + rejection-cascade metrics."""
import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.annotations import list_annotations, load_annotation, oracle_detections
from docscan.eval.detection_metrics import aggregate, candidate_labels, evaluate_scene
from docscan.types import TIERS, Detection, SceneAnnotation, SceneObject

CFG = load_config()


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def doc(obj_id, q, vis=1.0, kind="document"):
    return SceneObject(obj_id=obj_id, kind=kind, subtype="note" if kind == "document" else "folder",
                       quad=q, z_order=obj_id, visible_fraction=vis)


def det(i, q, accepted=True, by="ml", score=0.9):
    return Detection(det_id=i, quad=np.asarray(q, np.float32), score=score, accepted=accepted,
                     decided_by=by, source="contour")


def scene(objs, tier="T0", sid="s"):
    return SceneAnnotation(scene_id=sid, image_path="x.jpg", width=1000, height=800, tier=tier,
                           seed=0, objects=objs)


A, B, C = rect(10, 10, 210, 310), rect(400, 50, 700, 250), rect(100, 500, 300, 700)


def test_perfect_predictions():
    ann = scene([doc(0, A), doc(1, B), doc(2, C, kind="distractor")])
    dets = [det(0, A), det(1, B), det(2, C, accepted=False, by="heuristic", score=0.0)]
    s = evaluate_scene(dets, ann, CFG)
    assert (s["tp"], s["fp"], s["fn"], s["n_gt_required"], s["cand_hit"]) == (2, 0, 0, 2, 2)
    m = aggregate([s])
    d = m["detection"]
    assert d["precision"] == d["recall"] == d["f1"] == 1.0 and d["exact_count_acc"] == 1.0
    assert d["mean_corner_err_norm"] < 1e-6 and d["mean_edge_angle_err_deg"] < 1e-4
    assert m["candidate_recall"] == 1.0
    r = m["rejection"]
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 0, 0, 1) and r["f1"] == 1.0
    assert m["rejection"]["by_stage"]["heuristic"] == {"n": 1, "acc": 1.0}
    assert m["rejection"]["by_stage"]["ml"] == {"n": 2, "acc": 1.0}


def test_shifted_corner_order_still_matches():
    ann = scene([doc(0, A)])
    s = evaluate_scene([det(0, np.roll(A, 2, axis=0))], ann, CFG)
    assert s["tp"] == 1 and s["matches"][0]["corner_err_norm"] < 1e-6
    assert s["matches"][0]["edge_angle_err_deg"] < 1e-4


def test_corner_and_edge_angle_errors_have_known_values():
    ann = scene([doc(0, A)])
    s = evaluate_scene([det(0, A + np.array([10, 0], np.float32))], ann, CFG)
    diag = np.hypot(200, 300)
    assert abs(s["matches"][0]["corner_err_norm"] - 10 / diag) < 1e-5
    ang = np.deg2rad(3.0)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    rotated = (A - A.mean(0)) @ R.T + A.mean(0)
    s = evaluate_scene([det(0, rotated)], ann, CFG)
    assert abs(s["matches"][0]["edge_angle_err_deg"] - 3.0) < 1e-3


def test_optional_documents_are_neither_fn_nor_fp():
    ann = scene([doc(0, A), doc(1, B, vis=0.3)])          # B is barely visible -> optional
    s = evaluate_scene([det(0, A)], ann, CFG)             # B missed: not an FN
    assert (s["tp"], s["fp"], s["fn"], s["n_gt_required"]) == (1, 0, 0, 1)
    s = evaluate_scene([det(0, A), det(1, B)], ann, CFG)  # B found: not an FP either
    assert (s["tp"], s["fp"], s["fn"]) == (1, 0, 0)
    assert [r["label"] for r in s["cand_rows"]] == [1, -1]


def test_accepted_duplicate_is_fp_for_detection_but_ignored_for_rejection():
    ann = scene([doc(0, A)])
    dup = A + np.array([4, 4], np.float32)                # IoU with A ~ 0.95, lower than A itself
    s = evaluate_scene([det(0, A), det(1, dup)], ann, CFG)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 0)
    assert [r["label"] for r in s["cand_rows"]] == [1, -1]
    r = aggregate([s])["rejection"]
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 0, 0, 0)


def test_hand_built_counts():
    # docs A, B; distractor C. Cascade accepts A and the distractor, rejects B, rejects a junk quad.
    ann = scene([doc(0, A), doc(1, B), doc(2, C, kind="distractor")], tier="T1")
    junk = rect(800, 600, 900, 700)
    dets = [det(0, A), det(1, C, by="ml"), det(2, B, accepted=False, by="ml", score=0.2),
            det(3, junk, accepted=False, by="heuristic", score=0.0)]
    s = evaluate_scene(dets, ann, CFG)
    assert (s["tp"], s["fp"], s["fn"], s["n_pred"], s["cand_hit"]) == (1, 1, 1, 2, 2)
    m = aggregate([s])
    d = m["detection"]
    assert d["precision"] == 0.5 and d["recall"] == 0.5 and d["exact_count_acc"] == 1.0
    r = m["rejection"]
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)
    assert m["rejection"]["by_stage"]["ml"] == {"n": 3, "acc": pytest.approx(1 / 3)}
    assert m["by_tier"]["T1"]["n_scenes"] == 1 and m["by_tier"]["T1"]["detection"]["tp"] == 1


def test_candidate_labels_rule():
    ann = scene([doc(0, A), doc(1, B, vis=0.2), doc(2, C, kind="distractor")])
    quads = [A, A + np.array([5, 5], np.float32), B, C, rect(800, 600, 900, 700)]
    assert candidate_labels(quads, ann, CFG) == [1, -1, -1, 0, 0]
    assert candidate_labels(quads, ann, CFG, duplicates="positive") == [1, 1, -1, 0, 0]
    assert candidate_labels([], ann, CFG) == []
    with pytest.raises(ValueError):
        candidate_labels(quads, ann, CFG, duplicates="maybe")


def test_candidate_labels_match_member_a_training_rule():
    """A's trainer keeps a local copy of the rule (used until B0 existed); the model was trained
    with it, so B0 must produce identical labels."""
    tc = pytest.importorskip("docscan.detect.train_cascade")
    standin = getattr(tc, "_labels_standin", None)
    if standin is None:
        pytest.skip("A removed the stand-in")
    rng = np.random.default_rng(0)
    for _ in range(40):
        objs = [doc(k, rect(*(x := rng.uniform(0, 600, 2)), *(x + rng.uniform(80, 300, 2))),
                    vis=float(rng.choice([1.0, 0.3])), kind=str(rng.choice(["document", "distractor"])))
                for k in range(4)]
        ann = scene(objs)
        quads = [o.quad + rng.normal(0, 15, (4, 2)).astype(np.float32) for o in objs for _ in range(2)]
        quads += [rect(*(x := rng.uniform(0, 700, 2)), *(x + rng.uniform(50, 200, 2))) for _ in range(4)]
        for dup in ("ignore", "positive"):
            assert candidate_labels(quads, ann, CFG, dup) == standin(quads, ann, CFG, dup)


def test_aggregate_empty_subset_and_resampling():
    m = aggregate([])
    assert m["n_scenes"] == 0 and m["detection"]["f1"] == 0.0 and m["candidate_recall"] == 0.0
    assert set(m["by_tier"]) == set(TIERS)
    ann = scene([doc(0, A), doc(1, B)])
    s = evaluate_scene([det(0, A)], ann, CFG)
    m2 = aggregate([s, s])                                # bootstrap resamples repeat scenes
    assert m2["n_scenes"] == 2 and m2["detection"]["tp"] == 2 and m2["detection"]["fn"] == 2
    assert np.isfinite([m2["detection"][k] for k in ("precision", "recall", "f1")]).all()


def test_oracle_on_fixture(tmp_path):
    from docscan.data.fixtures import make_fixtures
    root = make_fixtures(tmp_path / "fx", n=2)
    per = [evaluate_scene(oracle_detections(a), a, CFG) for a in map(load_annotation, list_annotations(root))]
    d = aggregate(per)["detection"]
    assert (d["tp"], d["fp"], d["fn"]) == (4, 0, 0) and d["mean_corner_err_norm"] < 1e-6
