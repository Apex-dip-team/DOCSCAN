"""PLAN B1: rectification, plus the rectification metrics from B5 that its tests rely on."""
import cv2
import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.annotations import list_annotations, load_annotation, oracle_detections
from docscan.enhance.rectify import degenerate_reason, rectify
from docscan.eval.enhance_metrics import (aspect_ratio_err, rectification_ssim, residual_skew_from_gt,
                                          upright_rotation_k)
from docscan.geometry import order_quad
from docscan.io_utils import read_image
from docscan.types import Detection
from docscan.validate import validate_rectified

CFG = load_config()


def det(q, i=0):
    return Detection(det_id=i, quad=np.asarray(q, np.float32), score=1.0, accepted=True,
                     decided_by="heuristic", source="contour")


def rotate(q, deg, center=None):
    a = np.deg2rad(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = q.mean(0) if center is None else center
    return ((q - c) @ R.T + c).astype(np.float32)


def page_scene(angle_deg, tw=200, th=300, size=800):
    """A white portrait page with a black square in ITS top-left corner, rotated into a grey scene."""
    tpl = np.full((th, tw, 3), 255, np.uint8)
    tpl[:40, :40] = 0
    cv2.putText(tpl, "abc", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
    gt = rotate(src - src.mean(0) + size / 2, angle_deg, center=np.array([size / 2, size / 2]))
    M = cv2.getPerspectiveTransform(src, gt)
    scene = np.full((size, size, 3), 90, np.uint8)
    warped = cv2.warpPerspective(tpl, M, (size, size))
    mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), M, (size, size))
    scene[mask > 0] = warped[mask > 0]
    return scene, tpl, gt


@pytest.fixture(scope="module")
def fixture_scenes(tmp_path_factory):
    from docscan.data.fixtures import make_fixtures
    root = make_fixtures(tmp_path_factory.mktemp("fx"), n=3)
    return [load_annotation(p) for p in list_annotations(root)]


def test_oracle_rectification_matches_template(fixture_scenes):
    for ann in fixture_scenes:
        scene = read_image(ann.image_path)
        gt_docs = [o for o in ann.objects if o.kind == "document"]
        for d, o in zip(oracle_detections(ann), gt_docs):
            r = rectify(scene, d, CFG)
            validate_rectified(r)
            k = upright_rotation_k(r.quad, o.quad)
            tpl = read_image(o.template_path)
            assert rectification_ssim(r.image, tpl, k) > 0.6
            assert residual_skew_from_gt(r.H, o.quad) < 0.1
            # fixture corners carry +-4% jitter, so the edge-length size estimate can stretch the
            # page a little (worst of 40 documents: 7.6%); the clean-page test below is tight
            assert aspect_ratio_err(r.image.shape[1::-1], tpl.shape[1::-1], k) < 0.10


def test_h_maps_quad_corners_to_output_corners():
    q = np.array([[120, 80], [520, 110], [560, 420], [90, 380]], np.float32)
    r = rectify(np.zeros((600, 700, 3), np.uint8), det(q), CFG)
    h, w = r.image.shape[:2]
    mapped = cv2.perspectiveTransform(r.quad.reshape(-1, 1, 2).astype(np.float64), r.H).reshape(4, 2)
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    assert np.abs(mapped - corners).max() < 1.0
    assert r.H.dtype == np.float64 and r.H.shape == (3, 3)


def test_output_is_bounded_by_max_side():
    scene = np.zeros((2000, 3000, 3), np.uint8)
    r = rectify(scene, det([[0, 0], [2999, 0], [2999, 1999], [0, 1999]]), CFG)
    assert max(r.image.shape[:2]) == CFG.rectify.max_side
    tiny = rectify(scene, det([[10, 10], [30, 10], [30, 30], [10, 30]]), CFG)  # 400 px^2: valid but small
    assert min(tiny.image.shape[:2]) >= CFG.rectify.min_side


@pytest.mark.parametrize("q, why", [
    ([[10, 10], [12, 10], [12, 12], [10, 12]], "area"),
    ([[0, 0], [100, 0], [200, 1], [100, 100]], "straight"),        # three corners on a line
    ([[50, 50], [50, 50], [50, 50], [50, 50]], "area"),            # one point
    ([[0, 0], [200, 0], [100, 20], [100, 200]], "convex"),         # dart: concave
    ([[0, 0], [np.nan, 0], [100, 100], [0, 100]], "non-finite"),
    ([[np.nan, np.nan]] * 4, "non-finite"),
])
def test_degenerate_quads_never_raise(q, why):
    q = np.asarray(q, np.float32)
    assert why in degenerate_reason(q.astype(np.float64), CFG)
    scene = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    r = rectify(scene, det(q), CFG)
    validate_rectified(r)
    assert min(r.image.shape[:2]) >= CFG.rectify.min_side
    assert np.all(np.isfinite(r.H))


def test_bow_tie_order_is_repaired_not_rejected():
    # corners given in a self-crossing order are a valid rectangle once re-ordered
    q = np.array([[0, 0], [200, 100], [200, 0], [0, 100]], np.float32)
    assert degenerate_reason(q.astype(np.float64), CFG) == ""
    r = rectify(np.zeros((150, 250, 3), np.uint8), det(q), CFG)
    assert r.image.shape[:2] == (100, 200) or r.image.shape[:2] == (101, 201)


def test_interpolation_comes_from_config():
    rng = np.random.default_rng(1)
    scene = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    q = rotate(np.array([[50, 50], [250, 50], [250, 250], [50, 250]], np.float32), 17)
    a = rectify(scene, det(q), load_config(overrides={"rectify.interpolation": "nearest"})).image
    b = rectify(scene, det(q), load_config(overrides={"rectify.interpolation": "cubic"})).image
    c = rectify(scene, det(q), load_config(overrides={"rectify.interpolation": "bogus"})).image
    assert a.shape == b.shape and not np.array_equal(a, b) and np.array_equal(b, c)
    assert set(np.unique(a)) <= set(np.unique(scene))  # nearest only copies existing values


@pytest.mark.parametrize("angle", [0, 20, 44, 46, 80, 100, 135, 170, 190, -30, -100, -150])
def test_upright_rotation_k_makes_the_page_upright(angle):
    scene, tpl, gt = page_scene(angle)
    r = rectify(scene, det(order_quad(gt)), CFG)
    k = upright_rotation_k(r.quad, gt)
    up = np.rot90(r.image, k)
    h, w = up.shape[:2]
    assert h > w                                             # portrait again
    assert up[: h // 8, : w // 8].mean() < 100               # the marker is top-left
    assert up[-h // 8:, -w // 8:].mean() > 150
    assert rectification_ssim(r.image, tpl, k) > 0.8
    assert rectification_ssim(r.image, tpl) >= rectification_ssim(r.image, tpl, k)
    assert aspect_ratio_err(r.image.shape[1::-1], tpl.shape[1::-1], k) < 0.03


def test_residual_skew_from_gt_measures_rotation():
    scene, _, gt = page_scene(0)
    good = rectify(scene, det(order_quad(gt)), CFG)
    assert residual_skew_from_gt(good.H, gt) < 1e-6
    off = rectify(scene, det(order_quad(rotate(gt, 5))), CFG)   # detector 5 degrees off
    assert abs(residual_skew_from_gt(off.H, gt) - 5.0) < 0.2


def test_aspect_ratio_err_values():
    assert aspect_ratio_err((200, 100), (200, 100), 0) == 0.0
    assert aspect_ratio_err((100, 200), (200, 100), 1) == 0.0     # a quarter turn swaps w and h
    assert aspect_ratio_err((210, 100), (200, 100), 0) == pytest.approx(np.log(1.05))
