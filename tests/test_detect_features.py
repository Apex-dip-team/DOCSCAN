"""Member A: candidate features (PLAN A3 tests)."""
import time

import cv2
import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.assets import make_distractor, render_text_page
from docscan.detect.features import FEATURE_NAMES, extract_features, feature_names, rectify_thumbnail, scene_context
from docscan.geometry import order_quad, quad_area
from docscan.io_utils import get_rng
from docscan.types import Candidate


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _scene_with(page: np.ndarray, angle: float = 20.0):
    """Paste a page rotated onto a mid-grey desk; return (scene, Candidate)."""
    scene = np.full((900, 1200, 3), 110, np.uint8)
    h, w = page.shape[:2]
    c, a = np.array([600.0, 450.0]), np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    quad = (np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ rot.T + c).astype(np.float32)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(page, M, (1200, 900))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (1200, 900)) > 0
    scene[mask] = warped[mask]
    q = order_quad(quad)
    contour = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
    return scene, Candidate(0, q, contour, "contour", quad_area(q), 1.0)


def test_vector_shape_and_names(cfg):
    page, _ = render_text_page(get_rng(0), (420, 600), "note")
    scene, cand = _scene_with(page)
    v = extract_features(scene, cand, cfg)
    names = feature_names(cfg)  # base FEATURE_NAMES (+ EXTRA_NAMES with cascade.features.extended)
    assert v.shape == (len(names),) and v.dtype == np.float32
    assert len(set(names)) == len(names) and names[:len(FEATURE_NAMES)] == FEATURE_NAMES
    assert np.all(np.isfinite(v))


def test_text_page_has_more_ink_than_blank_paper(cfg):
    i = FEATURE_NAMES.index
    text_scene, tc = _scene_with(render_text_page(get_rng(1), (420, 600), "note")[0])
    rng = get_rng(2)
    blank = make_distractor(rng, "blank_paper", (420, 600))
    blank_scene, bc = _scene_with(blank)
    vt, vb = extract_features(text_scene, tc, cfg), extract_features(blank_scene, bc, cfg)
    assert vb[i("ink_frac")] < 0.01 < vt[i("ink_frac")]
    assert vt[i("n_components")] > vb[i("n_components")] + 1.0
    assert vt[i("row_autocorr_peak")] > vb[i("row_autocorr_peak")]


def test_text_lines_found_when_page_is_rotated_90(cfg):
    i = FEATURE_NAMES.index
    page = render_text_page(get_rng(3), (420, 600), "note")[0]
    s0, c0 = _scene_with(page, 0.0)
    s90, c90 = _scene_with(page, 90.0)
    a0 = extract_features(s0, c0, cfg)[i("row_autocorr_peak")]
    a90 = extract_features(s90, c90, cfg)[i("row_autocorr_peak")]
    assert abs(a0 - a90) < 0.15


@pytest.mark.parametrize("quad", [
    np.zeros((4, 2), np.float32),
    np.array([[10, 10], [11, 10], [11, 11], [10, 11]], np.float32),
    np.array([[0, 0], [100, 0], [200, 0], [300, 0]], np.float32),
    np.array([[-5000, -5000], [9000, -5000], [9000, 9000], [-5000, 9000]], np.float32),
])
def test_degenerate_quads_never_nan(cfg, quad):
    scene = np.full((300, 400, 3), 128, np.uint8)
    v = extract_features(scene, Candidate(0, quad, None, "overlap_resolved", 0.0, 1.0), cfg)
    assert v.shape == (len(feature_names(cfg)),) and np.all(np.isfinite(v))


def test_deterministic_and_contour_none(cfg):
    scene, cand = _scene_with(render_text_page(get_rng(4), (300, 700), "receipt")[0])
    v1 = extract_features(scene, cand, cfg)
    v2 = extract_features(scene, cand, cfg)
    assert np.array_equal(v1, v2)
    no_contour = Candidate(0, cand.quad, None, "hough", cand.area, 0.8)
    v3 = extract_features(scene, no_contour, cfg)
    assert v3[FEATURE_NAMES.index("solidity")] == 1.0


def test_thumbnail_keeps_aspect():
    scene = get_rng(5).integers(0, 256, (900, 1200, 3)).astype(np.uint8)
    q = order_quad([[100, 100], [700, 100], [700, 400], [100, 400]])
    t = rectify_thumbnail(scene, q, 128)
    assert t.shape == (64, 128, 3)


def test_speed_60_candidates(cfg):
    scene, cand = _scene_with(render_text_page(get_rng(6), (420, 600), "note")[0])
    ctx = scene_context(scene, cfg)  # once per scene, as run_cascade does
    extract_features(scene, cand, cfg, ctx)
    t = time.perf_counter()
    for _ in range(60):
        extract_features(scene, cand, cfg, ctx)
    assert time.perf_counter() - t < 2.0
