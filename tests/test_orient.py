"""Automatic page orientation (enhance/orient.py)."""
import cv2
import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.assets import render_text_page
from docscan.enhance.orient import estimate_upright_k, rotate_rectified
from docscan.enhance.rectify import rectify
from docscan.eval.enhance_metrics import upright_rotation_k
from docscan.geometry import order_quad
from docscan.io_utils import get_rng
from docscan.types import Detection


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _page_scene():
    page, _ = render_text_page(get_rng(3), (600, 850), "note")
    scene = np.full((1200, 1400, 3), 90, np.uint8)
    gt = np.array([[300, 200], [900, 260], [860, 1100], [260, 1040]], np.float32)  # page's own order
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [599, 0], [599, 849], [0, 849]]), gt)
    warped = cv2.warpPerspective(page, M, scene.shape[1::-1])
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), M, scene.shape[1::-1])
    scene[mask > 0] = warped[mask > 0]
    return scene, gt


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rotate_rectified_keeps_quad_and_H_consistent(cfg, k):
    scene, gt = _page_scene()
    det = Detection(det_id=0, quad=order_quad(gt), score=1.0, accepted=True, decided_by="ml", source="contour")
    rect = rectify(scene, det, cfg)
    r2 = rotate_rectified(rect, k)
    assert np.array_equal(r2.image, np.rot90(rect.image, k))
    h, w = r2.image.shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    mapped = cv2.perspectiveTransform(np.asarray(r2.quad, np.float64).reshape(-1, 1, 2), r2.H).reshape(4, 2)
    assert np.abs(mapped - corners).max() < 1.5          # quad[i] still lands on output corner i
    assert upright_rotation_k(r2.quad, gt) == (upright_rotation_k(rect.quad, gt) - k) % 4


@pytest.mark.parametrize("turn", [0, 1, 2, 3])
def test_estimate_upright_k_on_a_printed_note(cfg, turn):
    page, _ = render_text_page(get_rng(5), (700, 1000), "note")
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    turned = np.ascontiguousarray(np.rot90(gray, turn))
    assert estimate_upright_k(turned, cfg) == (4 - turn) % 4


def test_estimate_upright_k_blank_and_tiny(cfg):
    assert estimate_upright_k(np.full((400, 300), 240, np.uint8), cfg) == 0
    assert estimate_upright_k(np.full((8, 8), 240, np.uint8), cfg) == 0
