"""PLAN B4: overlap stage on hand-made scenes (two pages in one outline, one page under an object)."""
import cv2
import numpy as np
import pytest
import docscan.overlap.resolve as rs
from docscan.config import load_config
from docscan.geometry import order_quad, quad_iou
from docscan.types import Detection

CFG = load_config(overrides={"overlap.enabled": True})
A = np.array([[150, 100], [450, 100], [450, 500], [150, 500]], np.float32)   # lower page
B = np.array([[380, 330], [700, 330], [700, 560], [380, 560]], np.float32)   # upper page, on A's corner


def _scene(top_value=160, occluder=False):
    img = np.full((700, 900, 3), 90, np.uint8)
    cv2.fillPoly(img, [A.astype(np.int32)], (235, 235, 235))
    cv2.fillPoly(img, [B.astype(np.int32)], (20, 20, 20) if occluder else (top_value,) * 3)
    return img


def _outline(img, region):
    """Outer contour of the pixels in `region` (what an edge-map contour of it would be)."""
    cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cs, key=cv2.contourArea).astype(np.int32)


def _det(det_id, contour, accepted, quad=None):
    q = order_quad(cv2.boxPoints(cv2.minAreaRect(contour))) if quad is None else quad
    return Detection(det_id=det_id, quad=q.astype(np.float32), score=0.9 if accepted else 0.1,
                     accepted=accepted, decided_by="ml", source="contour", contour=contour, quad_fit=0.9)


def _blob():
    img = _scene()
    return img, _outline(img, img[:, :, 0] > 120)


def accept_all(scene, cands, cfg):
    """Stand-in for A's classify_candidates: accepts every proposal, local det_ids 0..n-1."""
    return [Detection(det_id=i, quad=c.quad, score=0.8, accepted=True, decided_by="ml",
                      source=c.source, contour=c.contour, quad_fit=c.quad_fit) for i, c in enumerate(cands)]


def test_two_pages_in_one_outline_are_split():
    img, c = _blob()
    pieces = rs.split_merged_blob(_det(0, c, False), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), CFG)
    assert len(pieces) == 2
    quads = [p[1] for p in pieces]
    # the lower page's hidden corner is restored by extending its visible edges
    assert max(quad_iou(q, A) for q in quads) > 0.9 and max(quad_iou(q, B) for q in quads) > 0.9


def test_rejected_blob_is_replaced_by_judged_children():
    img, c = _blob()
    far = np.array([[[800, 600]], [[850, 600]], [[850, 650]], [[800, 650]]], np.int32)
    dets = [_det(0, far, True), _det(3, c, False), _det(5, far + 0, False)]
    out = rs.resolve_overlaps(img, dets, CFG, classify=accept_all)
    ids = [d.det_id for d in out]
    assert len(ids) == len(set(ids)) and 3 not in ids                    # parent removed
    kids = [d for d in out if d.source == "overlap_resolved"]
    assert sorted(d.det_id for d in kids) == [6, 7]                      # from max(all ids) + 1
    assert all(d.accepted for d in kids) and all(0 <= d.occlusion_est <= 1 for d in kids)
    assert out[0] is dets[0] and out[1] is dets[2]                       # the others untouched


def test_one_page_under_an_object_is_not_cut_through_the_paper():
    # the outline is page A minus the dark object on its corner: L-shaped like a blob, but a cut
    # along the object's edge would cross plain paper, so the page stays whole
    img = _scene(occluder=True)
    c = _outline(img, img[:, :, 0] > 200)
    det = _det(0, c, True, quad=A)
    assert rs.split_merged_blob(det, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), CFG) == []
    assert rs.resolve_overlaps(img, [det], CFG, classify=accept_all) == [det]


def test_a_clean_page_is_left_alone():
    img = _scene()
    c = _outline(img, cv2.fillPoly(np.zeros(img.shape[:2], np.uint8), [A.astype(np.int32)], 1) > 0)
    det = _det(0, c, True, quad=A)
    assert rs.resolve_overlaps(img, [det], CFG, classify=accept_all) == [det]


def test_oracle_mode_only_splits_accepted_parents():
    img, c = _blob()
    rej = rs.resolve_overlaps(img, [_det(0, c, False)], CFG, classify=None)
    assert [d.det_id for d in rej] == [0] and not rej[0].accepted        # nothing judges its pieces
    acc = rs.resolve_overlaps(img, [_det(0, c, True)], CFG, classify=None)
    assert [d.det_id for d in acc] == [1, 2]
    assert all(d.accepted and d.score == 0.9 and d.decided_by == "ml" for d in acc)


def test_a_child_duplicating_a_kept_detection_is_not_added():
    img, c = _blob()
    sq = A.astype(np.int32).reshape(-1, 1, 2)
    out = rs.resolve_overlaps(img, [_det(0, sq, True, quad=A), _det(1, c, False)], CFG, classify=accept_all)
    assert [d.det_id for d in out] == [0, 2]                             # only page B is new
    assert quad_iou(out[1].quad, B) > 0.9


def test_disabled_empty_and_failure_are_identity(monkeypatch):
    img, c = _blob()
    dets = [_det(0, c, False)]
    assert rs.resolve_overlaps(img, dets, load_config(), classify=accept_all) == dets
    assert rs.resolve_overlaps(img, [], CFG, classify=accept_all) == []
    nocontour = _det(0, c, True)
    nocontour.contour = None
    assert rs.resolve_overlaps(img, [nocontour], CFG, classify=accept_all) == [nocontour]

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(rs, "split_merged_blob", boom)
    assert rs.resolve_overlaps(img, dets, CFG, classify=accept_all) == dets


@pytest.mark.parametrize("poly, ok", [
    ([[0, 0], [100, 0], [100, 60], [80, 80], [0, 80]], True),           # one clipped corner
    ([[0, 0], [100, 0], [100, 80], [0, 80]], True),
    ([[0, 0], [100, 0], [0, 80]], False),                                # triangle: not a page
])
def test_complete_quad_by_line_extension(poly, ok):
    q = rs.complete_quad_by_line_extension(np.array(poly, np.float64), (500, 500))
    assert (q is not None) == ok
    if ok:
        assert quad_iou(q, np.array([[0, 0], [100, 0], [100, 80], [0, 80]], np.float32)) > 0.99


def test_complete_quad_rejects_a_corner_far_outside_the_image():
    # about 96% of this quad is inside a 1000 x 1000 image, but one corner sits 15% above it
    poly = np.array([[100, 100], [600, -150], [900, 900], [100, 900]], np.float64)
    assert rs.complete_quad_by_line_extension(poly, (1000, 1000)) is None
