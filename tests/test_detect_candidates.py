"""Member A: candidate detection (PLAN A2 tests)."""
import time

import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.annotations import list_annotations, load_annotation
from docscan.data.fixtures import make_fixtures
from docscan.detect.api import find_candidates
from docscan.detect.candidates import cluster_lines, hough_candidates, nms_candidates, paper_faces
from docscan.geometry import match_quads, order_quad
from docscan.io_utils import get_rng, read_image
from docscan.types import Candidate, Detection
from docscan.validate import validate_detections


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def fixture_root(tmp_path_factory):
    return make_fixtures(tmp_path_factory.mktemp("fx"), n=3)


def test_every_fixture_document_has_a_candidate(cfg, fixture_root):
    for p in list_annotations(fixture_root):
        ann = load_annotation(p)
        cands = find_candidates(read_image(ann.image_path), cfg)
        docs = [o.quad for o in ann.objects if o.kind == "document"]
        assert len(match_quads([c.quad for c in cands], docs, 0.8)) == len(docs)


def test_outputs_are_full_res_ordered_and_valid(cfg, fixture_root):
    ann = load_annotation(list_annotations(fixture_root)[0])
    scene = read_image(ann.image_path)
    cands = find_candidates(scene, cfg)
    assert [c.cand_id for c in cands] == list(range(len(cands)))
    for c in cands:
        assert c.quad.dtype == np.float32 and c.quad.shape == (4, 2)
        assert np.allclose(c.quad, order_quad(c.quad))
        assert isinstance(c.area, float) and isinstance(c.quad_fit, float) and 0 <= c.quad_fit <= 1
        if c.contour is not None:
            assert c.contour.dtype == np.int32 and c.contour.shape[1:] == (1, 2)
    dets = [Detection(det_id=c.cand_id, quad=c.quad, score=1.0, accepted=True, decided_by="heuristic",
                      source=c.source, contour=c.contour, quad_fit=c.quad_fit) for c in cands]
    validate_detections(dets, scene.shape[:2])


def test_coordinates_are_full_resolution(cfg, fixture_root):
    """A 2x upscaled scene (above detect.max_side) must give 2x quads."""
    import cv2
    ann = load_annotation(list_annotations(fixture_root)[0])
    scene = read_image(ann.image_path)
    big = cv2.resize(scene, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    docs = [o.quad * 2 for o in ann.objects if o.kind == "document"]
    cands = find_candidates(big, cfg)
    assert len(match_quads([c.quad for c in cands], docs, 0.8)) == len(docs)


@pytest.mark.parametrize("img", [
    np.full((600, 800, 3), 128, np.uint8),
    np.full((600, 800, 3), 255, np.uint8),  # blank white and light grey: the whole frame is "paper"
    np.full((600, 800, 3), 200, np.uint8),
    get_rng(0).integers(0, 256, (600, 800, 3)).astype(np.uint8),
    np.zeros((1, 1, 3), np.uint8),
    np.zeros((600, 800), np.uint8),
])
def test_no_crash_on_odd_images(cfg, img):
    out = find_candidates(img, cfg)
    assert isinstance(out, list)
    if img.size <= 3 or img.std() == 0:
        assert out == []


def test_paper_faces_when_the_whole_frame_is_paper(cfg):
    # no border or background pixel at all: this used to hang (distance transform is FLT_MAX
    # everywhere, the downscale turns it into inf/NaN and h_maxima never finishes)
    paper = np.full((240, 320), 255, np.uint8)
    out = paper_faces(paper, np.zeros_like(paper), cfg)
    assert out.shape == paper.shape and not out.any()


def test_runtime_full_size_scene(cfg, fixture_root):
    import cv2
    ann = load_annotation(list_annotations(fixture_root)[0])
    scene = cv2.resize(read_image(ann.image_path), (1600, 1200))
    find_candidates(scene, cfg)  # warm-up (imports, caches)
    t = time.perf_counter()
    find_candidates(scene, cfg)
    assert time.perf_counter() - t < 1.5


def test_hough_recovers_a_page_with_broken_outline(cfg):
    """Outline drawn as 4 separate segments with gaps: no closed contour, Hough must find it."""
    import cv2
    m = np.zeros((600, 800), np.uint8)
    q = np.array([[200, 150], [600, 170], [580, 450], [190, 430]], np.float32)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        cv2.line(m, tuple(int(v) for v in a + 0.15 * (b - a)), tuple(int(v) for v in a + 0.85 * (b - a)), 255, 1)
    cands = hough_candidates(m, cfg)
    assert cands and all(c.source == "hough" and c.contour is None for c in cands)
    assert match_quads([c.quad for c in cands], [q], 0.8)


def test_page_with_clipped_corner_is_recovered(cfg):
    """A page partly outside the frame shows a 5-sided outline: its corner is rebuilt."""
    import cv2
    from docscan.detect.candidates import _reduce_to_quad, contour_candidates
    q = np.array([[-30, 100], [300, 60], [340, 330], [10, 380]], np.float32)  # TL corner outside
    poly = np.array([[0, 96], [300, 60], [340, 330], [10, 380], [0, 230]], np.float32)  # clipped view
    rq = _reduce_to_quad(poly)
    assert rq is not None and match_quads([rq], [q], 0.95)
    m = np.zeros((450, 600), np.uint8)
    cv2.polylines(m, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], True, 255, 1)
    assert match_quads([c.quad for c in contour_candidates(m, cfg)], [q], 0.9)


def test_candidates_stay_inside_validator_margin(cfg):
    """Pages cut by the image border: rebuilt corners must not leave the allowed margin
    (validate_detections rejects quads more than 10% outside the scene)."""
    import cv2
    scene = np.full((600, 800, 3), 90, np.uint8)
    for q in ([[-120, 100], [260, 60], [300, 380], [-80, 420]],      # sticks out on the left
              [[600, -150], [900, -60], [840, 250], [560, 200]]):     # top-right corner region
        cv2.fillConvexPoly(scene, np.array(q, np.int32), (235, 235, 235))
    m = float(cfg.detect.max_outside_frac)
    for c in find_candidates(scene, cfg):
        assert np.all(c.quad[:, 0] >= -m * 800) and np.all(c.quad[:, 0] <= (1 + m) * 800)
        assert np.all(c.quad[:, 1] >= -m * 600) and np.all(c.quad[:, 1] <= (1 + m) * 600)


def _page_scene(q_true):
    import cv2
    gray = np.full((600, 800), 80, np.uint8)
    cv2.fillConvexPoly(gray, np.round(q_true * 4).astype(np.int32), 220, cv2.LINE_AA, shift=2)  # sub-pixel AA
    return cv2.GaussianBlur(gray, (3, 3), 0)


def test_refine_snaps_offset_quad_to_edges(cfg):
    from docscan.detect.candidates import refine_quad
    q_true = order_quad([[200.3, 150.7], [600.2, 170.4], [585.6, 460.1], [190.8, 440.9]])
    gray = _page_scene(q_true)
    noisy = q_true + np.array([[3, -2], [-2.5, 3], [2, 2.5], [-3, -2]], np.float32)
    ref = refine_quad(gray, noisy, cfg, scale=0.625)
    before = np.linalg.norm(noisy - q_true, axis=1).mean()
    after = np.linalg.norm(order_quad(ref) - q_true, axis=1).mean()
    # cv2's anti-aliased fill has its own half-pixel convention, so allow ~1 px of absolute error
    assert after < 1.5 and after < before / 2


def test_refine_extends_a_side_that_cuts_across_the_page(cfg):
    """Partial outline (one side 40 px inside the page): the weak side moves out to the real edge."""
    from docscan.detect.candidates import refine_quad
    q_true = order_quad([[200, 150], [600, 150], [600, 450], [200, 450]])
    gray = _page_scene(q_true)
    partial = order_quad([[200, 150], [600, 150], [600, 410], [200, 410]])
    ref = order_quad(refine_quad(gray, partial, cfg, scale=0.625))
    assert np.linalg.norm(ref - q_true, axis=1).max() < 1.5


def test_refine_keeps_quad_without_edges(cfg):
    from docscan.detect.candidates import refine_quad
    gray = np.full((400, 400), 128, np.uint8)
    q = order_quad([[100, 100], [300, 100], [300, 300], [100, 300]])
    assert np.allclose(refine_quad(gray, q, cfg), q)


def test_cluster_lines_separates_orientations():
    lines = np.array([[0, 0, 100, 0], [0, 50, 100, 52], [0, 0, 0, 100], [50, 0, 52, 100],
                      [0, 0, 70, 70], [10, 0, 80, 70], [0, 70, 70, 0], [0, 80, 70, 10]], np.float64)
    fams = cluster_lines(lines, tol_deg=10, max_families=3)
    groups = sorted(sorted(map(int, a)) + sorted(map(int, b)) for a, b in fams)
    assert groups == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_nms_keeps_one_of_duplicates():
    q = order_quad([[0, 0], [100, 0], [100, 80], [0, 80]])
    c1 = Candidate(0, q, None, "hough", 8000.0, 0.7)
    c2 = Candidate(1, q + 1, None, "contour", 8000.0, 0.95)
    c3 = Candidate(2, q + 300, None, "contour", 8000.0, 0.9)
    kept = nms_candidates([c1, c2, c3], 0.7)
    assert [c.cand_id for c in kept] == [1, 2]  # contour beats hough for the duplicate pair


def _stacked_pages_scene():
    """Two printed pages on black, the front one covering the lower page's bottom-right corner.
    Text runs to both pages' edges; the only border between the pages is the front page's soft
    shadow (a few px wide, as in a photo of overlapping sheets)."""
    import cv2
    rng = get_rng(3)
    img = np.zeros((900, 1200, 3), np.float32)
    lower = np.array([[80, 60], [640, 80], [620, 820], [60, 800]], np.float32)
    front = np.array([[420, 340], [1120, 330], [1150, 880], [400, 870]], np.float32)
    for q in (lower, front):
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, q.astype(np.int32), 255)
        sh = cv2.GaussianBlur(cv2.dilate(mask, np.ones((15, 15), np.uint8)), (0, 0), 6) / 255.0
        img *= 1 - 0.35 * sh[..., None]                   # soft shadow around the page
        page = np.full(img.shape, 245, np.float32)
        x0, y0, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 1].max()
        for y in np.arange(y0 + 34, y1 - 4, 24):         # dense lines of text, up to the edges
            words = " ".join("".join(chr(97 + int(c)) for c in rng.integers(0, 26, int(rng.integers(2, 9))))
                             for _ in range(40))
            cv2.putText(page, words, (int(x0) - 3, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        img[mask > 0] = page[mask > 0]
    return np.clip(img, 0, 255).astype(np.uint8), lower, front


def test_stacked_pages_with_text_to_the_edges_get_their_own_quads(cfg):
    """Text fused with the page borders and a faint page-on-page border used to leave no page
    closed: only the outline of both pages together was a candidate. The text-free map and the
    per-page regions give each page a quad, and the covered corner of the lower page is rebuilt."""
    img, lower, front = _stacked_pages_scene()
    quads = [c.quad for c in find_candidates(img, cfg)]
    assert match_quads(quads, [front], 0.9)
    assert match_quads(quads, [lower], 0.85)


def test_enclosing_quad_rebuilds_a_covered_corner():
    """The visible part of a page whose corner is covered: the covering border is not a page
    side, so the smallest enclosing quad extends the page's own sides to the hidden corner."""
    from docscan.detect.candidates import _enclosing_quads
    page = np.array([[0, 0], [400, 0], [400, 500], [0, 500]], np.float32)
    visible = np.array([[0, 0], [400, 0], [400, 260], [300, 270], [200, 500], [0, 500]], np.int32)
    quads = _enclosing_quads(visible.reshape(-1, 1, 2), max_growth=1.8)
    assert match_quads(quads, [page], 0.97)   # among the few kept: the classifier picks
