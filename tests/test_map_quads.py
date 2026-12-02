"""P8: page quads read from the learned document map (detect/map_quads.py) and the cascade's
map_trust rule. The maps here are drawn by hand (exact pages, soft edges like the network's), so
the tests check the geometry, not the network."""
import cv2
import numpy as np
import pytest

from docscan.config import load_config
from docscan.data.assets import render_text_page
from docscan.detect.cascade import decide
from docscan.detect.features import extract_features, feature_names
from docscan.detect.map_quads import (fit_sides, map_candidates, page_regions, region_quad,
                                      suppress_conflicts)
from docscan.geometry import best_cyclic_alignment, order_quad, quad_area, quad_iou
from docscan.io_utils import get_rng
from docscan.types import Candidate

from test_detect_features import _scene_with

H, W = 600, 800


@pytest.fixture()
def cfg():
    return load_config()


def _rect(cx, cy, w, h, deg):
    return order_quad(cv2.boxPoints(((cx, cy), (w, h), deg)).astype(np.float32))


def _maps(quads, shape=(H, W), border_px=7, blur=5):
    """Interior / border probability maps of exact pages, softened like the network's output
    (the border band straddles each outline, as render_targets trains it)."""
    interior = np.zeros(shape, np.float32)
    border = np.zeros(shape, np.float32)
    for q in quads:
        cv2.fillPoly(interior, [np.round(q).astype(np.int32)], 1.0)
    for q in quads:
        cv2.polylines(border, [np.round(q).astype(np.int32)], True, 1.0, border_px)
    k = blur | 1
    return cv2.GaussianBlur(interior, (k, k), 0), cv2.GaussianBlur(border, (k, k), 0)


def _corner_err(a, b):
    return best_cyclic_alignment(order_quad(a), order_quad(b))[1]


def test_two_touching_pages_become_two_regions_and_two_quads(cfg):
    """The failure that started P8: two pages side by side, touching along a seam, were one
    outline. The map's border along the seam separates them; each gets its own exact quad."""
    a = _rect(250, 300, 300, 420, 12)
    b = a + np.float32([290, 30])   # touches / slightly overlaps a's right side
    interior, border = _maps([a, b])
    labels = page_regions(interior, border, cfg)
    assert labels.max() == 2
    cands, pages, _ = map_candidates(interior, border, cfg)
    assert len(cands) == 2 and all(c.source == "map" for c in cands)
    for gt in (a, b):
        best = max(cands, key=lambda c: quad_iou(c.quad, gt))
        assert quad_iou(best.quad, gt) > 0.9


def test_pages_joined_by_a_thin_bridge_are_cut_apart(cfg):
    """Two pages meeting at a corner: interior minus border still joins them through a few
    pixels; the seed erosion cuts the bridge."""
    a = _rect(220, 200, 260, 200, 0)
    b = _rect(480, 400, 260, 200, 0)   # corners meet near (350, 300)
    interior, border = _maps([a, b], border_px=3)
    assert page_regions(interior, border, cfg).max() == 2


def test_quad_recovers_sharp_corners_of_a_rounded_region(cfg):
    """The map rounds a page's corners; fitting lines to the sides (not taking polygon vertices)
    puts the corners back where they were."""
    gt = _rect(400, 300, 380, 260, 23)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(gt).astype(np.int32)], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    q, fit = region_quad(m, cfg)
    assert _corner_err(q, gt) < 2.0
    assert fit > 0.97


def test_page_cut_by_the_frame_gives_its_visible_part(cfg):
    gt = _rect(700, 250, 300, 380, 10)   # runs out of the right edge
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(gt).astype(np.int32)], 1)
    q, fit = region_quad(m, cfg)
    assert fit > 0.95
    assert q[:, 0].max() <= W + 2   # the visible part: no corner invented far outside the photo
    assert quad_area(q) == pytest.approx(float(m.sum()), rel=0.05)


def test_fit_sides_keeps_a_good_quad():
    gt = _rect(400, 300, 300, 200, 15).astype(np.float64)
    t = np.linspace(0, 1, 60)[:, None]
    pts = np.concatenate([gt[i] + t * (gt[(i + 1) % 4] - gt[i]) for i in range(4)])
    q = fit_sides(gt + np.float64([[3, -2], [-2, 2], [2, 3], [-3, -1]]), pts)
    assert _corner_err(q, gt) < 0.5


def _cand(q, source="contour", fit=0.95):
    q = order_quad(np.asarray(q, np.float32))
    return Candidate(cand_id=-1, quad=q, contour=None, source=source, area=quad_area(q), quad_fit=fit)


def test_suppress_drops_pieces_merges_and_spills_only(cfg):
    a = _rect(230, 300, 280, 380, 0)
    b = _rect(560, 300, 280, 380, 0)
    interior, border = _maps([a, b])
    cands, pages, labels = map_candidates(interior, border, cfg)
    assert sum(p.confident for p in pages) == 2
    c = a.mean(axis=0)
    piece = _cand(c + (a - c) * 0.5)                                  # a text block on page a
    merged = _cand([[85, 105], [705, 105], [705, 495], [85, 495]])   # both pages as one outline
    spill = _cand([[85, 105], [380, 105], [380, 595], [85, 595]])    # page a plus 100 px of desk
    near = _cand(a + 2)                                                # page a itself, 2 px off
    desk = _cand([[600, 520], [780, 520], [780, 590], [600, 590]])   # nothing the map calls a page
    kept, dropped = suppress_conflicts([piece, merged, spill, near, desk], pages, labels, interior, cfg)
    reasons = {id(c): r for c, r in dropped}
    assert reasons == {id(piece): "piece", id(merged): "merges", id(spill): "spills"}
    assert [id(k) for k in kept] == [id(near), id(desk)]


def test_suppress_never_acts_without_a_confident_page(cfg):
    interior, border = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    cands, pages, labels = map_candidates(interior, border, cfg)
    assert cands == [] and pages == []
    c = [_cand([[100, 100], [300, 100], [300, 300], [100, 300]])]
    assert suppress_conflicts(c, pages, labels, interior, cfg) == (c, [])


class _Const:
    classes_ = np.array([0, 1])

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


@pytest.mark.parametrize("source,fit,trust,accepted", [
    ("map", 0.97, True, True),        # a confident map page in the unsure band: kept without the DL head
    ("map", 0.97, False, False),      # rule off: the DL head decides (here: rejects)
    ("map", 0.80, True, False),       # not a clean region: the DL head decides
    ("contour", 0.97, True, False),   # an edge outline is never trusted this way
])
def test_map_trust_in_the_unsure_band(cfg, source, fit, trust, accepted):
    scene, cand = _scene_with(render_text_page(get_rng(3), (420, 600), "note")[0])
    cfg.cascade.map_trust.enabled = trust
    c = Candidate(0, cand.quad, None, source, cand.area, fit)
    names = feature_names(cfg)
    f = extract_features(scene, c, cfg)
    f = np.pad(f, (0, len(names) - len(f)))
    f[names.index("learned_interior")] = 0.95
    p = 0.5 * (cfg.cascade.ml.reject_lo + cfg.cascade.ml.accept_hi)   # unsure
    model = {"model": _Const(p), "feature_names": names}
    d = decide([c], f[None, :], cfg, model, dl_fn=lambda idx, p_ml: np.zeros(len(idx)))[0]
    assert d.accepted is accepted
    assert d.decided_by == ("ml" if accepted else "dl")


def test_spill_veto_keeps_a_card_whose_portrait_the_map_missed(cfg):
    """The map often leaves an ID card's portrait out of the card. The card's real outline then
    holds the map page plus 'no paper', like a page plus desk, but it has contrast on all four
    sides; the page-plus-desk outline has a side running across plain desk."""
    card = np.float32([[150, 150], [650, 150], [650, 450], [150, 450]])
    seen = np.float32([[330, 150], [650, 150], [650, 450], [330, 450]])   # the map's page: no portrait
    img = np.full((H, W, 3), 90, np.uint8)                                 # grey desk
    cv2.fillPoly(img, [card.astype(np.int32)], (235, 235, 235))            # light card ...
    cv2.rectangle(img, (170, 190), (310, 410), (60, 90, 160), -1)          # ... with a portrait
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    interior, border = _maps([seen])
    _, pages, labels = map_candidates(interior, border, cfg)
    assert len(pages) == 1 and pages[0].confident
    whole_card = _cand(card)
    page_plus_desk = _cand([[330, 150], [650, 150], [650, 590], [330, 590]])
    kept, dropped = suppress_conflicts([whole_card, page_plus_desk], pages, labels, interior, cfg, lab)
    assert [id(k) for k in kept] == [id(whole_card)]
    assert [(id(c), r) for c, r in dropped] == [(id(page_plus_desk), "spills")]
    # without the image there is no veto: both look like spills
    _, dropped = suppress_conflicts([whole_card, page_plus_desk], pages, labels, interior, cfg)
    assert len(dropped) == 2
