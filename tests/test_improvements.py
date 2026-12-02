"""Tests for the P1-P7 improvements (learned maps, hard-case data, extended features, piece merging,
frame completion, Wolf binarization, orientation second opinion)."""
import numpy as np
import pytest

from docscan.config import load_config
from docscan.geometry import quad_iou
from docscan.types import SceneAnnotation, SceneObject


@pytest.fixture(scope="module")
def cfg():
    return load_config(overrides={"detect.learned.enabled": False, "cascade.features.extended": False})


# ---------------------------------------------------------------- P1
def test_render_targets_respect_z_order():
    from docscan.detect.docseg import render_targets
    page = SceneObject(0, "document", "note", np.float32([[10, 10], [60, 10], [60, 60], [10, 60]]), 0, 0.7)
    folder = SceneObject(1, "distractor", "folder", np.float32([[40, 20], [90, 20], [90, 70], [40, 70]]), 1, 1.0)
    ann = SceneAnnotation("s", "x.jpg", 100, 80, "T1", 0, [page, folder])
    inter, border = render_targets(ann, 100, 80, border_px=1)
    assert inter[30, 20] == 1          # visible part of the page
    assert inter[30, 50] == 0          # covered by the folder
    assert inter[30, 80] == 0          # the folder itself is not a document
    assert border[30, 40] or border[30, 39]  # edge of the folder over the page is a page border
    assert not border[45, 89]          # folder edge away from any document is not


def test_docseg_input_size_keeps_4_3_and_enlarges_wide_photos():
    from docscan.detect.docseg import input_size
    assert input_size(1600, 1200, 384) == input_size(1600, 1200, 384, 288, 768) == (384, 288)
    assert input_size(1000, 750, 384, 288, 768) == (384, 288)          # the search copy of a 4:3 photo
    assert input_size(1000, 1000, 384, 288, 768) == (384, 384)         # squarer: unchanged
    assert input_size(1000, 461, 384) == (384, 192)                     # 20:9 phone photo, long-side rule
    assert input_size(1000, 461, 384, 288, 768) == (640, 288)          # ... short side kept at 288
    assert input_size(461, 1000, 384, 288, 768) == (288, 640)          # portrait
    assert input_size(1000, 250, 384, 288, 768) == (768, 192)          # 4:1 strip: long side capped


def test_wide_photo_uses_the_enlarged_map_only_if_it_sees_more_pages(monkeypatch):
    from docscan.config import load_config
    from docscan.detect import docseg
    cfg = load_config()
    plain = (np.zeros((461, 1000), np.float32), np.zeros((461, 1000), np.float32))
    big = (np.ones((461, 1000), np.float32), np.zeros((461, 1000), np.float32))
    sizes = []

    def fake_run(net, img, size):
        sizes.append(size)
        return plain if size == (384, 192) else big

    monkeypatch.setattr(docseg, "get_model", lambda cfg: "net")
    monkeypatch.setattr(docseg, "_run", fake_run)
    wide = np.zeros((461, 1000, 3), np.uint8)   # a 20:9 phone photo's search copy
    from docscan.detect.map_quads import MapPage
    page = lambda x, sure: MapPage(0, np.float32([[x, 10], [x + 100, 10], [x + 100, 200], [x, 200]]), 0.97, 1.9e4, sure)
    cases = (([], [page(0, True), page(300, True)], big),             # plain sees nothing, enlarged two pages
             ([page(0, False)], [page(0, True), page(300, True)], big),
             ([page(0, True)], [page(0, True)], plain),                # no more sure pages: plain
             ([page(0, False), page(600, False)], [page(0, True)], plain))   # enlarged lost a page: plain
    for pages_plain, pages_big, chosen in cases:
        monkeypatch.setattr(docseg, "_pages", lambda maps, cfg, a=pages_plain, b=pages_big: b if maps is big else a)
        docseg._MAPS.clear()
        assert docseg.predict_maps(wide, cfg) is chosen
    sizes.clear()
    docseg._MAPS.clear()
    docseg.predict_maps(np.zeros((750, 1000, 3), np.uint8), cfg)   # 4:3: the plain size only
    assert sizes == [(384, 288)]
    docseg._MAPS.clear()


def test_docseg_net_shapes():
    torch = pytest.importorskip("torch")
    from docscan.detect.docseg import _build_net, input_size
    net = _build_net(pretrained=False).eval()
    w, h = input_size(1600, 1200, 384)
    assert (w % 32, h % 32) == (0, 0)
    with torch.no_grad():
        y = net(torch.zeros(1, 3, h, w))
    assert tuple(y.shape) == (1, 2, h, w)


# ---------------------------------------------------------------- P2
@pytest.mark.parametrize("fn", ["render_handwritten_note", "render_business_card"])
def test_new_documents_render(fn):
    from docscan.data import assets
    out = getattr(assets, fn)(np.random.default_rng(0), (420, 260))
    img = out[0] if isinstance(out, tuple) else out
    assert img.shape == (260, 420, 3) and img.dtype == np.uint8
    assert (img < 128).mean() > 0.003  # some ink


@pytest.mark.parametrize("sub", ["screen", "plastic"])
def test_new_distractors_render(sub):
    from docscan.data.assets import make_distractor_rgba
    img, alpha = make_distractor_rgba(np.random.default_rng(1), sub, (300, 200))
    assert img.shape == (200, 300, 3)


def test_hard_profile_is_off_by_default_and_changes_only_extra_splits(cfg):
    from docscan.data.synth import apply_profile
    assert float(cfg.synth.handwritten_prob) == 0 and float(cfg.synth.stack_prob) == 0
    hard = apply_profile(cfg, "hard")
    assert float(hard.synth.stack_prob) > 0 and int(hard.synth.seed_offsets.train) != int(cfg.synth.seed_offsets.train)


# ---------------------------------------------------------------- P3
def test_extended_features_append_only(cfg):
    from docscan.detect.features import EXTRA_NAMES, FEATURE_NAMES, extract_features, feature_names
    from docscan.types import Candidate
    ext = load_config(overrides={"detect.learned.enabled": False, "cascade.features.extended": True})
    assert feature_names(cfg) == FEATURE_NAMES
    assert feature_names(ext) == FEATURE_NAMES + EXTRA_NAMES
    scene = np.full((400, 600, 3), 60, np.uint8)
    scene[100:300, 150:400] = 235  # bright page on a dark desk
    c = Candidate(0, np.float32([[150, 100], [400, 100], [400, 300], [150, 300]]), None, "contour", 50000.0)
    base, full = extract_features(scene, c, cfg), extract_features(scene, c, ext)
    assert np.allclose(full[:len(base)], base)
    assert full[len(FEATURE_NAMES)] > 0.5  # strong contrast on every side


# ---------------------------------------------------------------- P4
def test_union_of_two_halves_is_one_quad():
    from docscan.detect.cascade import _union_quad
    top = np.float32([[0, 0], [100, 0], [100, 60], [0, 60]])
    bottom = np.float32([[0, 50], [100, 50], [100, 140], [0, 140]])
    q, fit = _union_quad(top, bottom)
    assert fit > 0.98
    assert quad_iou(q, np.float32([[0, 0], [100, 0], [100, 140], [0, 140]])) > 0.98


# ---------------------------------------------------------------- P5
def test_frame_completion_rebuilds_corner_outside_the_image():
    import cv2
    from docscan.detect.candidates import frame_completion
    page = np.float32([[100, -40], [380, 10], [350, 300], [60, 260]])  # top-left corner above the image
    m = np.zeros((400, 500), np.uint8)
    cv2.fillConvexPoly(m, np.round(page).astype(np.int32), 255)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    q = frame_completion(cv2.convexHull(cs[0]), m.shape)
    assert q is not None and quad_iou(q, page) > 0.95


# ---------------------------------------------------------------- P6
def test_wolf_finds_faded_text():
    from docscan.enhance.binarize import binarize_gray
    cfg = load_config()
    g = np.full((200, 300), 235, np.uint8)
    g[90:110, 50:250:6] = 200  # faint strokes (35 levels below the paper)
    b = binarize_gray(g, "wolf", cfg)
    assert set(np.unique(b)) <= {0, 255}
    assert (b[90:110, 50:250:6] == 0).mean() > 0.9 and (b[:60] == 0).mean() < 0.01


def test_fade_ink_reduces_contrast():
    from docscan.data.dibco import fade_ink
    g = np.full((50, 50), 240, np.uint8)
    g[20:30] = 20
    f = fade_ink(g, np.random.default_rng(0))
    assert f[25].mean() > 120 and f[5].mean() >= 235  # ink much lighter, paper stays paper


# ---------------------------------------------------------------- P7
def test_receipt_prior_turns_tall_side_vertical():
    from docscan.enhance.orient import _second_opinion
    oc = load_config().rectify.orient.osd
    blank_wide = np.full((100, 300), 230, np.uint8)  # no text: OSD has no answer
    assert _second_opinion(blank_wide, 0, True, oc) == 1
    assert _second_opinion(np.full((300, 100), 230, np.uint8), 0, True, oc) == 0


def test_real_frame_portrait_turns_with_targets():
    """A portrait real photo becomes a landscape frame and its targets turn with it."""
    import cv2
    from docscan.detect.train_docseg import CACHE_SIDE, _real_frame
    img = np.zeros((400, 300, 3), np.uint8)
    img[40:160, 30:270] = 255  # white page in the top part of the portrait photo
    corners = np.array([[30, 40], [270, 40], [270, 160], [30, 160]], np.float32) / [300, 400]
    ok, buf = cv2.imencode(".png", img)
    x, y = _real_frame(buf.tobytes(), corners)
    assert x.shape == (CACHE_SIDE * 3 // 4, CACHE_SIDE, 3) and y.shape[:2] == x.shape[:2]
    page = x[..., 0] > 128
    inter = y[..., 0] > 0
    assert (page & inter).sum() / (page | inter).sum() > 0.9
    neg = _real_frame(buf.tobytes(), np.full((4, 2), np.nan, np.float32))[1]
    assert neg.sum() == 0


def test_docseg_real_training_leaves_out_every_always_excluded_source(tmp_path, monkeypatch):
    """The learned map trains on the raw DocCorner parts, not on the exports: it must drop the same
    sources the exports drop, or a leaky source left out of the exports still reaches training."""
    import docscan.data.doccorner as dc
    import docscan.detect.train_docseg as td
    monkeypatch.setattr(dc, "ALWAYS_EXCLUDED", ("midv", "leaky_a"))   # what a future exclusion looks like
    parts = tmp_path / "train_parts"
    parts.mkdir()
    src = np.array(["midv/1", "leaky_a/2", "receipts/3", "negative_coco/4"], dtype=object)
    np.savez(parts / "data-00000.npz", jpg=np.array([b"a", b"b", b"c", b"d"], dtype=object),
             corners=np.zeros((4, 4, 2), np.float32), source=src)
    import inspect
    default = inspect.signature(td._load_real).parameters["exclude"].default
    assert default is td.ALWAYS_EXCLUDED and set(default) >= {"midv"}
    jpg, _ = td._load_real(tmp_path, "train", exclude=dc.ALWAYS_EXCLUDED)
    assert jpg == [b"c", b"d"]
