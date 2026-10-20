"""PLAN B3: binarization, the DIBCO loader and the lighting degradation (+ fmeasure / psnr)."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from docscan.config import load_config, resolve_path
from docscan.data.dibco import degrade_illumination, list_dibco, load_dibco
from docscan.enhance.binarize import (binarize, binarize_all, binarize_gray, remove_border_lines,
                                      remove_small_components)
from docscan.eval.enhance_metrics import fmeasure, psnr
from docscan.io_utils import get_rng, write_image
from docscan.types import BINARIZE_METHODS, EnhancedDoc
from docscan.validate import validate_binarized

CFG = load_config()


def text_page(h=500, w=400, seed=0):
    """Gray text page + its exact ink mask as DIBCO-style ground truth (0 = ink)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 230, np.uint8)
    for y in range(36, h - 16, 32):
        cv2.putText(img, "quick brown fox", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 35, 2, cv2.LINE_AA)
    gt = np.where(img < 133, 0, 255).astype(np.uint8)
    noisy = np.clip(cv2.GaussianBlur(img, (3, 3), 0.7) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return noisy, gt


def enh(gray):
    return EnhancedDoc(det_id=5, gray=gray, illum_method="none")


# ---------------------------------------------------------------- metrics
def test_fmeasure_and_psnr_by_hand():
    gt = np.array([[0, 0, 255, 255]], np.uint8)
    assert fmeasure(gt, gt) == 1.0 and psnr(gt, gt) == 100.0
    pred = np.array([[0, 255, 0, 255]], np.uint8)     # tp=1 fp=1 fn=1 -> P=R=F=0.5; 2 of 4 wrong
    assert fmeasure(pred, gt) == pytest.approx(0.5)
    assert psnr(pred, gt) == pytest.approx(10 * np.log10(2))
    assert fmeasure(np.full_like(gt, 255), gt) == 0.0  # no ink predicted
    with pytest.raises(ValueError):
        fmeasure(gt, np.zeros((2, 2), np.uint8))


# ---------------------------------------------------------------- binarization
@pytest.mark.parametrize("method", BINARIZE_METHODS)
@pytest.mark.parametrize("hw", [(500, 400), (64, 64), (20, 300), (1, 1)])
def test_every_method_gives_valid_binary_of_same_shape(method, hw):
    g, _ = text_page(*hw) if min(hw) > 40 else (np.random.default_rng(0).integers(0, 255, hw, dtype=np.uint8), None)
    b = binarize(enh(g), method, CFG)
    validate_binarized(b)
    assert b.binary.shape == g.shape and b.det_id == 5 and b.method == method


def test_binarize_all_and_unknown_method():
    g, _ = text_page()
    out = binarize_all(enh(g), CFG)
    assert list(out) == list(CFG.binarize.methods)
    with pytest.raises(ValueError):
        binarize(enh(g), "magic", CFG)


def test_baselines_find_the_text_on_a_clean_page():
    g, gt = text_page()
    for m in ("otsu", "sauvola", "tuned"):
        assert fmeasure(binarize_gray(g, m, CFG), gt) > 0.85, m


def test_tuned_beats_otsu_under_uneven_lighting():
    g, gt = text_page()
    dark = degrade_illumination(g, get_rng(7), severity=1.0)
    f_otsu = fmeasure(binarize_gray(dark, "otsu", CFG), gt)
    f_tuned = fmeasure(binarize_gray(dark, "tuned", CFG), gt)
    assert f_tuned > f_otsu + 0.3 and f_tuned > 0.85


def test_cleanup_helpers():
    ink = np.zeros((50, 60), bool)
    ink[10:20, 10:20] = True          # a real stroke (100 px)
    ink[30, 30] = True                # a speck
    assert remove_small_components(ink, 6).sum() == 100
    ink[0, :] = True                  # a desk line along the top edge
    ink[:, 59] = True                 # and along the right edge
    kept = remove_border_lines(ink, 0.01, 0.3)       # the two lines meet: one L-shaped component
    assert not kept[0, :].any() and not kept[:, 59].any() and kept[10:20, 10:20].all()
    frame = np.zeros((80, 100), bool)
    frame[:2, :] = frame[-2:, :] = frame[:, :2] = frame[:, -2:] = True   # full 2 px frame
    frame[30:50, 0:12] = True                                            # a letter touching the edge
    kept = remove_border_lines(frame, 0.01, 0.3)
    assert kept[2:-2, 2:-2].sum() == kept.sum()                       # the frame is gone
    assert kept[30:50, 2:12].all() and kept.sum() == 20 * 10           # the letter minus its 2 px edge


def test_blank_page_stays_blank_with_tuned():
    g = np.clip(np.random.default_rng(0).normal(225, 3, (300, 300)), 0, 255).astype(np.uint8)
    assert (binarize_gray(g, "tuned", CFG) == 0).mean() < 0.01


# ---------------------------------------------------------------- degradation
def test_degrade_is_deterministic_and_hurts_otsu():
    g, gt = text_page()
    a = degrade_illumination(g, get_rng(3), 0.7)
    b = degrade_illumination(g, get_rng(3), 0.7)
    assert np.array_equal(a, b) and a.shape == g.shape and a.dtype == np.uint8
    assert fmeasure(binarize_gray(a, "otsu", CFG), gt) < fmeasure(binarize_gray(g, "otsu", CFG), gt)


def test_degrade_severity_and_bounds():
    g = np.full((200, 300), 200, np.uint8)
    light = degrade_illumination(g, get_rng(1), 0.0)
    heavy = degrade_illumination(g, get_rng(1), 1.0)
    assert heavy.mean() < light.mean() < 200
    assert light.min() >= int(200 * 0.7) - 1 and heavy.min() >= int(200 * 0.2) - 1   # depth 0.3 .. 0.8


# ---------------------------------------------------------------- DIBCO loader
def _fake_dibco(root: Path):
    g, gt = text_page(120, 160)
    write_image(root / "2009" / "handwritten" / "H01.bmp", g)
    write_image(root / "2009" / "handwritten" / "H01_estGT.tiff", gt)
    write_image(root / "DIBCO2011" / "1.png", g)
    write_image(root / "DIBCO2011" / "1_gt.png", 255 - gt)          # stored inverted
    write_image(root / "H-DIBCO2016" / "imgs" / "7.bmp", g)
    write_image(root / "H-DIBCO2016" / "gt" / "7.bmp", gt)
    write_image(root / "H-DIBCO2016" / "imgs" / "8.bmp", g)          # no GT: skipped
    write_image(root / "readme_folder" / "x.png", g)                  # no year: ignored
    write_image(root / "2010" / "H02.jpg", g)                          # 2010: estimated + skeleton GT
    write_image(root / "2010" / "H02_estGT.tiff", gt)
    write_image(root / "2010" / "H02_skelGT.tiff", gt)
    write_image(root / "2013" / "imgs" / "P03.bmp", g)                 # 2009: GT folder, same file name
    write_image(root / "2013" / "DIBCO2013-GT-Test-images_printed" / "P03.tiff", gt)
    write_image(root / "2013" / "imgs" / "P03.png", g)                 # duplicate name: first one kept


def test_dibco_loader_pairs_names_and_fixes_polarity(tmp_path, caplog):
    _fake_dibco(tmp_path)
    items = list_dibco(tmp_path)
    assert [(i.year, i.name) for i in items] == [(2009, "2009/h01"), (2010, "2010/h02"), (2011, "2011/1"),
                                                 (2013, "2013/p03"), (2016, "2016/7")]
    by_name = {i.name: i for i in items}
    assert by_name["2010/h02"].gt_path.name == "H02_estGT.tiff"     # not the skeleton
    assert by_name["2013/p03"].img_path.name == "P03.bmp"
    assert "both look like" in caplog.text and "no ground truth for 8.bmp" in caplog.text
    assert [i.year for i in list_dibco(tmp_path, years=[2011, 2016])] == [2011, 2016]
    _, gt_ref = text_page(120, 160)
    for it in items:
        gray, gt = load_dibco(it)
        assert gray.shape == gt.shape and set(np.unique(gt)) <= {0, 255}
        assert (gt == 0).mean() < 0.5 and np.array_equal(gt, gt_ref)
    assert list_dibco(tmp_path / "missing") == []


DIBCO_ROOT = resolve_path(CFG.paths.data_root) / "raw" / "dibco"


@pytest.mark.skipif(not list_dibco(DIBCO_ROOT), reason="DIBCO is not downloaded")
def test_real_dibco_loads():
    for it in list_dibco(DIBCO_ROOT)[:5]:
        gray, gt = load_dibco(it)
        assert gray.shape == gt.shape and 0 < (gt == 0).mean() < 0.5


# ---------------------------------------------------------------- resolution-adaptive "tuned"
def scaled_page(scale, seed=0):
    """The same text page drawn at a given scale (small phone crop vs big scan)."""
    h, w = int(500 * scale), int(400 * scale)
    img = np.full((h, w), 230, np.uint8)
    for y in range(int(36 * scale), h - int(16 * scale), int(32 * scale)):
        cv2.putText(img, "quick brown fox", (int(20 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * scale, 35,
                    max(1, int(round(2 * scale))), cv2.LINE_AA)
    gt = np.where(img < 133, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8), gt


def test_text_height_estimate_follows_the_text_size():
    from docscan.enhance.binarize import estimate_text_height
    small, big = estimate_text_height(scaled_page(0.6)[0]), estimate_text_height(scaled_page(2.0)[0])
    assert small is not None and big is not None and big > 2 * small
    assert estimate_text_height(np.full((100, 100), 220, np.uint8)) is None


def test_text_scale_mode_works_at_any_resolution():
    """One parameter set for small crops and big scans: speck removal in px^2 of text height,
    so letters in a small crop survive (fixed 60 px would delete them)."""
    cfg_text = load_config(overrides={"binarize.tuned.scale_mode": "text", "binarize.tuned.min_component_frac": 0.1})
    cfg_fixed = load_config(overrides={"binarize.tuned.scale_mode": "fixed", "binarize.tuned.min_component_px": 60})
    small, gt_small = scaled_page(0.6)
    big, gt_big = scaled_page(2.0)
    big[100:103, 50:53] = 0                                            # a speck on the big page
    f_text_small = fmeasure(binarize_gray(small, "tuned", cfg_text), gt_small)
    f_fixed_small = fmeasure(binarize_gray(small, "tuned", cfg_fixed), gt_small)
    assert f_text_small > 0.8 and f_text_small > f_fixed_small + 0.1
    b = binarize_gray(big, "tuned", cfg_text)
    assert fmeasure(b, gt_big) > 0.8 and b[101, 51] == 255                # speck removed
