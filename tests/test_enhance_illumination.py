"""PLAN B2: illumination correction."""
import cv2
import numpy as np
import pytest
from docscan.config import load_config
from docscan.enhance.illumination import bgsub, correct_illumination, homomorphic
from docscan.types import RectifiedDoc
from docscan.validate import validate_enhanced

CFG = load_config()


def shaded_page(h=600, w=420, text=True, seed=0):
    """A text page under a strong left-to-right light gradient plus a dark shadow blob.
    Returns (image, ink mask, paper mask away from the ink)."""
    rng = np.random.default_rng(seed)
    clean = np.full((h, w), 235, np.uint8)
    if text:
        for y in range(36, h - 20, 30):
            cv2.putText(clean, "lorem ipsum dolor", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2)
    ink = clean < 128
    yy, xx = np.mgrid[0:h, 0:w]
    light = (0.45 + 0.55 * xx / w) * (1 - 0.5 * np.exp(-(((xx - 0.6 * w) / (0.15 * w)) ** 2
                                                          + ((yy - 0.4 * h) / (0.15 * h)) ** 2)))
    img = np.clip(clean * light + rng.normal(0, 3, (h, w)), 0, 255).astype(np.uint8)
    paper = ~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return img, ink, paper


def rect_of(gray):
    return RectifiedDoc(det_id=3, image=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                        H=np.eye(3), quad=np.zeros((4, 2), np.float32))


def cfg_with(method):
    return load_config(overrides={"illum.method": method})


def test_bgsub_flattens_the_lighting_and_keeps_the_text():
    img, ink, paper = shaded_page()
    out, shadow = bgsub(img, CFG)
    assert out[paper].std() <= 0.3 * img[paper].std()          # plan: at least 70% less
    assert out[paper].mean() - out[ink].mean() > 150           # text still clearly darker
    assert shadow.shape == img.shape and shadow.dtype == np.uint8


def test_homomorphic_reduces_the_lighting_too():
    img, ink, paper = shaded_page()
    out, shadow = homomorphic(img, CFG)
    assert shadow is None
    assert out[paper].std() <= 0.75 * img[paper].std()         # weaker than bgsub (measured ~37%)
    assert out[paper].mean() - out[ink].mean() > 80


@pytest.mark.parametrize("method", ["bgsub", "homomorphic"])
def test_blank_page_is_not_turned_into_noise(method):
    img, _, paper = shaded_page(text=False)
    out = correct_illumination(rect_of(img), cfg_with(method)).gray
    assert out.std() < img.std()                               # the stretch guard at work


@pytest.mark.parametrize("method", ["none", "bgsub", "homomorphic"])
@pytest.mark.parametrize("hw", [(600, 420), (64, 64), (31, 200), (1700, 900)])
def test_shape_dtype_and_contract(method, hw):
    img, _, _ = shaded_page(*hw)
    e = correct_illumination(rect_of(img), cfg_with(method))
    validate_enhanced(e)
    assert e.gray.shape == hw and e.gray.dtype == np.uint8
    assert e.det_id == 3 and e.illum_method == method
    assert (e.shadow_map is not None) == (method == "bgsub")


def test_none_is_plain_gray():
    img, _, _ = shaded_page()
    r = rect_of(img)
    assert np.array_equal(correct_illumination(r, cfg_with("none")).gray,
                          cv2.cvtColor(r.image, cv2.COLOR_BGR2GRAY))


def test_flat_and_tiny_inputs_do_not_crash():
    for img in (np.full((64, 64), 200, np.uint8), np.zeros((8, 8), np.uint8), np.full((1, 1), 9, np.uint8)):
        for m in ("bgsub", "homomorphic"):
            assert correct_illumination(rect_of(img), cfg_with(m)).gray.shape == img.shape


def test_unknown_method_is_a_config_error():
    img, _, _ = shaded_page(64, 64)
    with pytest.raises(ValueError):
        correct_illumination(rect_of(img), cfg_with("magic"))


def test_gaussian_background_option():
    img, _, paper = shaded_page()
    out, _ = bgsub(img, load_config(overrides={"illum.bgsub.blur": "gaussian"}))
    assert out[paper].std() < 0.5 * img[paper].std()
