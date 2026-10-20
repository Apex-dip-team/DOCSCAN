"""PLAN B5: GT-free residual skew (projection profile)."""
import cv2
import numpy as np
import pytest
from docscan.eval.enhance_metrics import residual_skew_deg


def text_page():
    img = np.full((500, 400), 235, np.uint8)
    for y in range(40, 480, 30):
        cv2.putText(img, "lorem ipsum dolor", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2)
    return img


def rotated(img, deg):
    h, w = img.shape
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0), (w, h), borderValue=235)


@pytest.mark.parametrize("deg", [0.0, 3.0, -3.0, 8.0])
def test_recovers_known_rotation(deg):
    assert abs(residual_skew_deg(rotated(text_page(), deg)) - deg) <= 0.5      # plan: within 0.5 degrees


def test_sideways_page_and_colour_input():
    side = np.ascontiguousarray(np.rot90(rotated(text_page(), 3.0)))
    assert abs(abs(residual_skew_deg(side)) - 3.0) <= 0.5
    bgr = cv2.cvtColor(rotated(text_page(), -2.0), cv2.COLOR_GRAY2BGR)
    assert abs(residual_skew_deg(bgr) + 2.0) <= 0.5


def test_blank_page_gives_zero():
    assert residual_skew_deg(np.full((120, 90), 200, np.uint8)) == 0.0
