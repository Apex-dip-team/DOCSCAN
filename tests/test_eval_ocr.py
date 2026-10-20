"""PLAN B5: OCR evaluation. The OCR tests need the Tesseract program and skip without it."""
import cv2
import numpy as np
import pytest
from docscan.config import load_config
from docscan.eval.ocr_eval import cer, normalize_text, run_ocr, tesseract_available

CFG = load_config()
needs_tesseract = pytest.mark.skipif(not tesseract_available(), reason="Tesseract is not installed")


def test_cer_values():
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    assert cer("abc", "abc") == 0.0
    assert cer("hello  world\nagain", " hello world again ") == 0.0   # whitespace is normalised
    assert cer("", "") == 0.0 and cer("", "x") == 1.0
    assert cer("ab", "abcdef") == 2.0                                  # invented text can exceed 1
    assert normalize_text(None) == ""


def page(text_lines):
    img = np.full((60 + 40 * len(text_lines), 700), 255, np.uint8)
    for i, t in enumerate(text_lines):
        cv2.putText(img, t, (20, 50 + 40 * i), cv2.FONT_HERSHEY_DUPLEX, 1.0, 0, 2, cv2.LINE_AA)
    return img


@needs_tesseract
def test_ocr_reads_a_clean_page():
    lines = ["the quick brown fox", "jumps over the lazy dog"]
    text, conf = run_ocr(page(lines), CFG, k=0)
    assert cer("\n".join(lines), text) < 0.15 and conf > 50


@needs_tesseract
def test_rotation_search_finds_the_upright_page():
    lines = ["the quick brown fox", "jumps over the lazy dog"]
    sideways = np.ascontiguousarray(np.rot90(page(lines), 1))       # turned a quarter
    text, _ = run_ocr(sideways, CFG)                                # no k: tries all rotations
    assert cer("\n".join(lines), text) < 0.15
    text_k, _ = run_ocr(sideways, CFG, k=3)                         # k undoes the quarter turn
    assert cer("\n".join(lines), text_k) < 0.15
