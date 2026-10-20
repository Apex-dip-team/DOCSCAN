"""
Member B owns this file.  OCR is a SECONDARY check only.

    run_ocr(img_gray_or_bin, cfg, k=None) -> (text, mean_conf)
        # pytesseract. k given (benchmark: orientation known from GT, see upright_rotation_k):
        # OCR once after np.rot90(img, k). k None (real photos): try cfg.eval.ocr.rotations and
        # keep the one with the highest mean word confidence.
    cer(ref, hyp)                 -> float               # character error rate (rapidfuzz Levenshtein)
    tesseract_available()         -> bool
"""
from __future__ import annotations

import re
import shutil
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from rapidfuzz.distance import Levenshtein


@lru_cache(maxsize=1)
def tesseract_available() -> bool:
    """True if the Tesseract program is installed (pytesseract is only a wrapper around it)."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def normalize_text(s: Optional[str]) -> str:
    """Collapse every run of whitespace (newlines included) to one space and trim the ends."""
    return re.sub(r"\s+", " ", s or "").strip()


def cer(ref: Optional[str], hyp: Optional[str]) -> float:
    """Character error rate: edit distance / length of the reference, after normalize_text.
    Can exceed 1 when the OCR invents a lot of text. Empty reference: 0 if hyp is empty too, else 1."""
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return Levenshtein.distance(r, h) / len(r)


def _ocr_once(img: np.ndarray, cfg) -> Tuple[str, float]:
    import pytesseract
    o = cfg.eval.ocr
    d = pytesseract.image_to_data(img, lang=str(o.lang), config=f"--psm {int(o.psm)}",
                                  output_type=pytesseract.Output.DICT)
    lines, confs = {}, []
    for i, word in enumerate(d["text"]):
        word = (word or "").strip()
        conf = float(d["conf"][i])
        if not word or conf < 0:  # conf -1 marks layout boxes, not words
            continue
        confs.append(conf)
        lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(word)
    text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
    return text, float(np.mean(confs)) if confs else 0.0


def run_ocr(img: np.ndarray, cfg, k: Optional[int] = None) -> Tuple[str, float]:
    """(text, mean word confidence 0..100). With k: one pass on np.rot90(img, k). Without k:
    every rotation in cfg.eval.ocr.rotations (degrees, multiples of 90), best confidence wins."""
    if not tesseract_available():
        raise RuntimeError("Tesseract is not installed (Ubuntu: sudo apt install tesseract-ocr)")
    if k is not None:
        return _ocr_once(np.ascontiguousarray(np.rot90(img, int(k) % 4)), cfg)
    best = ("", -1.0)
    for deg in cfg.eval.ocr.rotations:
        res = _ocr_once(np.ascontiguousarray(np.rot90(img, (int(deg) // 90) % 4)), cfg)
        if res[1] > best[1]:
            best = res
    return best
