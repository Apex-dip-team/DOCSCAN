"""
docscan.data.assets -- Member A. Source images for the synthetic scene generator (PLAN A1.2-A1.4).

PUBLIC (used by data/synth.py only):
    render_text_page(rng, size_wh, subtype)  -> (BGR, text)   # subtype "note" | "receipt"
    render_plain_page(rng, size_wh, subtype, pcfg) -> (BGR, text)  # stroke font, often framed
    make_distractor(rng, subtype, size_wh)   -> BGR           # DISTRACTOR_SUBTYPES
    BackgroundPool(raw_root, split)          .sample(rng, canvas_wh) -> BGR
                                             .sample_texture(rng, size_wh) -> BGR

Everything works with NO downloaded data: backgrounds and textures fall back to procedural
noise when `data/raw/dtd` (and the optional DocCornerDataset negatives) are missing.
"""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("docscan.data.assets")

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------
# fonts and words
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _font_dir() -> Path:
    import matplotlib  # DejaVu fonts ship with matplotlib, so no system font is needed
    return Path(matplotlib.get_data_path()) / "fonts" / "ttf"


@lru_cache(maxsize=64)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_font_dir() / name), size)


@lru_cache(maxsize=1)
def load_wordlist() -> Tuple[str, ...]:
    """Real English words (OCR is more reliable on real words than on random strings)."""
    words = (Path(__file__).with_name("wordlist.txt")).read_text(encoding="utf-8").split()
    return tuple(sorted(set(words)))


def _words(rng: np.random.Generator, n: int) -> List[str]:
    wl = load_wordlist()
    return [wl[int(i)] for i in rng.integers(0, len(wl), n)]


# ----------------------------------------------------------------------------
# procedural noise (fallback textures, paper grain, desks)
# ----------------------------------------------------------------------------
def _value_noise(rng: np.random.Generator, h: int, w: int, cell: float) -> np.ndarray:
    """Smooth noise in [0,1]: a coarse random grid upsampled with cubic interpolation."""
    gh, gw = max(2, int(h / cell) + 2), max(2, int(w / cell) + 2)
    g = rng.random((gh, gw)).astype(np.float32)
    return np.clip(cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


def _fractal(rng: np.random.Generator, h: int, w: int,
             cells: Sequence[float] = (0.5, 0.15, 0.04)) -> np.ndarray:
    """Sum of value-noise octaves (cell sizes as fractions of the long side), in [0,1]."""
    long_side = max(h, w)
    acc = np.zeros((h, w), np.float32)
    wsum = 0.0
    for i, c in enumerate(cells):
        wt = 0.5 ** i
        acc += wt * _value_noise(rng, h, w, max(2.0, c * long_side))
        wsum += wt
    acc /= wsum
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-6)


def _colorize(field: np.ndarray, c0: Sequence[float], c1: Sequence[float]) -> np.ndarray:
    """Map a [0,1] field to a BGR gradient between two colours."""
    c0, c1 = np.asarray(c0, np.float32), np.asarray(c1, np.float32)
    img = c0[None, None, :] + field[..., None] * (c1 - c0)[None, None, :]
    return np.clip(img, 0, 255).astype(np.uint8)


def _rand_color(rng: np.random.Generator, lo: int = 30, hi: int = 220) -> np.ndarray:
    return rng.integers(lo, hi + 1, 3).astype(np.float32)


def procedural_texture(rng: np.random.Generator, size_wh: Tuple[int, int]) -> np.ndarray:
    """Colourful low-frequency texture (book covers, photo prints) when no DTD files exist."""
    w, h = size_wh
    f = _fractal(rng, h, w, cells=(rng.uniform(0.2, 0.7), rng.uniform(0.05, 0.2), 0.02))
    return _colorize(f, _rand_color(rng), _rand_color(rng))


def procedural_desk(rng: np.random.Generator, size_wh: Tuple[int, int]) -> np.ndarray:
    """Desk / table background: wood grain, fabric-like noise, or a plain surface."""
    w, h = size_wh
    style = rng.choice(["wood", "fabric", "plain"], p=[0.4, 0.3, 0.3])
    if style == "wood":
        # grain: stretched noise along the board direction, warped by a sine
        base = _value_noise(rng, h, w, cell=max(h, w) * 0.4)
        y = np.arange(h, dtype=np.float32)[:, None] / max(h, 1)
        grain = 0.5 + 0.5 * np.sin(2 * np.pi * (rng.uniform(6, 20) * y + 1.5 * base))
        f = 0.3 * grain + 0.7 * _fractal(rng, h, w)  # mostly irregular: strong stripes look fake
        c0 = np.array([rng.uniform(20, 60), rng.uniform(50, 100), rng.uniform(90, 160)], np.float32)
        img = _colorize(f, c0, c0 * rng.uniform(1.2, 1.6))
        if rng.random() < 0.5:
            img = np.ascontiguousarray(np.rot90(cv2.resize(img, (h, w))))
    elif style == "fabric":
        f = 0.7 * _fractal(rng, h, w) + 0.3 * rng.random((h, w)).astype(np.float32)
        c = _rand_color(rng, 30, 200)
        img = _colorize(f, c * 0.75, np.minimum(c * 1.2, 255))
    else:
        # includes bright desks: white paper on a white desk is a realistic hard case
        c = _rand_color(rng, 40, 235)
        img = _colorize(_fractal(rng, h, w, cells=(0.8, 0.3)), c * 0.9, np.minimum(c * 1.08, 255))
    return img


def dark_desk(rng: np.random.Generator, size_wh: Tuple[int, int]) -> np.ndarray:
    """Plain dark surface (black or dark grey cloth, a dark table, a product shot on black)."""
    w, h = size_wh
    c = np.full(3, rng.uniform(5, 70), np.float32) * rng.uniform(0.85, 1.15, 3).astype(np.float32)
    return _colorize(_fractal(rng, h, w, cells=(0.8, 0.3)), c * 0.85, c * 1.15)


def _paper_grain(rng: np.random.Generator, img: np.ndarray, sigma: float) -> np.ndarray:
    """Fine noise plus slow brightness variation, like real paper under a camera."""
    h, w = img.shape[:2]
    slow = (_value_noise(rng, h, w, max(h, w) * 0.5) - 0.5) * 10.0
    fine = rng.normal(0.0, sigma, (h, w)).astype(np.float32)
    return np.clip(img.astype(np.float32) + (slow + fine)[..., None], 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# A1.2 rendered text pages (documents with known text)
# ----------------------------------------------------------------------------
def _paper_rgb(rng: np.random.Generator, subtype: str) -> Tuple[int, int, int]:
    if subtype == "receipt":  # thermal paper: slightly grey / cool
        v = int(rng.integers(228, 250))
        return (v, v, min(255, v + int(rng.integers(0, 6))))
    v = int(rng.integers(238, 254))  # white to cream
    return (v, v - int(rng.integers(0, 8)), v - int(rng.integers(0, 22)))


def _ink_rgb(rng: np.random.Generator, subtype: str) -> Tuple[int, int, int]:
    if subtype == "note" and rng.random() < 0.3:  # blue ballpoint-like ink
        return (int(rng.integers(10, 50)), int(rng.integers(20, 60)), int(rng.integers(90, 160)))
    v = int(rng.integers(10, 70)) if subtype == "note" else int(rng.integers(30, 90))  # receipts fade
    return (v, v, v)


def _render_note(rng, draw: ImageDraw.ImageDraw, w: int, h: int, ink, tcfg) -> List[str]:
    family = str(rng.choice(["DejaVuSans", "DejaVuSerif"]))
    size = int(round(h * rng.uniform(*tcfg.note_font_frac)))
    font = _font(f"{family}.ttf", size)
    bold = _font(f"{family}-Bold.ttf", int(size * 1.25))
    mx, my = tcfg.get("note_margin_frac", [[0.07, 0.11], [0.06, 0.10]])
    margin_x, margin_y = int(w * rng.uniform(*mx)), int(h * rng.uniform(*my))
    usable_w = w - 2 * margin_x
    line_h = int(size * rng.uniform(1.35, 1.7))
    n_lines = int(rng.integers(tcfg.note_lines[0], tcfg.note_lines[1] + 1))

    lines: List[str] = []
    y = margin_y
    if rng.random() < 0.6:  # a title line
        title = " ".join(_words(rng, int(rng.integers(1, 4)))).title()
        if draw.textlength(title, font=bold) <= usable_w and y + int(size * 1.25) <= h - margin_y:
            draw.text((margin_x, y), title, font=bold, fill=ink)
            lines.append(title)
            y += int(line_h * 1.5)
    while len(lines) < n_lines and y + size <= h - margin_y:
        # fill each line to a random fraction of the width (ragged right, like real notes)
        target = usable_w * rng.uniform(0.55, 1.0)
        words: List[str] = []
        for wd in _words(rng, 20):
            trial = " ".join(words + [wd])
            if draw.textlength(trial, font=font) > target:
                break
            words.append(wd)
        if not words:
            break
        line = " ".join(words)
        if rng.random() < 0.15:
            line = line.capitalize() + "."
            if draw.textlength(line, font=font) > usable_w:
                line = " ".join(words)
        draw.text((margin_x, y), line, font=font, fill=ink)
        lines.append(line)
        y += line_h
    return lines


def _render_receipt(rng, draw: ImageDraw.ImageDraw, w: int, h: int, ink, tcfg) -> List[str]:
    n_chars = int(rng.integers(tcfg.receipt_chars[0], tcfg.receipt_chars[1] + 1))
    margin_x = int(w * 0.06)
    # DejaVu Sans Mono advance width is 0.602 em: choose the size so n_chars fill the width
    size = max(6, int((w - 2 * margin_x) / (n_chars * 0.602)))
    font = _font("DejaVuSansMono.ttf", size)
    line_h = int(size * rng.uniform(1.25, 1.45))
    y, y_max = int(h * 0.04), h - int(h * 0.03) - size
    lines: List[str] = []

    def put(text: str, align: str = "left") -> bool:
        nonlocal y
        if y > y_max:
            return False
        text = text[:n_chars]
        pad = n_chars - len(text)
        if align == "center":
            text = " " * (pad // 2) + text
        draw.text((margin_x, y), text, font=font, fill=ink)
        lines.append(text.rstrip())
        y += line_h
        return True

    def priced(name: str, price: float) -> str:
        p = f"{price:.2f}"
        return name[: n_chars - len(p) - 1].ljust(n_chars - len(p)) + p

    put(" ".join(_words(rng, int(rng.integers(1, 3)))).upper(), "center")
    put(f"{int(rng.integers(1, 999))} {_words(rng, 1)[0].upper()} STREET", "center")
    put(f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}/20{int(rng.integers(18, 27))}"
        f" {int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}")
    put("-" * n_chars)
    total, n_items = 0.0, int(rng.integers(3, 25))
    for _ in range(n_items):
        if y > y_max - 4 * line_h:  # keep room for the total block
            break
        price = float(rng.integers(50, 5000)) / 100.0
        name = " ".join(_words(rng, int(rng.integers(1, 3)))).upper()
        if put(priced(name, price)):
            total += price
    put("-" * n_chars)
    tax = round(total * 0.08, 2)
    put(priced("TAX", tax))
    put(priced("TOTAL", total + tax))
    put("THANK YOU", "center")
    return lines


def render_text_page(rng: np.random.Generator, size_wh: Tuple[int, int], subtype: str,
                     tcfg=None) -> Tuple[np.ndarray, str]:
    """Render a `note` (serif/sans prose) or `receipt` (monospace items + prices) page.

    Returns (BGR uint8 (h,w,3), text). `text` is EXACTLY the visible lines joined by "\\n":
    lines that would not fit are never drawn and never included (OCR ground truth).
    `tcfg` is `cfg.synth.templates` (defaults from the YAML when None).
    """
    if subtype not in ("note", "receipt"):
        raise ValueError(f"render_text_page: subtype must be note|receipt, got {subtype!r}")
    if tcfg is None:
        from ..config import load_config
        tcfg = load_config().synth.templates
    w, h = int(size_wh[0]), int(size_wh[1])
    pil = Image.new("RGB", (w, h), _paper_rgb(rng, subtype))
    draw = ImageDraw.Draw(pil)
    ink = _ink_rgb(rng, subtype)
    lines = (_render_note if subtype == "note" else _render_receipt)(rng, draw, w, h, ink, tcfg)
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return _paper_grain(rng, bgr, sigma=float(rng.uniform(1.0, 3.0))), "\n".join(lines)


_HERSHEY = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN)


def render_plain_page(rng: np.random.Generator, size_wh: Tuple[int, int], subtype: str,
                      pcfg) -> Tuple[np.ndarray, str]:
    """A simply printed page: OpenCV stroke font, large text, often a printed frame or form rules
    (forms, certificates, quick printouts). Same contract as `render_text_page`: `text` is
    exactly the drawn lines. `pcfg` is `cfg.synth.plain_page`."""
    if subtype not in ("note", "receipt"):
        raise ValueError(f"render_plain_page: subtype must be note|receipt, got {subtype!r}")
    w, h = int(size_wh[0]), int(size_wh[1])
    img = np.full((h, w, 3), int(rng.integers(232, 252)), np.uint8)
    ink = (int(rng.integers(10, 70)),) * 3
    font = _HERSHEY[int(rng.integers(0, len(_HERSHEY)))]
    base_h = cv2.getTextSize("Ag", font, 1.0, 1)[0][1]
    glyph_h = h * rng.uniform(*pcfg.font_frac) if subtype == "note" else w * rng.uniform(*pcfg.receipt_font_frac)
    scale = max(0.3, glyph_h / max(base_h, 1))
    thick = max(1, int(round(scale * rng.uniform(1.0, 2.0))))
    pad = 0
    if rng.random() < float(pcfg.frame_prob):  # printed frame, like a form or a certificate
        inset = int(round(min(w, h) * rng.uniform(*pcfg.frame_inset_frac)))
        ft = max(1, int(round(min(w, h) * rng.uniform(*pcfg.frame_thick_frac))))
        cv2.rectangle(img, (inset, inset), (w - 1 - inset, h - 1 - inset), ink, ft, cv2.LINE_AA)
        pad = inset + ft
    mx = pad + int(w * rng.uniform(0.03, 0.08))
    usable = w - mx - pad - int(w * 0.03)
    line_h = int(glyph_h * rng.uniform(1.6, 2.2))
    rules = rng.random() < float(pcfg.rule_prob)
    lines: List[str] = []
    y = pad + int(h * rng.uniform(0.03, 0.08)) + int(glyph_h)
    while y <= h - pad - int(h * 0.03):
        words: List[str] = []
        target = usable * rng.uniform(0.4, 1.0)
        for wd in _words(rng, 12):
            wd = wd.encode("ascii", "ignore").decode() or "x"  # stroke fonts are ASCII only
            if cv2.getTextSize(" ".join(words + [wd]), font, scale, thick)[0][0] > target:
                break
            words.append(wd)
        if not words:
            break
        line = " ".join(words)
        cv2.putText(img, line, (mx, y), font, scale, ink, thick, cv2.LINE_AA)
        if rules:  # a form field: a rule after the label
            x0 = mx + cv2.getTextSize(line, font, scale, thick)[0][0] + int(glyph_h * 0.5)
            if x0 < mx + usable - glyph_h:
                cv2.line(img, (x0, y + 2), (mx + usable, y + 2), ink, max(1, thick // 2), cv2.LINE_AA)
        lines.append(line)
        y += line_h
    return _paper_grain(rng, img, sigma=float(rng.uniform(0.5, 2.5))), "\n".join(lines)


# ----------------------------------------------------------------------------
# A1.3 distractors
# ----------------------------------------------------------------------------
def _blank_paper(rng, w: int, h: int, tcfg, texture=None) -> np.ndarray:
    v = int(rng.integers(225, 254))
    img = np.full((h, w, 3), (v - int(rng.integers(0, 20)), v - int(rng.integers(0, 8)), v), np.uint8)
    if rng.random() < tcfg.ruled_prob:
        # ruled paper WITHOUT text: periodic lines look like text rows, a deliberate hard negative
        gap = max(4, int(h * rng.uniform(0.025, 0.04)))
        blue = (int(rng.integers(180, 230)), int(rng.integers(150, 200)), int(rng.integers(100, 160)))
        thick = max(1, h // 600)
        for y in range(int(h * rng.uniform(0.08, 0.15)), h - gap // 2, gap):
            cv2.line(img, (0, y), (w - 1, y), blue, thick, cv2.LINE_AA)
        if rng.random() < 0.7:
            x = int(w * rng.uniform(0.1, 0.15))
            cv2.line(img, (x, 0), (x, h - 1), (90, 90, 220), thick, cv2.LINE_AA)
    return _paper_grain(rng, img, sigma=float(rng.uniform(1.0, 3.0)))


def _folder(rng, w: int, h: int, tcfg, texture=None) -> np.ndarray:
    palette = [(80, 170, 215), (160, 90, 40), (40, 40, 170), (60, 140, 60), (90, 90, 90), (40, 160, 200)]
    c = np.asarray(palette[int(rng.integers(0, len(palette)))], np.float32) * rng.uniform(0.8, 1.2)
    if rng.random() < 0.5:
        img = _colorize(np.linspace(0, 1, h, dtype=np.float32)[:, None].repeat(w, 1), c, c * rng.uniform(0.7, 0.95))
    else:
        img = np.clip(np.full((h, w, 3), c), 0, 255).astype(np.uint8)
    # a darker tab band along the top and a crease near it
    tab_h = max(2, int(h * rng.uniform(0.05, 0.1)))
    x0 = int(w * rng.uniform(0.0, 0.5))
    x1 = min(w, x0 + int(w * rng.uniform(0.25, 0.45)))
    img[:tab_h, x0:x1] = np.clip(img[:tab_h, x0:x1].astype(np.float32) * 0.8, 0, 255).astype(np.uint8)
    cv2.line(img, (0, tab_h), (w - 1, tab_h), tuple(float(v) * 0.7 for v in c), max(1, h // 300), cv2.LINE_AA)
    if rng.random() < 0.4:  # a white label sticker
        lw, lh = int(w * rng.uniform(0.2, 0.35)), int(h * rng.uniform(0.06, 0.1))
        lx, ly = int(w * rng.uniform(0.1, 0.6)), int(h * rng.uniform(0.2, 0.6))
        cv2.rectangle(img, (lx, ly), (lx + lw, ly + lh), (235, 240, 240), -1)
    return _paper_grain(rng, img, sigma=float(rng.uniform(1.0, 2.5)))


def _book(rng, w: int, h: int, tcfg, texture=None) -> np.ndarray:
    img = texture.copy() if texture is not None else procedural_texture(rng, (w, h))
    # darken / tint so covers are not paper-like
    img = np.clip(img.astype(np.float32) * rng.uniform(0.5, 0.95), 0, 255).astype(np.uint8)
    border = max(2, int(min(w, h) * rng.uniform(0.03, 0.06)))
    col = tuple(int(v) for v in _rand_color(rng, 120, 240))
    cv2.rectangle(img, (border, border), (w - 1 - border, h - 1 - border), col, max(1, border // 3), cv2.LINE_AA)
    spine = int(w * rng.uniform(0.05, 0.1))
    img[:, :spine] = np.clip(img[:, :spine].astype(np.float32) * 0.6, 0, 255).astype(np.uint8)
    if rng.random() < tcfg.book_title_prob:
        # large title text: text-like, but not a document (hard negative)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        title = " ".join(_words(rng, int(rng.integers(1, 3)))).upper()
        size = max(8, int(h * rng.uniform(0.06, 0.1)))
        font = _font("DejaVuSerif-Bold.ttf", size)
        while size > 8 and draw.textlength(title, font=font) > 0.8 * (w - spine):
            size = int(size * 0.85)
            font = _font("DejaVuSerif-Bold.ttf", size)
        x = spine + int((w - spine - draw.textlength(title, font=font)) / 2)
        draw.text((x, int(h * rng.uniform(0.15, 0.35))), title, font=font, fill=col[::-1])
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img


def _photo(rng, w: int, h: int, tcfg, texture=None) -> np.ndarray:
    border = max(2, int(min(w, h) * rng.uniform(0.04, 0.08)))
    v = int(rng.integers(230, 252))
    img = np.full((h, w, 3), v, np.uint8)
    iw, ih = w - 2 * border, h - 2 * border - (int(h * 0.12) if rng.random() < 0.3 else 0)  # polaroid chin
    ih = max(2, ih)
    inner = cv2.resize(texture, (iw, ih)) if texture is not None else procedural_texture(rng, (iw, ih))
    img[border:border + ih, border:border + iw] = inner
    return img


def _device(rng, w: int, h: int, tcfg, texture=None) -> Tuple[np.ndarray, np.ndarray]:
    body = int(rng.integers(10, 50))
    img = np.full((h, w, 3), body, np.uint8)
    bez = max(2, int(min(w, h) * rng.uniform(0.04, 0.08)))
    screen = np.array([rng.uniform(15, 60), rng.uniform(15, 60), rng.uniform(20, 80)], np.float32)
    img[bez:h - bez, bez:w - bez] = screen.astype(np.uint8)
    # diagonal glare gradient over the glass
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / max(w, 1) + yy / max(h, 1)) / 2.0
    c = rng.uniform(0.2, 0.6)
    glare = np.exp(-((t - c) ** 2) / (2 * rng.uniform(0.03, 0.1) ** 2)) * rng.uniform(40, 110)
    img = np.clip(img.astype(np.float32) + glare[..., None], 0, 255).astype(np.uint8)
    # rounded corners: alpha mask so the desk shows through the corners
    alpha = np.zeros((h, w), np.uint8)
    r = max(1, int(min(w, h) * rng.uniform(0.04, 0.1)))
    cv2.rectangle(alpha, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(alpha, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (w - 1 - r, h - 1 - r), (r, h - 1 - r)):
        cv2.circle(alpha, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return img, alpha


def _screen(rng, w: int, h: int, tcfg, texture=None) -> np.ndarray:
    """Monitor / laptop screen showing application windows: white panels with lines of text inside
    a dark bezel. Looks a lot like a document from far away (hard negative: windows on a monitor
    were accepted as pages on a real desk photo)."""
    bez = max(2, int(min(w, h) * rng.uniform(0.03, 0.07)))
    img = np.full((h, w, 3), int(rng.integers(10, 45)), np.uint8)
    desk = _rand_color(rng, 40, 200)
    sw, sh = w - 2 * bez, h - 2 * bez
    scr = _colorize(_fractal(rng, sh, sw, cells=(0.8, 0.3)), desk * 0.8, np.minimum(desk * 1.1, 255))
    for _ in range(int(rng.integers(1, 4))):  # application windows
        ww, wh = int(sw * rng.uniform(0.35, 0.8)), int(sh * rng.uniform(0.35, 0.85))
        x0, y0 = int(rng.integers(0, max(1, sw - ww))), int(rng.integers(0, max(1, sh - wh)))
        cv2.rectangle(scr, (x0, y0), (x0 + ww, y0 + wh), (int(rng.integers(235, 256)),) * 3, -1)
        bar = max(2, int(wh * rng.uniform(0.05, 0.1)))
        cv2.rectangle(scr, (x0, y0), (x0 + ww, y0 + bar), tuple(int(v) for v in _rand_color(rng, 60, 220)), -1)
        lh = max(3, int(wh * rng.uniform(0.03, 0.06)))
        for y in range(y0 + bar + lh, y0 + wh - lh, int(lh * 1.6)):
            if rng.random() < 0.15:  # coloured block (toolbar, image, chart)
                cv2.rectangle(scr, (x0 + lh, y), (x0 + int(ww * rng.uniform(0.3, 0.9)), y + 2 * lh),
                              tuple(int(v) for v in _rand_color(rng, 60, 230)), -1)
                continue
            x1 = x0 + lh + int((ww - 2 * lh) * rng.uniform(0.3, 1.0))
            cv2.line(scr, (x0 + lh, y), (x1, y), (int(rng.integers(20, 90)),) * 3, max(1, lh // 3))
    img[bez:bez + sh, bez:bez + sw] = scr
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)  # emitted light + a glare band on the glass
    t = (xx / max(w, 1) + yy / max(h, 1)) / 2.0
    glare = np.exp(-((t - rng.uniform(0.2, 0.8)) ** 2) / (2 * rng.uniform(0.05, 0.15) ** 2)) * rng.uniform(0, 50)
    return np.clip(img.astype(np.float32) * rng.uniform(0.9, 1.15) + glare[..., None], 0, 255).astype(np.uint8)


def _plastic(rng, w: int, h: int, tcfg, texture=None) -> Tuple[np.ndarray, np.ndarray]:
    """Glossy white / light grey plastic surface (tray, printer lid, whiteboard): bright, colourless
    and rectangular like paper, but with a specular sheen and no text (hard negative)."""
    v = rng.uniform(200, 250)
    tint = rng.uniform(0.95, 1.03, 3).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * xx / max(w, 1) + np.sin(ang) * yy / max(h, 1))
    base = v * (1 - rng.uniform(0.05, 0.2) * (grad - grad.min()) / max(float(np.ptp(grad)), 1e-6))
    t = (xx / max(w, 1) - yy / max(h, 1))
    sheen = np.exp(-((t - rng.uniform(-0.5, 0.5)) ** 2) / (2 * rng.uniform(0.02, 0.08) ** 2)) * rng.uniform(10, 40)
    img = np.clip((base + sheen)[..., None] * tint, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(0, 4))):  # small objects lying on it (pens, clips, a phone)
        c = (int(rng.integers(10, 120)),) * 3
        p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        L = rng.uniform(0.1, 0.4) * max(w, h)
        a = rng.uniform(0, np.pi)
        p1 = (int(p0[0] + L * np.cos(a)), int(p0[1] + L * np.sin(a)))
        cv2.line(img, p0, p1, c, max(2, int(min(w, h) * rng.uniform(0.01, 0.03))), cv2.LINE_AA)
    alpha = np.zeros((h, w), np.uint8)
    r = max(1, int(min(w, h) * rng.uniform(0.0, 0.06)))
    cv2.rectangle(alpha, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(alpha, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (w - 1 - r, h - 1 - r), (r, h - 1 - r)):
        cv2.circle(alpha, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return _paper_grain(rng, img, sigma=float(rng.uniform(0.5, 1.5))), alpha


_DISTRACTORS = {"blank_paper": _blank_paper, "folder": _folder, "book": _book,
                "photo": _photo, "device": _device, "screen": _screen, "plastic": _plastic}


# ----------------------------------------------------------------------------
# P2: documents the first generator never drew (handwriting, business cards)
# ----------------------------------------------------------------------------
def _cursive_word(rng, x0: float, base: float, xh: float, width: float, slant: float) -> np.ndarray:
    """Polyline of one pseudo-cursive word: a looping stroke along the baseline (letters joined),
    with an occasional ascender / descender loop. Not real letters, but the texture of handwriting:
    connected strokes, loops, irregular height, a common slant."""
    n_letters = max(2, int(width / (xh * rng.uniform(0.55, 0.8))))
    pts = []
    x = x0
    step = width / n_letters
    for i in range(n_letters):
        kind = rng.random()
        hgt = xh * rng.uniform(0.75, 1.1)
        if kind < 0.18:
            hgt = xh * rng.uniform(1.8, 2.5)     # ascender (l, h, k, b)
        elif kind < 0.28:
            hgt = -xh * rng.uniform(1.0, 1.6)    # descender (g, y, p)
        ts = np.linspace(0, 1, 10)
        xs = x + ts * step + 0.35 * step * np.sin(2 * np.pi * ts)  # the loop: back-and-forth in x
        ys = base - (hgt if hgt > 0 else 0) * np.sin(np.pi * ts) ** 2 + (-hgt if hgt < 0 else 0) * np.sin(np.pi * ts) ** 2 * (ts > 0.5)
        pts += list(zip(xs, ys))
        x += step
    p = np.asarray(pts, np.float64)
    p[:, 0] += (base - p[:, 1]) * slant  # common slant
    p[:, 1] += rng.normal(0, xh * 0.04, len(p))
    return p


def render_handwritten_note(rng: np.random.Generator, size_wh: Tuple[int, int]) -> np.ndarray:
    """A handwritten letter or note: white, cream or yellowed paper (sometimes ruled), lines of
    pseudo-cursive in ballpoint / fountain-pen ink. No text ground truth (OCR skips it)."""
    w, h = int(size_wh[0]), int(size_wh[1])
    old = rng.random() < 0.35
    paper = (np.array([rng.uniform(150, 200), rng.uniform(200, 230), rng.uniform(225, 245)]) if old
             else np.array(_paper_rgb(rng, "note")[::-1], np.float64))
    img = np.full((h, w, 3), paper, np.float32)
    if old:  # stains and darker edges of an old page
        f = _fractal(rng, h, w, cells=(0.5, 0.15, 0.05))
        img *= (0.85 + 0.15 * f)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    xh = h * rng.uniform(0.008, 0.02)            # x-height
    line_gap = xh * rng.uniform(3.0, 4.5)
    mx, my = w * rng.uniform(0.05, 0.12), h * rng.uniform(0.05, 0.1)
    if rng.random() < 0.3:  # ruled paper
        for y in np.arange(my + line_gap, h - my, line_gap):
            cv2.line(img, (0, int(y)), (w - 1, int(y)), (200, 170, 140), max(1, h // 700), cv2.LINE_AA)
    ink = ((int(rng.integers(90, 170)), int(rng.integers(30, 70)), int(rng.integers(10, 50))) if rng.random() < 0.5
           else (int(rng.integers(10, 60)),) * 3 if rng.random() < 0.6
           else (int(rng.integers(20, 50)), int(rng.integers(40, 70)), int(rng.integers(70, 110))))  # blue/black/brown (BGR)
    thick = max(1, int(round(xh * rng.uniform(0.12, 0.22))))
    slant = rng.uniform(0.1, 0.45)
    y = my + line_gap
    full = rng.random() < 0.7                  # letters fill the page; short notes stop early
    n_lines = int((h - 2 * my) / line_gap) if full else int(rng.integers(3, 9))
    for _ in range(n_lines):
        if y > h - my:
            break
        x = mx + (w * rng.uniform(0.0, 0.08) if rng.random() < 0.2 else 0)  # indented paragraph
        right = w - mx - w * rng.uniform(0.0, 0.15)
        while x < right - 2 * xh:
            ww = min(right - x, xh * rng.uniform(2.0, 7.0))
            p = _cursive_word(rng, x, y, xh, ww, slant)
            cv2.polylines(img, [np.round(p * 8).astype(np.int32).reshape(-1, 1, 2)], False, ink, thick,
                          cv2.LINE_AA, shift=3)
            x += ww + xh * rng.uniform(0.8, 1.6)
        y += line_gap * rng.uniform(0.95, 1.05)
    if rng.random() < 0.4:  # a signature-like flourish
        p = _cursive_word(rng, w * 0.55, y + line_gap, xh * 1.5, w * 0.3, slant)
        cv2.polylines(img, [np.round(p * 8).astype(np.int32).reshape(-1, 1, 2)], False, ink, thick + 1, cv2.LINE_AA, shift=3)
    return _paper_grain(rng, img, sigma=float(rng.uniform(1.0, 3.0)))


def render_business_card(rng: np.random.Generator, size_wh: Tuple[int, int]) -> Tuple[np.ndarray, str]:
    """A business card: logo + company, a large name, a title, a few small contact lines; white,
    cream or a pale colour, sometimes a coloured band. Returns (BGR, text)."""
    w, h = int(size_wh[0]), int(size_wh[1])
    bg = (np.array([rng.uniform(235, 255)] * 3) if rng.random() < 0.7
          else np.minimum(_rand_color(rng, 150, 255) * 0.3 + 180, 255))
    pil = Image.new("RGB", (w, h), tuple(int(v) for v in bg[::-1]))
    draw = ImageDraw.Draw(pil)
    accent = tuple(int(v) for v in _rand_color(rng, 20, 200)[::-1])
    ink = (int(rng.integers(10, 60)),) * 3
    family = str(rng.choice(["DejaVuSans", "DejaVuSerif"]))
    lines: List[str] = []
    if rng.random() < 0.35:  # coloured band along one edge
        bh = int(h * rng.uniform(0.08, 0.2))
        draw.rectangle([0, h - bh, w, h] if rng.random() < 0.5 else [0, 0, w, bh], fill=accent)
    centred = rng.random() < 0.35
    m = int(w * rng.uniform(0.06, 0.1))
    y = int(h * rng.uniform(0.08, 0.16))
    s = int(h * rng.uniform(0.07, 0.11))
    company = " ".join(_words(rng, int(rng.integers(1, 3)))).title()
    if rng.random() < 0.8:  # logo: a coloured shape next to (or above) the company name
        r = int(s * 0.7)
        shape = rng.integers(0, 3)
        box = [m, y, m + 2 * r, y + 2 * r]
        (draw.ellipse if shape == 0 else draw.rectangle)(box, fill=accent) if shape < 2 else \
            draw.polygon([(m + r, y), (m + 2 * r, y + 2 * r), (m, y + 2 * r)], fill=accent)
    fb = _font(f"{family}-Bold.ttf", s)
    cx = m + int(s * 1.8)
    draw.text((cx, y), company, font=fb, fill=accent)
    lines.append(company)
    name = " ".join(_words(rng, 2)).title()
    fn = _font(f"{family}-Bold.ttf", int(s * rng.uniform(1.1, 1.5)))
    y = int(h * rng.uniform(0.35, 0.45))
    nx = (w - draw.textlength(name, font=fn)) / 2 if centred else m
    draw.text((nx, y), name, font=fn, fill=ink)
    lines.append(name)
    fs = _font(f"{family}.ttf", max(6, int(s * rng.uniform(0.55, 0.75))))
    y += int(s * 1.7)
    title = " ".join(_words(rng, int(rng.integers(1, 3)))).title()
    draw.text(((w - draw.textlength(title, font=fs)) / 2 if centred else m, y), title, font=fs, fill=ink)
    lines.append(title)
    y += int(s * 1.4)
    for _ in range(int(rng.integers(2, 5))):  # phone, mail, address
        if y > h - int(s * 1.2):
            break
        kind = rng.integers(0, 3)
        txt = (f"Tel {rng.integers(100, 999)}-{rng.integers(1000, 9999)}" if kind == 0 else
               f"{_words(rng, 1)[0]}@{_words(rng, 1)[0]}.com" if kind == 1 else
               f"{rng.integers(1, 200)} {' '.join(_words(rng, 2)).title()} St")
        draw.text(((w - draw.textlength(txt, font=fs)) / 2 if centred else m, y), txt, font=fs, fill=ink)
        lines.append(txt)
        y += int(s * 0.95)
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return _paper_grain(rng, bgr, sigma=float(rng.uniform(0.5, 2.0))), "\n".join(lines)


def light_desk(rng: np.random.Generator, size_wh: Tuple[int, int]) -> np.ndarray:
    """White / very light desk (white table, white sheet): white-on-white is a known failure."""
    w, h = size_wh
    c = np.full(3, rng.uniform(200, 245), np.float32) * rng.uniform(0.95, 1.04, 3).astype(np.float32)
    return _colorize(_fractal(rng, h, w, cells=(0.8, 0.3)), c * 0.94, np.minimum(c * 1.04, 255))


def make_distractor_rgba(rng: np.random.Generator, subtype: str, size_wh: Tuple[int, int],
                         tcfg=None, texture: Optional[np.ndarray] = None
                         ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Like `make_distractor` but also returns an alpha mask (uint8, 255 = opaque) or None.
    `texture` (BGR, size_wh) is used for book covers and photo prints when given."""
    if subtype not in _DISTRACTORS:
        raise ValueError(f"unknown distractor subtype {subtype!r}")
    if tcfg is None:
        from ..config import load_config
        tcfg = load_config().synth.templates
    w, h = max(2, int(size_wh[0])), max(2, int(size_wh[1]))
    if texture is not None:
        texture = cv2.resize(texture, (w, h), interpolation=cv2.INTER_AREA)
    out = _DISTRACTORS[subtype](rng, w, h, tcfg, texture)
    return out if isinstance(out, tuple) else (out, None)


def make_distractor(rng: np.random.Generator, subtype: str, size_wh: Tuple[int, int]) -> np.ndarray:
    """Distractor image (BGR uint8, size_wh) of one of DISTRACTOR_SUBTYPES."""
    return make_distractor_rgba(rng, subtype, size_wh)[0]


# ----------------------------------------------------------------------------
# A1.4 backgrounds
# ----------------------------------------------------------------------------
def hash_split(key: str, fracs: Sequence[float] = (0.70, 0.15, 0.15), seed: int = 42) -> str:
    """Stable split for a source identity (file path / id): independent of listing order."""
    hv = int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / float(16 ** 12)
    edges = np.cumsum(fracs)
    for name, e in zip(_SPLITS, edges):
        if hv < e:
            return name
    return _SPLITS[-1]


class BackgroundPool:
    """Background (desk) images of ONE split, from DTD and optional DocCornerDataset negatives.

    Files are split 70/15/15 by a hash of their path relative to `raw_root`, so a background
    file never appears in two splits. Falls back to procedural desks when no file is found.
    """

    SOURCES = ("dtd", "doccorner_neg")

    def __init__(self, raw_root, split: str, fracs: Sequence[float] = (0.70, 0.15, 0.15),
                 seed: int = 42, categories: Optional[Sequence[str]] = None,
                 procedural_prob: float = 0.0):
        """`categories`: DTD classes allowed as DESK backgrounds (None = all); textures for book
        covers / photos use every file of the split. `procedural_prob`: share of procedural desks."""
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}")
        self.raw_root = Path(raw_root)
        self.split = split
        files: List[Path] = []
        for src in self.SOURCES:
            d = self.raw_root / src
            if d.is_dir():
                files += [p for p in d.rglob("*") if p.suffix.lower() in _IMG_EXTS]
        rel = sorted(p.relative_to(self.raw_root).as_posix() for p in files)
        self.ids: List[str] = [r for r in rel if hash_split(r, fracs, seed) == split]
        allowed = set(categories) if categories is not None else None
        # DTD paths are dtd/images/<category>/<file>; other sources are always desk-like
        self.desk_ids: List[str] = [r for r in self.ids if allowed is None or not r.startswith("dtd/")
                                    or (len(r.split("/")) >= 4 and r.split("/")[2] in allowed)]
        self.procedural_prob = float(procedural_prob)
        if not self.ids:
            log.warning("no background images under %s for split %s: using procedural desks",
                        self.raw_root, split)

    def __len__(self) -> int:
        return len(self.ids)

    def _read(self, rng: np.random.Generator, ids: Optional[List[str]] = None) -> Optional[np.ndarray]:
        ids = self.ids if ids is None else ids
        for _ in range(5):  # skip unreadable files instead of crashing a long build
            rid = ids[int(rng.integers(0, len(ids)))]
            img = cv2.imread(str(self.raw_root / rid), cv2.IMREAD_COLOR)
            if img is not None and min(img.shape[:2]) >= 16:
                return img
            log.warning("unreadable background %s", rid)
        return None

    def sample(self, rng: np.random.Generator, canvas_wh: Tuple[int, int]) -> np.ndarray:
        """Random crop with the canvas aspect, random flip, resized to canvas_wh (BGR)."""
        w, h = int(canvas_wh[0]), int(canvas_wh[1])
        use_file = bool(self.desk_ids) and rng.random() >= self.procedural_prob
        img = self._read(rng, self.desk_ids) if use_file else None
        if img is None:
            return procedural_desk(rng, (w, h))
        ih, iw = img.shape[:2]
        # largest crop with the canvas aspect, scaled by U(0.7,1): little upsampling of small files
        s = rng.uniform(0.7, 1.0)
        cw = int(min(iw, ih * w / h) * s)
        ch = int(cw * h / w)
        x0 = int(rng.integers(0, iw - cw + 1))
        y0 = int(rng.integers(0, ih - ch + 1))
        crop = img[y0:y0 + ch, x0:x0 + cw]
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        if rng.random() < 0.5:
            crop = crop[::-1, :]
        return cv2.resize(np.ascontiguousarray(crop), (w, h), interpolation=cv2.INTER_LINEAR)

    def sample_texture(self, rng: np.random.Generator, size_wh: Tuple[int, int]) -> np.ndarray:
        """Texture patch for book covers / photo prints (same split, so no leakage)."""
        img = self._read(rng) if self.ids else None
        if img is None:
            return procedural_texture(rng, size_wh)
        return cv2.resize(img, (int(size_wh[0]), int(size_wh[1])), interpolation=cv2.INTER_AREA)
