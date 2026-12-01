"""DocCornerDataset export (data/doccorner.py export_scenes) on a tiny fake converted dataset."""
import json

import cv2
import numpy as np
import pytest
from docscan.config import load_config
from docscan.data.annotations import list_annotations, load_annotation
from docscan.data.doccorner import doc_subtype, export_scenes, load_split
from docscan.detect.train_cascade import candidate_labels
from docscan.io_utils import read_json

NAN = np.full((4, 2), np.nan, np.float32)
PAGE = np.float32([[0.2, 0.2], [0.7, 0.25], [0.65, 0.8], [0.15, 0.75]])


def _photo(w=400, h=300, quad=None):
    img = np.full((h, w, 3), 70, np.uint8)
    if quad is not None:
        cv2.fillConvexPoly(img, np.round(quad * [w, h]).astype(np.int32), (230, 230, 230))
    return cv2.imencode(".jpg", img)[1].tobytes()


def _fake_converted(root):
    """Two part files, as convert_split writes them."""
    rows = [  # (source, corners)
        ("idcard_jj", PAGE), ("midv500", PAGE), ("midv2019", PAGE), ("negative_coco_train", NAN),
        ("receipt_detection", PAGE), ("book_book_reader", PAGE),
        ("doc_scanner", np.float32([[-0.3, 0.1], [0.5, 0.1], [0.5, 0.9], [-0.3, 0.9]])),   # partly outside
        ("seg_paper", np.float32([[0.5, 0.5], [0.501, 0.5], [0.501, 0.501], [0.5, 0.501]])),  # degenerate label
        ("business_cards_n3hbf", PAGE), ("negative_coco", NAN),
    ]
    parts = root / "train_parts"
    parts.mkdir(parents=True)
    for k, chunk in enumerate((rows[:5], rows[5:])):
        np.savez(parts / f"data-{k:05d}.npz",
                 jpg=np.array([_photo(quad=None if np.isnan(c).any() else c) for _, c in chunk], dtype=object),
                 corners=np.stack([c for _, c in chunk]), source=np.array([s for s, _ in chunk]))
    return root, rows


def test_export_layout_exclusions_and_labels(tmp_path):
    root, rows = _fake_converted(tmp_path / "dc")
    out = export_scenes(root, "train", tmp_path / "split")
    anns = {p.stem: load_annotation(p) for p in list_annotations(out)}
    by_src = {}
    for a in anns.values():
        assert a.tier == "T0" and len(a.objects) <= 1
        img = cv2.imread(a.image_path)
        assert img is not None and img.shape[:2] == (a.height, a.width)
        idx = a.seed
        by_src[rows[idx][0]] = a
    # MIDV always out, books out by default, the degenerate label dropped
    assert set(by_src) == {"idcard_jj", "negative_coco_train", "receipt_detection", "doc_scanner",
                           "business_cards_n3hbf", "negative_coco"}
    man = read_json(out / "manifest.json")
    assert man["dropped"] == {"excluded_source": 3, "bad_label": 1, "unreadable_image": 0, "near_duplicate": 0}
    assert (man["n_with_document"], man["n_negative"]) == (4, 2)
    # negatives: no object, so every candidate is a negative training example
    assert by_src["negative_coco"].objects == []
    cfg = load_config()
    sq = np.float32([[10, 10], [100, 10], [100, 90], [10, 90]])
    assert candidate_labels([sq], by_src["negative_coco"], cfg) == [0]
    # documents: pixel quads, subtype from the source, visible fraction from the photo frame
    o = by_src["idcard_jj"].objects[0]
    assert o.kind == "document" and o.subtype == "id" and o.template_path is None
    assert np.allclose(o.quad, PAGE * [400, 300], atol=1e-3) and o.visible_fraction == pytest.approx(1.0)
    assert candidate_labels([o.quad], by_src["idcard_jj"], cfg) == [1]
    assert by_src["receipt_detection"].objects[0].subtype == "receipt"
    assert by_src["business_cards_n3hbf"].objects[0].subtype == "card"
    vis = by_src["doc_scanner"].objects[0].visible_fraction
    assert 0.55 < vis < 0.70   # 0.5 of the 0.8-wide quad is inside: 0.625


def test_reshared_midv_sources_are_always_dropped(tmp_path):
    """id_detections / id_card_skew re-share MIDV clutter frames (the real test desk): never exported,
    not even with exclude_extra=()."""
    parts = tmp_path / "dc" / "train_parts"
    parts.mkdir(parents=True)
    src = ["id_detections", "id_card_skew", "idcard_jj"]
    np.savez(parts / "data-00000.npz", jpg=np.array([_photo(quad=PAGE) for _ in src], dtype=object),
             corners=np.stack([PAGE] * len(src)), source=np.array(src))
    out = export_scenes(tmp_path / "dc", "train", tmp_path / "split", exclude_extra=())
    kept = [load_annotation(p).objects[0].source.split("/")[1] for p in list_annotations(out)]
    assert kept == ["idcard_jj"]
    assert read_json(out / "manifest.json")["dropped"]["excluded_source"] == 2


def test_export_books_on_request_subset_and_resume(tmp_path):
    root, rows = _fake_converted(tmp_path / "dc")
    out = export_scenes(root, "train", tmp_path / "all", exclude_extra=())
    assert len(list_annotations(out)) == 7                         # + the book; MIDV still out
    assert not any(rows[load_annotation(p).seed][0].startswith("midv") for p in list_annotations(out))
    a = export_scenes(root, "train", tmp_path / "s1", n=3, seed=5)
    b = export_scenes(root, "train", tmp_path / "s2", n=3, seed=5)
    assert [p.name for p in list_annotations(a)] == [p.name for p in list_annotations(b)]
    assert len(list_annotations(a)) == 3
    before = {p: p.stat().st_mtime_ns for p in list_annotations(a)}
    export_scenes(root, "train", a, n=3, seed=5)                    # resumable: nothing rewritten
    assert {p: p.stat().st_mtime_ns for p in list_annotations(a)} == before
    assert json.loads((a / "manifest.json").read_text())["n_scenes"] == 3


@pytest.mark.parametrize("src, sub", [
    ("id_detections", "id"), ("card_corner", "id"), ("ktp_sim_passport_segmentation", "id"),
    ("segment_passport_mefxx", "id"), ("business_cards_n3hbf", "card"), ("receipts_coolstuff", "receipt"),
    ("bill_segmentation_image_project", "receipt"), ("cs_invoice", "receipt"), ("doc_scanner", "note"),
    ("documents_segmentation", "note"), ("paper_unochapeco", "note"), ("smartdoc", "note"),
])
def test_doc_subtype(src, sub):
    assert doc_subtype(src) == sub


def test_load_split_reads_all_parts(tmp_path):
    root, rows = _fake_converted(tmp_path / "dc")
    jpg, corners, source = load_split(root, "train")
    assert len(jpg) == len(rows) and list(source) == [s for s, _ in rows] and corners.shape == (len(rows), 4, 2)


def test_dedupe_drops_test_photos_that_are_also_in_train(tmp_path):
    """DocCorner's test split repeats train photos (exact copies, also flipped / turned)."""
    root, rows = _fake_converted(tmp_path / "dc")
    jpg, corners, source = load_split(root, "train")
    turned = cv2.imencode(".jpg", np.rot90(cv2.imdecode(np.frombuffer(jpg[4], np.uint8), 1)))[1].tobytes()
    other = np.full((300, 400, 3), 70, np.uint8)
    cv2.circle(other, (120, 200), 60, (240, 240, 240), -1)                      # a different photo
    test = [(jpg[0], corners[0], "idcard_jj"), (turned, corners[4], "receipt_detection"),
            (cv2.imencode(".jpg", other)[1].tobytes(), PAGE, "doc_scanner")]
    (root / "test_parts").mkdir()
    np.savez(root / "test_parts" / "data-00000.npz", jpg=np.array([t[0] for t in test], dtype=object),
             corners=np.stack([t[1] for t in test]), source=np.array([t[2] for t in test]))
    out = export_scenes(root, "test", tmp_path / "test_split", dedupe_against="train")
    assert [load_annotation(p).seed for p in list_annotations(out)] == [2]   # only the new photo is left
    assert read_json(out / "manifest.json")["dropped"]["near_duplicate"] == 2
    with pytest.raises(ValueError):
        export_scenes(root, "train", tmp_path / "x", dedupe_against="train")
