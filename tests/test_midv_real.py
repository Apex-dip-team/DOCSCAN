"""Member A: A1.7 real-photo split (export_midv_real) on a tiny fake MIDV layout."""
import json
from pathlib import Path

import cv2
import numpy as np
from docscan.data.annotations import list_annotations, load_annotation
from docscan.data.midv import MIDV500_DOC_IDS, MidvDoc, export_midv_real, split_midv
from docscan.io_utils import read_json


def _split_ids():
    docs = [MidvDoc(doc_id=i, country="x", doc_type="x", root=Path(i)) for i in MIDV500_DOC_IDS]
    return {s: [d.doc_id for d in v] for s, v in split_midv(docs).items()}


def _fake_doc(root: Path, doc_id: str, n_frames: int = 4, bad_frame: int = -1, clips=("CA",)):
    d = root / doc_id
    for clip in clips:
        (d / "images" / clip).mkdir(parents=True)
        (d / "ground_truth" / clip).mkdir(parents=True)
        for k in range(n_frames):
            frame = np.full((700, 400, 3), 60, np.uint8)
            q = np.array([[50, 100], [350, 120], [340, 300], [40, 280]], np.float32)
            if k == 1:
                q[:, 0] -= 80  # partly outside the frame
            cv2.fillConvexPoly(frame, np.round(q).astype(np.int32), (220, 220, 220))
            stem = f"{clip}{doc_id[:2]}_{k + 1:02d}"
            cv2.imwrite(str(d / "images" / clip / f"{stem}.tif"), frame)
            gt = "{not json" if k == bad_frame else json.dumps({"quad": q.tolist()})
            (d / "ground_truth" / clip / f"{stem}.json").write_text(gt)
    cv2.imwrite(str(d / "images" / f"{doc_id}.tif"), np.full((320, 500, 3), 200, np.uint8))  # template


def test_export_only_test_types_and_valid_layout(tmp_path):
    ids = _split_ids()
    raw = tmp_path / "midv500"
    test_id, train_id = ids["test"][0], ids["train"][0]
    _fake_doc(raw, test_id, bad_frame=2)
    _fake_doc(raw, train_id)
    out = export_midv_real(raw, tmp_path / "real", every_nth=1)
    paths = list_annotations(out)
    assert len(paths) == 3                                   # 4 frames, 1 malformed GT skipped
    assert all(p.stem.startswith(test_id) for p in paths)    # no train-split type leaks in
    man = read_json(out / "manifest.json")
    assert man["n_scenes"] == 3 and man["skipped_frames"] == 1 and man["midv_doc_ids"] == [test_id]
    vis = []
    for p in paths:
        ann = load_annotation(p)
        (o,) = ann.objects
        assert o.kind == "document" and o.subtype == "id" and ann.tier == "T0"
        assert Path(ann.image_path).exists() and Path(o.template_path).exists()
        assert (ann.width, ann.height) == (400, 700)
        vis.append(o.visible_fraction)
    assert min(vis) < 0.9 and max(vis) > 0.99                # the shifted card is partly out of view
    # resumable: a second run rewrites nothing
    before = {p: p.stat().st_mtime_ns for p in paths}
    export_midv_real(raw, out, every_nth=1)
    assert {p: p.stat().st_mtime_ns for p in paths} == before


def test_export_val_types_for_a_dev_set(tmp_path):
    import pytest
    ids = _split_ids()
    raw = tmp_path / "midv500"
    val_id, test_id = ids["val"][0], ids["test"][0]
    _fake_doc(raw, val_id)
    _fake_doc(raw, test_id)
    out = export_midv_real(raw, tmp_path / "dev", every_nth=1, split="val")
    paths = list_annotations(out)
    assert paths and all(p.stem.startswith(val_id) for p in paths)   # never a test type
    assert read_json(out / "manifest.json")["split"] == "val"
    with pytest.raises(ValueError):
        export_midv_real(raw, tmp_path / "x", split="bogus")


def test_export_train_types_without_clutter_clips(tmp_path):
    """Training photos: train-split types only, and never the clutter clips (the desk of the
    real val/test photos)."""
    import pytest
    ids = _split_ids()
    raw = tmp_path / "midv500"
    train_id, val_id, test_id = ids["train"][0], ids["val"][0], ids["test"][0]
    _fake_doc(raw, train_id, clips=("TS", "CA"))
    _fake_doc(raw, val_id, clips=("TS",))
    _fake_doc(raw, test_id, clips=("TS",))
    out = export_midv_real(raw, tmp_path / "train", every_nth=1, split="train")
    paths = list_annotations(out)
    assert len(paths) == 4                                            # 4 TS frames of the train type
    assert all(p.stem.startswith(f"{train_id}_TS") for p in paths)    # no CA frame, no val/test type
    man = read_json(out / "manifest.json")
    assert man["split"] == "train" and man["midv_doc_ids"] == [train_id]
    assert "CA" not in man["clips"] and "CS" not in man["clips"]
    for desk_clip in ("CS", "PA"):                                    # clutter and partial: the test desk
        with pytest.raises(ValueError, match="clutter"):
            export_midv_real(raw, tmp_path / "y", split="train", clips=("TS", desk_clip))
    assert not (tmp_path / "y").exists()                              # refused before writing anything
