"""The app's own photo sets (docscan.collect) and their routes in the web app, through real HTTP."""
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
import pytest

from docscan import collect
from docscan.data.annotations import list_annotations, load_annotation
from docscan.demo import make_server


def _jpg(w=640, h=480, val=120):
    img = np.full((h, w, 3), val, np.uint8)
    cv2.rectangle(img, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (235, 235, 235), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_sessions_stay_in_one_set_and_photos_are_stored_like_a_split(tmp_path):
    sid = collect.add_photo(tmp_path, "test", "Bedroom White Wall!", _jpg(3000, 2000), "IMG_1.jpg")
    assert sid == "bedroom-white-wall__001"
    assert collect.add_photo(tmp_path, "test", "bedroom white wall", _jpg()) == "bedroom-white-wall__002"
    img = cv2.imread(str(tmp_path / "handheld_test" / "scenes" / f"{sid}.jpg"))
    assert max(img.shape[:2]) == 2000                                   # stored at most 2000 px
    with pytest.raises(collect.CollectError, match="already has photos in the test set"):
        collect.add_photo(tmp_path, "train", "bedroom-white-wall", _jpg())
    with pytest.raises(collect.CollectError, match="session a name"):
        collect.add_photo(tmp_path, "train", "  !! ", _jpg())
    with pytest.raises(collect.CollectError, match="split must be"):
        collect.add_photo(tmp_path, "val", "x", _jpg())
    with pytest.raises(collect.CollectError, match="could not read"):
        collect.add_photo(tmp_path, "train", "kitchen", b"not an image")
    s = collect.summary(tmp_path)
    assert s["test"]["photos"] == 2 and s["test"]["labelled"] == 0 and s["train"]["photos"] == 0
    assert list(s["test"]["sessions"]) == ["bedroom-white-wall"]


def test_delete_removes_the_photo_and_its_labels(tmp_path):
    from docscan.label import save_labels
    sid = collect.add_photo(tmp_path, "train", "kitchen", _jpg())
    save_labels(tmp_path / "handheld_train", sid, [{"corners": [[160, 120], [480, 120], [480, 360], [160, 360]]}])
    assert collect.summary(tmp_path)["train"]["labelled"] == 1
    collect.delete_photo(tmp_path, "train", sid)
    assert collect.summary(tmp_path)["train"]["photos"] == 0
    assert list_annotations(tmp_path / "handheld_train") == []
    for bad in ("../../etc/passwd", "kitchen__999", ""):
        with pytest.raises(collect.CollectError):
            collect.delete_photo(tmp_path, "train", bad)


@pytest.fixture()
def app(tmp_path):
    srv = make_server("127.0.0.1", 0, data_root=tmp_path)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", tmp_path
    srv.shutdown()
    srv.server_close()


def _req(url, data=None, method="GET"):
    req = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_collect_and_label_through_the_app(app):
    url, root = app
    q = urllib.parse.urlencode({"split": "test", "session": "office door", "name": "a.jpg"})
    code, body = _req(f"{url}/api/data/add?{q}", _jpg(), "POST")
    out = json.loads(body)
    assert code == 200 and out["id"] == "office-door__001" and out["test"]["photos"] == 1
    code, body = _req(f"{url}/api/data/add?" + urllib.parse.urlencode({"split": "train", "session": "office door"}), _jpg(), "POST")
    assert code == 400 and "test set" in json.loads(body)["error"]
    # the labelling page and its API, mounted per split
    code, page = _req(f"{url}/label/test/")
    assert code == 200 and b"docscan labels" in page
    photos = json.loads(_req(f"{url}/label/test/api/photos")[1])["photos"]
    assert [p["id"] for p in photos] == ["office-door__001"] and not photos[0]["done"]
    assert _req(f"{url}/label/test/thumb/office-door__001")[1][:2] == b"\xff\xd8"
    corners = [[160, 120], [480, 120], [480, 360], [160, 360]]
    code, body = _req(f"{url}/label/test/labels/office-door__001", json.dumps({"pages": [{"corners": corners}]}).encode(), "POST")
    assert code == 200 and json.loads(body)["ok"]
    (ann,) = [load_annotation(p) for p in list_annotations(root / "handheld_test")]   # what training / benchmark read
    assert len(ann.objects) == 1 and ann.objects[0].kind == "document"
    s = json.loads(_req(f"{url}/api/data")[1])
    assert s["test"]["labelled"] == 1 and s["test"]["pages"] == 1
    assert _req(f"{url}/label/val/")[0] == 404                                         # only the two sets
    code, body = _req(f"{url}/api/data/delete?split=test&id=office-door__001", b"", "POST")
    assert code == 200 and json.loads(body)["test"]["photos"] == 0


def test_white_background_tip_only_when_nothing_was_found():
    from docscan.config import load_config
    from docscan.demo import scan_bytes
    cfg = load_config()
    white = np.full((600, 800, 3), 235, np.uint8)
    white += np.random.default_rng(0).integers(0, 6, white.shape, dtype=np.uint8)   # a bare white wall
    out = scan_bytes(cv2.imencode(".png", white)[1].tobytes(), cfg)
    assert not out["docs"] and any(h["title"] == "Page and background are both white" for h in out["hints"])
    dark = np.full((600, 800, 3), 60, np.uint8)
    dark += np.random.default_rng(1).integers(0, 30, dark.shape, dtype=np.uint8)
    out = scan_bytes(cv2.imencode(".png", dark)[1].tobytes(), cfg)
    assert not any(h["title"] == "Page and background are both white" for h in out["hints"])
