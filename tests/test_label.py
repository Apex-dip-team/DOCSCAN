"""The labelling app (docscan.label), through real HTTP requests on a tiny photo folder."""
import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest
from docscan.data.annotations import list_annotations, load_annotation
from docscan.label import import_photos, make_server


@pytest.fixture()
def app(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "desk one.jpg"), np.full((300, 400, 3), 90, np.uint8))
    cv2.imwrite(str(photos / "big.png"), np.full((3000, 1000, 3), 90, np.uint8))      # above MAX_SIDE
    (photos / "notes.txt").write_text("not a photo")
    out = tmp_path / "split"
    assert sorted(import_photos(photos, out)) == ["big", "desk_one"]
    assert import_photos(photos, out) == []                                           # re-run: nothing new
    assert max(cv2.imread(str(out / "scenes" / "big.jpg")).shape[:2]) == 2000
    srv = make_server("127.0.0.1", 0, out)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", out
    srv.shutdown()
    srv.server_close()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_photos_and_images_are_served(app):
    url, _ = app
    assert b"docscan labels" in _get(url + "/")
    photos = json.loads(_get(url + "/api/photos"))["photos"]
    assert [p["id"] for p in photos] == ["big", "desk_one"] and not any(p["done"] for p in photos)
    assert _get(url + "/img/desk_one")[:2] == b"\xff\xd8" and _get(url + "/thumb/desk_one")[:2] == b"\xff\xd8"


def test_save_reload_and_benchmark_format(app):
    url, out = app
    ccw = [[50, 40], [60, 250], [330, 240], [320, 50]]          # clicked counter-clockwise on screen
    code, r = _post(url + "/labels/desk_one", {"pages": [{"corners": ccw, "subtype": "receipt", "visibility": "most"}]})
    assert code == 200 and r["saved"] == {"tier": "T0", "n_pages": 1}
    back = json.loads(_get(url + "/labels/desk_one"))["labels"]["pages"][0]
    assert back["corners"][0] == [50, 40] and back["corners"][1] == [320, 50]   # first corner kept, now clockwise
    assert back["subtype"] == "receipt" and back["visibility"] == "most"
    (ann,) = [load_annotation(p) for p in list_annotations(out)]   # what the benchmark reads
    assert ann.objects[0].visible_fraction == 0.75 and (ann.width, ann.height) == (400, 300)
    code, r = _post(url + "/labels/big", {"pages": [], "empty": True})       # a photo without documents
    assert code == 200 and load_annotation(out / "annotations" / "big.json").objects == []
    code, _ = _post(url + "/labels/big", {"pages": []})                       # clearing removes the label
    assert code == 200 and not (out / "annotations" / "big.json").exists()


@pytest.mark.parametrize("sid, page, msg", [
    ("desk_one", {"corners": [[0, 0], [10, 0], [10, 10]]}, "exactly 4 corners"),
    ("desk_one", {"corners": [[0, 0], [100, 100], [100, 0], [0, 100]]}, "four-sided"),     # crossing
    ("desk_one", {"corners": [[-500, 0], [100, 0], [100, 100], [0, 100]]}, "far outside"),
    ("desk_one", {"corners": [[0, 0], [100, 0], [100, 100], [0, 100]], "subtype": "magic"}, "unknown kind"),
    ("nope", {"corners": [[0, 0], [100, 0], [100, 100], [0, 100]]}, "unknown photo"),
])
def test_bad_labels_are_refused_with_a_reason(app, sid, page, msg):
    url, out = app
    code, r = _post(f"{url}/labels/{sid}", {"pages": [page]})
    assert code == 400 and not r["ok"] and msg in r["error"]
    assert list_annotations(out) == []
