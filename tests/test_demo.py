"""PLAN B7 (optional demo): the local web app, through real HTTP requests."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from docscan.data.annotations import load_annotation
from docscan.data.fixtures import make_fixtures
from docscan.demo import make_server
from docscan.geometry import match_quads


@pytest.fixture(scope="module")
def server():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    fx = make_fixtures(tmp_path_factory.mktemp("fx"), n=1)
    return (fx / "scenes" / "fx_000.jpg").read_bytes(), load_annotation(fx / "annotations" / "fx_000.json")


def _post(url, data, query=""):
    req = urllib.request.Request(f"{url}/api/scan{query}", data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_is_served(server):
    with urllib.request.urlopen(server + "/") as r:
        assert r.status == 200 and b"docscan demo" in r.read()


def test_auto_scan_returns_outlines_and_every_stage(server, fixture):
    data, ann = fixture
    code, out = _post(server, data)
    assert code == 200 and out["ok"] and out["mode"] == "auto"
    assert out["n_accepted"] == len(out["docs"]) >= 1
    assert out["preview"].startswith("data:image/jpeg;base64,")
    doc = out["docs"][0]
    assert set(doc["images"]) == {"rectified", "gray"} | {f"bin_{m}" for m in out["binarize_methods"]}
    # quads come back in the photo's own pixels, so the page can draw them on the preview
    # (rebuilt corners can land a little outside the frame: validate_detections allows < 10%)
    w, h = out["photo"]["w"], out["photo"]["h"]
    assert all(-0.1 * w <= x <= 1.1 * w and -0.1 * h <= y <= 1.1 * h
               for d in out["detections"] for x, y in d["quad"])
    # ... and they are the right pages: a scale or offset slip would still pass the bounds check
    docs = [o.quad for o in ann.objects if o.kind == "document"]
    found = [np.asarray(d["quad"], np.float32) for d in out["docs"]]
    assert len(found) == len(docs) and len(match_quads(found, docs, 0.8)) == len(docs)


def test_hand_marked_corners_run_the_back_half(server, fixture):
    data, ann = fixture
    doc = next(o for o in ann.objects if o.kind == "document")
    quad = np.asarray(doc.quad)[[2, 0, 3, 1]].tolist()            # any click order works
    code, out = _post(server, data, "?quads=" + urllib.request.quote(json.dumps([quad])))
    assert code == 200 and out["mode"] == "manual" and len(out["docs"]) == 1
    assert np.allclose(sorted(map(tuple, out["docs"][0]["quad"])), sorted(map(tuple, doc.quad)), atol=0.6)


@pytest.mark.parametrize("data, query, msg", [
    (b"not an image", "", "could not read"),
    (b"", "", "empty"),
    (None, "?quads=" + urllib.request.quote(json.dumps([[[0, 0], [10, 0], [10, 10]]])), "4 corners"),
    (None, "?quads=" + urllib.request.quote(json.dumps([[[0, 0], [9e9, 0], [10, 10], [0, 10]]])), "outside"),
    (None, "?quads=%5B%5D", "at least one"),
])
def test_bad_requests_get_a_readable_error(server, fixture, data, query, msg):
    code, out = _post(server, fixture[0] if data is None else data, query)
    assert code == 400 and not out["ok"] and msg in out["error"]
