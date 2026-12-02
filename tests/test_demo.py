"""PLAN B7 (optional demo): the local web app, through real HTTP requests."""
import json
import threading
import urllib.error
import urllib.parse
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


@pytest.fixture(scope="module")
def sample_server(tmp_path_factory, fixture):
    folder = tmp_path_factory.mktemp("samples")
    (folder / "desk.jpg").write_bytes(fixture[0])
    (folder / "notes.txt").write_text("not a photo")
    srv = make_server("127.0.0.1", 0, samples=folder)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def test_samples_are_listed_and_only_listed_files_are_served(sample_server, fixture):
    with urllib.request.urlopen(sample_server + "/api/samples") as r:
        assert json.loads(r.read()) == {"samples": ["desk.jpg"]}
    with urllib.request.urlopen(sample_server + "/sample/desk.jpg") as r:
        assert r.read() == fixture[0]
    with urllib.request.urlopen(sample_server + "/sample-thumb/desk.jpg") as r:
        assert r.read()[:2] == b"\xff\xd8"
    for bad in ("/sample/notes.txt", "/sample/..%2Fdesk.jpg", "/sample/%2Fetc%2Fpasswd"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(sample_server + bad)
        assert e.value.code == 404


def test_no_sample_folder_means_no_samples(server):
    with urllib.request.urlopen(server + "/api/samples") as r:
        assert json.loads(r.read()) == {"samples": []}


def _post_ocr(url, data):
    req = urllib.request.Request(f"{url}/api/ocr", data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_ocr_reads_the_black_and_white_page(server, fixture):
    from docscan.eval.ocr_eval import tesseract_available
    if not tesseract_available():
        pytest.skip("Tesseract is not installed")
    data, ann = fixture
    code, out = _post(server, data)
    doc = out["docs"][0]
    import base64
    png = base64.b64decode(doc["images"][f"bin_{out['primary_method']}"].split(",", 1)[1])
    code, r = _post_ocr(server, png)
    assert code == 200 and r["ok"]
    # the fixture pages print words from a small vocabulary; the page must give back real ones of them
    truth = {w for o in ann.objects if o.kind == "document" for w in (o.text or "").split()}
    words = set(r["text"].split())
    assert truth and len(words & truth) >= 3, (r["text"], sorted(truth)[:20])


def test_ocr_refuses_a_non_image(server):
    code, r = _post_ocr(server, b"nope")
    assert code == 400 and not r["ok"] and "could not read" in r["error"]


def _post_to(url, path, data, query=""):
    req = urllib.request.Request(f"{url}{path}{query}", data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _png(data_url):
    import base64
    return base64.b64decode(data_url.split(",", 1)[1])


def test_scan_reports_hints_timings_and_slider_defaults(server, fixture):
    code, out = _post(server, fixture[0])
    assert code == 200
    assert {"detect", "rectify", "illum", "binarize"} <= set(out["timings"]) and all(v >= 0 for v in out["timings"].values())
    assert out["binarize_params"]["sauvola"] == {"window": 35, "k": 0.5}          # the configured values
    assert out["thresholds"]["reject_lo"] < out["thresholds"]["accept_hi"]
    q = out["docs"][0]["quality"]
    assert {"sharpness", "brightness", "glare", "ink", "size"} <= set(q)
    # the fixture is 800 x 600 with pages ~250 px: low resolution and small pages, but sharp and lit
    titles = [h["title"] for h in out["hints"]]
    assert "Low-resolution photo" in titles and any("is small in the photo" in t for t in titles)
    assert not any("blurry" in t or "dimly" in t for t in titles)


def test_quality_flags_a_blurred_page_but_not_the_sharp_one(fixture):
    import cv2
    from docscan.config import load_config
    from docscan.demo import scan_bytes
    cfg = load_config()
    img = cv2.imdecode(np.frombuffer(fixture[0], np.uint8), cv2.IMREAD_COLOR)
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)     # pages big enough to judge
    sharp = scan_bytes(cv2.imencode(".png", big)[1].tobytes(), cfg)
    # the fixture's letters are ~60 px tall at this size, so it takes a strong blur to hurt them
    # (sigma 6 px still reads fine and is, correctly, not flagged; measured 2026-12-01: 588/435 sharp,
    # 304/268 at sigma 6, 72/68 at sigma 10)
    blurred = scan_bytes(cv2.imencode(".png", cv2.GaussianBlur(big, (0, 0), 10))[1].tobytes(), cfg)
    assert sharp["docs"] and blurred["docs"]
    assert max(d["quality"]["sharpness"] for d in blurred["docs"]) < min(d["quality"]["sharpness"] for d in sharp["docs"])
    assert not any("blurry" in h["title"] for h in sharp["hints"])
    assert any("blurry" in h["title"] for h in blurred["hints"])


def test_explain_returns_every_edge_map_and_the_learned_map(server, fixture):
    code, out = _post_to(server, "/api/explain", fixture[0])
    assert code == 200 and out["ok"]
    assert [m["key"] for m in out["maps"]] == ["canny", "canny_strong", "gradient", "text_free", "paper"]
    assert all(m["image"].startswith("data:image/png;base64,") for m in out["maps"])
    assert out["size"] == [800, 600]
    assert out["learned"] is None or out["learned"]["image"].startswith("data:image/jpeg;base64,")


def test_live_binarize_changes_with_the_settings_and_refuses_bad_ones(server, fixture):
    import cv2
    code, out = _post(server, fixture[0])
    gray = _png(out["docs"][0]["images"]["gray"])
    ink = {}
    for k in (0.1, 0.9):
        code, r = _post_to(server, "/api/binarize", gray, "?" + urllib.parse.urlencode({"method": "sauvola", "params": json.dumps({"k": k})}))
        assert code == 200 and r["ok"]
        b = cv2.imdecode(np.frombuffer(_png(r["image"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert set(np.unique(b)) <= {0, 255} and b.shape == cv2.imdecode(np.frombuffer(gray, np.uint8), 0).shape
        ink[k] = r["ink"]
    assert ink[0.9] < ink[0.1]          # a stricter k keeps less ink
    # the default settings reproduce the pipeline's own page exactly
    code, r = _post_to(server, "/api/binarize", gray, "?method=sauvola&params=%7B%7D")
    assert _png(r["image"]) == _png(out["docs"][0]["images"]["bin_sauvola"]) or \
        np.array_equal(cv2.imdecode(np.frombuffer(_png(r["image"]), np.uint8), 0),
                       cv2.imdecode(np.frombuffer(_png(out["docs"][0]["images"]["bin_sauvola"]), np.uint8), 0))
    for q, msg in [({"method": "magic"}, "unknown method"),
                   ({"method": "sauvola", "params": json.dumps({"window": 99999})}, "between"),
                   ({"method": "sauvola", "params": json.dumps({"r": 3})}, "no setting")]:
        code, r = _post_to(server, "/api/binarize", gray, "?" + urllib.parse.urlencode(q))
        assert code == 400 and msg in r["error"]


def test_ocr_words_have_boxes_inside_the_page(server, fixture):
    from docscan.eval.ocr_eval import tesseract_available
    if not tesseract_available():
        pytest.skip("Tesseract is not installed")
    code, out = _post(server, fixture[0])
    page = _png(out["docs"][0]["images"][f"bin_{out['primary_method']}"])
    code, r = _post_to(server, "/api/ocr", page, "?words=1")
    assert code == 200 and r["words"]
    w, h = r["size"]
    assert all(0 <= b["x"] and 0 <= b["y"] and b["x"] + b["w"] <= w and b["y"] + b["h"] <= h and b["t"] for b in r["words"])
    assert {b["t"] for b in r["words"]} & set(r["text"].split())


def test_featured_sample_comes_bigger(sample_server):
    import cv2
    with urllib.request.urlopen(sample_server + "/sample-thumb/desk.jpg") as r:
        small = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)
    with urllib.request.urlopen(sample_server + "/sample-thumb/desk.jpg?big=1") as r:
        big = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)
    assert max(small.shape[:2]) == 480 and max(big.shape[:2]) == 800      # 800 x 600 photo: never upscaled
