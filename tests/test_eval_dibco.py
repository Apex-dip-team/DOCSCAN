"""DIBCO experiment harness (PLAN B3 / B6), on a tiny fake DIBCO so it runs in a second."""
import cv2
import numpy as np
import pytest
import docscan.eval.dibco_experiment as dx
from docscan.config import load_config
from docscan.data.dibco import list_dibco
from docscan.io_utils import write_image

CFG = load_config()


def _page(seed):
    rng = np.random.default_rng(seed)
    img = np.full((90, 120), 225, np.uint8)
    for y in range(20, 85, 22):
        cv2.putText(img, "abc de", (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 30, 2)
    gt = np.where(img < 128, 0, 255).astype(np.uint8)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8), gt


@pytest.fixture
def fake_dibco(tmp_path, monkeypatch):
    for year in (2011, 2012, 2016):
        for i in range(2):
            g, gt = _page(year * 10 + i)
            write_image(tmp_path / str(year) / f"{i}.png", g)
            write_image(tmp_path / str(year) / f"{i}_gt.png", gt)
    # small grids keep the test fast; the logic is the same
    monkeypatch.setattr(dx, "SAUVOLA_GRID", {"window": [15, 25], "k": [0.2, 0.4]})
    monkeypatch.setattr(dx, "NIBLACK_GRID", {"window": [15], "k": [0.2, 1.0]})
    monkeypatch.setattr(dx, "TUNED_GRID", {"windows": [[11, 21, 41]], "k": [0.2, 0.4], "min_local_std": [0],
                                           "min_component_px": [0, 6], "close_ksize": [0]})
    return tmp_path


def test_parse_years_and_grid():
    assert dx.parse_years("2009-2011,2016") == [2009, 2010, 2011, 2016]
    assert dx.grid({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


def test_tune_then_table(fake_dibco):
    tune_items = list_dibco(fake_dibco, [2011, 2012])
    res = dx.tune(tune_items, CFG, "bgsub", workers=1)
    assert res["years"] == [2011, 2012] and res["n_images"] == 4
    for m, spec in (("sauvola", dx.SAUVOLA_GRID), ("niblack", dx.NIBLACK_GRID), ("tuned", dx.TUNED_GRID)):
        assert res["best"][m]["params"] in dx.grid(spec)
        assert 0.5 < res["best"][m]["mean_fmeasure"] <= 1.0

    held = list_dibco(fake_dibco, [2016])
    rows = dx.table(held, CFG, res["best"], workers=1)
    # 2 images x 3 illums x 2 (clean/degraded) x (otsu + 3 methods x 2 param sets)
    # images x illum x condition (clean, degraded, faded) x (5 default methods + 4 tuned; otsu has no params)
    assert len(rows) == 2 * 3 * 3 * 9
    assert {r["year"] for r in rows} == {2016}                    # held-out years only
    summary = dx.summarize(rows)
    assert all(0 <= s["fmeasure"] <= 100 and s["n"] == 2 for s in summary.values())
    md = dx.to_markdown(summary, [2016], res)
    assert "| tuned | tuned |" in md and "held-out years 2016" in md


def test_degradation_is_identical_across_runs(fake_dibco):
    it = list_dibco(fake_dibco, [2016])[0]
    a, _ = dx.prepare(it, "none", CFG, degrade=True, seed=0)
    b, _ = dx.prepare(it, "none", CFG, degrade=True, seed=0)
    clean, _ = dx.prepare(it, "none", CFG, degrade=False, seed=0)
    assert np.array_equal(a, b) and not np.array_equal(a, clean)


def test_apply_params_does_not_touch_the_original():
    best = {"sauvola": {"params": {"window": 51, "k": 0.5}}}
    new = dx.apply_params(CFG, best)
    assert new.binarize.sauvola.window == 51 and CFG.binarize.sauvola.window != 51


def test_default_rows_use_literature_values_not_the_config(fake_dibco):
    cfg = load_config(overrides={"binarize.sauvola.window": 99, "binarize.sauvola.k": 0.9})
    items = list_dibco(fake_dibco, [2016])
    rows = dx.table(items, cfg, None, workers=1, methods=("sauvola",))
    ref = dx.table(items, load_config(), None, workers=1, methods=("sauvola",))
    assert [r["fmeasure"] for r in rows] == [r["fmeasure"] for r in ref]
