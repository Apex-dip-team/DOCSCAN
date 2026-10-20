"""PLAN B6: the benchmark runner, on fixtures (fast, no datasets needed)."""
import json

import pytest
import docscan.eval.benchmark as bm
from docscan.config import load_config
from docscan.data.fixtures import make_fixtures


@pytest.fixture
def setup(tmp_path):
    root = make_fixtures(tmp_path / "fx", n=3)
    cfg = load_config(overrides={"paths.results_root": str(tmp_path / "results")})
    return root, cfg, tmp_path / "results"


def test_oracle_run_writes_metrics_and_report(setup):
    root, cfg, results = setup
    bm.run_benchmark(root, "r_oracle", cfg, oracle=True, limit=3, gallery=1, ocr=False)
    out = results / "r_oracle"
    assert (out / "metrics.json").exists() and (out / "report.md").exists()
    m = json.loads((out / "metrics.json").read_text())
    det = m["summary"]["detection"]["detection"]
    assert (det["tp"], det["fp"], det["fn"]) == (6, 0, 0)
    rc = m["summary"]["rectification"]
    assert rc["ssim_all"]["n"] == 6 and rc["ssim_all"]["median"] > 0.6
    assert rc["skew_gt_deg"]["median"] < 0.1
    assert len(list((out / "scenes").rglob("*.png"))) > 0                 # gallery scene has images
    assert len({p.parent.name for p in (out / "scenes").rglob("*.png")}) == 1   # ... only that one
    assert "ORACLE" in (out / "report.md").read_text()
    assert (out / "gallery.jpg").exists() and "gallery.jpg" in (out / "report.md").read_text()


def test_detect_only_run_writes_no_images(setup):
    root, cfg, results = setup
    run = bm.run_benchmark(root, "r_det", cfg, stages="detect", limit=2)
    out = results / "r_det"
    assert not list(out.rglob("*.png")) and not list(out.rglob("*.jpg"))
    assert run["summary"]["detection"]["n_scenes"] == 2
    assert "## 4." not in (out / "report.md").read_text()                # no rectification table


def test_a_crashing_scene_is_recorded_not_fatal(setup, monkeypatch):
    root, cfg, _ = setup
    real = bm.process_scene

    def flaky(path, *a, **k):
        if "fx_001" in str(path):
            raise RuntimeError("boom")
        return real(path, *a, **k)

    monkeypatch.setattr(bm, "process_scene", flaky)
    run = bm.run_benchmark(root, "r_fail", cfg, oracle=True, ocr=False)
    failed = run["summary"]["failed_scenes"]
    assert [f["scene_id"] for f in failed] == ["fx_001"] and "boom" in failed[0]["error"]
    det = run["summary"]["detection"]["detection"]
    assert det["fn"] == 2 and det["tp"] == 4                            # its 2 documents count as missed


def test_parse_overrides():
    assert bm.parse_overrides(["cascade.mode=heuristic_only", "overlap.enabled=true", "eval.iou_thresh=0.7"]) == \
        {"cascade.mode": "heuristic_only", "overlap.enabled": True, "eval.iou_thresh": 0.7}
    with pytest.raises(SystemExit):
        bm.parse_overrides(["nonsense"])


def _rec(tier, tp, fp, fn, rows, cer=None):
    docs = [{"cer": {"illum": c}} for c in (cer or [])]
    return {"tier": tier, "docs": docs,
            "eval": {"tp": tp, "fp": fp, "fn": fn,
                     "cand_rows": [{"label": y, "accepted": a, "decided_by": "ml"} for y, a in rows]}}


def test_bootstrap_intervals():
    recs = [_rec("T0", 3, 0, 1, [(1, True), (0, False), (-1, True)], [0.1, 0.3]),
            _rec("T0", 2, 1, 0, [(1, True), (0, True)], [0.2]),
            _rec("T1", 1, 0, 2, [(1, False), (1, True)])]
    ci = bm.bootstrap(recs, seed=0)
    tp, fp, fn = 6, 1, 3                                       # point estimate on all scenes
    f1 = 2 * (tp / (tp + fp)) * (tp / (tp + fn)) / ((tp / (tp + fp)) + (tp / (tp + fn)))
    assert ci["detection_f1"][0] <= f1 <= ci["detection_f1"][1]
    assert set(ci["detection_f1_by_tier"]) == {"T0", "T1"}
    assert 0.1 <= ci["mean_cer"]["illum"][0] <= ci["mean_cer"]["illum"][1] <= 0.3
    same = bm.bootstrap([recs[0]] * 5, seed=0)                 # no variation -> zero-width interval
    assert same["detection_f1"][0] == pytest.approx(same["detection_f1"][1])


@pytest.mark.skipif(not bm.tesseract_available(), reason="Tesseract is not installed")
def test_ocr_by_stage_in_report(setup):
    root, cfg, results = setup
    run = bm.run_benchmark(root, "r_ocr", cfg, oracle=True, limit=1, gallery=0)
    stages = run["summary"]["ocr_cer"]
    assert {"bbox_crop", "rectified", "illum", "bin_otsu", "bin_tuned"} <= set(stages)
    assert all(v["n"] == 2 for v in stages.values())          # the fixture has 2 text documents
    assert "## 6. OCR character error rate" in (results / "r_ocr" / "report.md").read_text()


def test_compare_runs_with_paired_difference(setup):
    root, cfg, results = setup
    bm.run_benchmark(root, "r_a", cfg, oracle=True, stages="detect")
    cfg_b = load_config(overrides={"paths.results_root": str(results), "cascade.mode": "heuristic_only"})
    bm.run_benchmark(root, "r_b", cfg_b, stages="detect", overrides=["cascade.mode=heuristic_only"])
    assert json.loads((results / "r_b" / "metrics.json").read_text())["config"]["cascade"]["mode"] == "heuristic_only"
    same = bm.paired_f1_diff(*(json.loads((results / r / "metrics.json").read_text()) for r in ("r_a", "r_a")))
    assert same["diff"] == 0.0 and same["ci95"] == [0.0, 0.0] and same["n_scenes"] == 3
    md = bm.compare_runs(["r_a", "r_b"], results)
    assert "| r_a |" in md and "| r_b |" in md and "cascade.mode=heuristic_only" in md
    assert md.count("\n| r_") == 2
