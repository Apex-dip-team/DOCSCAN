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
    bm.run_benchmark(root, "r_oracle", cfg, oracle=True, limit=3, gallery=1)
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
    run = bm.run_benchmark(root, "r_fail", cfg, oracle=True)
    failed = run["summary"]["failed_scenes"]
    assert [f["scene_id"] for f in failed] == ["fx_001"] and "boom" in failed[0]["error"]
    det = run["summary"]["detection"]["detection"]
    assert det["fn"] == 2 and det["tp"] == 4                            # its 2 documents count as missed


def test_parse_overrides():
    assert bm.parse_overrides(["cascade.mode=heuristic_only", "overlap.enabled=true", "eval.iou_thresh=0.7"]) == \
        {"cascade.mode": "heuristic_only", "overlap.enabled": True, "eval.iou_thresh": 0.7}
    with pytest.raises(SystemExit):
        bm.parse_overrides(["nonsense"])
