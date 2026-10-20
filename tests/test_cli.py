"""PLAN B7: the `docscan run` command."""
import shutil

from docscan.cli import main
from docscan.data.fixtures import make_fixtures


def test_folder_run_survives_bad_files_and_keeps_subfolders(tmp_path, capsys):
    fx = make_fixtures(tmp_path / "fx", n=2)
    inp = tmp_path / "photos"
    (inp / "a").mkdir(parents=True)
    (inp / "b").mkdir()
    shutil.copy(fx / "scenes" / "fx_000.jpg", inp / "a" / "desk.jpg")
    shutil.copy(fx / "scenes" / "fx_001.jpg", inp / "b" / "desk.jpg")     # same name, other folder
    (inp / "broken.jpg").write_bytes(b"not an image")
    out = inp / "results"                                                  # output inside input
    code = main(["run", "--input", str(inp), "--out", str(out)])
    err = capsys.readouterr().err
    assert code == 1 and "broken.jpg: FAILED" in err and "1 of 3 image(s) failed" in err
    assert (out / "a" / "desk" / "detections.json").exists()
    assert (out / "b" / "desk" / "detections.json").exists()             # no overwrite
    # a second run must not pick up the first run's outputs as new inputs
    main(["run", "--input", str(inp), "--out", str(out)])
    assert "1 of 3 image(s) failed" in capsys.readouterr().err


def test_single_image_and_missing_input(tmp_path, capsys):
    fx = make_fixtures(tmp_path / "fx", n=1)
    assert main(["run", "--input", str(fx / "scenes" / "fx_000.jpg"), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "fx_000" / "result.json").exists()
    assert main(["run", "--input", str(tmp_path / "nope"), "--out", str(tmp_path / "o")]) == 2
