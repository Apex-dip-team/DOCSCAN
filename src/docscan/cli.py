"""
docscan.cli -- command line entry points. Owner: B.

    python -m docscan.cli run --input <image or folder> --out results/demo [--config path.yaml]

Each image gets its own output folder (subfolders of --input are kept, so two photos with the
same name don't overwrite each other). An image that can't be read or processed is reported
and skipped; the rest of the folder still runs.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import load_config
from .pipeline import process_scene

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(inp: Path, out: Path):
    """Images under `inp` (or `inp` itself), skipping anything inside the output folder."""
    if not inp.is_dir():
        return [inp]
    out = out.resolve()
    return sorted(f for f in inp.rglob("*") if f.suffix.lower() in IMG_EXT and f.is_file()
                  and out not in f.resolve().parents)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="docscan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process one image or a folder of images")
    r.add_argument("--input", required=True)
    r.add_argument("--out", default="results/demo")
    r.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    inp, out = Path(args.input), Path(args.out)
    if not inp.exists():
        print(f"no such file or folder: {inp}", file=sys.stderr)
        return 2
    files = find_images(inp, out)
    if not files:
        print(f"no images ({', '.join(sorted(IMG_EXT))}) under {inp}", file=sys.stderr)
        return 2
    failed = 0
    for f in files:
        dest = out / f.parent.relative_to(inp) if inp.is_dir() else out
        try:
            res = process_scene(f, cfg, dest)
        except Exception as e:  # one bad photo must not stop the batch
            failed += 1
            print(f"{f}: FAILED ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        print(f"{res.scene_id}: {res.n_accepted} document(s) found among {res.n_candidates} candidates, "
              f"{res.timings_s['total']:.2f}s -> {res.out_dir}")
    if failed:
        print(f"{failed} of {len(files)} image(s) failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
