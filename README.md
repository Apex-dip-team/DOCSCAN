# docscan

Give it one photo of a messy desk and it finds every document in it, straightens each one,
fixes the lighting and turns it into a clean black-and-white scan. Our DIP course project.

## Setup

Use **Python 3.11** (we both do, so results match).

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

OCR also needs the Tesseract program: `sudo apt install tesseract-ocr` (Ubuntu),
`brew install tesseract` (macOS), or the UB-Mannheim installer on Windows.

Check that it works:

```bash
pytest -q
python -m docscan.data.fixtures --out data/fixtures --n 3
python -m docscan.cli run --input data/fixtures/scenes --out results/demo
```

## Using it

```bash
# scan your own photo (or a whole folder of them)
python -m docscan.cli run --input my_photo.jpg --out results/mine

# make synthetic training scenes, then train the document / not-a-document classifier
python -m docscan.data.synth --split train --out data/synth/train
python -m docscan.data.synth --split val --out data/synth/val
python -m docscan.detect.train_cascade --train data/synth/train --val data/synth/val

# MIDV-500 (real ID documents): download, then export real test photos
python -m docscan.data.midv --download data/raw/midv500
python -m docscan.data.midv --export-real --out data/midv_real/test
```

Datasets go in `data/raw/` (`midv500/`, `dtd/`). Without them the generator still works, using
made-up desk textures and no ID cards. Nothing under `data/` or `results/` is committed.

## What's where

| Folder | What it does |
|---|---|
| `src/docscan/detect/` | finds candidate rectangles and decides which ones are real documents |
| `src/docscan/enhance/` | straightens, fixes lighting, binarizes each document |
| `src/docscan/overlap/` | untangles documents that overlap |
| `src/docscan/eval/` | all the metrics and the benchmark |
| `src/docscan/data/` | dataset loaders and the synthetic scene generator |
| `configs/default.yaml` | every tunable number lives here |
| `models/` | the trained classifier |

## Gotchas

- Run things as `python -m docscan.<something>` from the repo root. Running a file from inside
  `src/docscan/` breaks Python, because our `types.py` hides Python's own `types` module.
  In PyCharm, pick "Module name" instead of "Script path" in the run configuration.
- Paths in the config are relative to the repo root, so use `docscan.config.resolve_path()` to open them.
- Run `pytest -q` before you push.
