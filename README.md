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
`brew install tesseract` (macOS), or the UB-Mannheim installer on Windows. It needs the English
data (`tesseract --list-langs` must show `eng`).

The first scan downloads the ImageNet weights of a small network (MobileNetV3, about 10 MB, into
`data/cache/torch`) that breaks ties in the document classifier. Offline, it logs one warning and
the classifier decides alone; `cascade.dl.enabled: false` in the config turns it off.

Check that it works:

```bash
pytest -q
python -m docscan.data.fixtures --out data/fixtures --n 3
python -m docscan.cli run --input data/fixtures/scenes --out results/demo
```

## Using it

```bash
# try it in the browser: drop a photo, see each step, mark corners by hand if needed
python -m docscan.demo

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
The classifier in `models/` was trained with both datasets; one trained without MIDV-500 has never
seen an ID card and rejects most of them, so retrain only with `data/raw/midv500` in place.

## Repo structure

```
DIP_Proj/
├── configs/
│   └── default.yaml        every tunable number lives here
├── models/                 the trained document / not-a-document classifier
├── data/                   datasets and generated scenes (not committed)
├── results/                outputs of runs (not committed)
├── src/docscan/
│   ├── detect/             finds candidate rectangles, decides which are real documents
│   ├── overlap/            untangles documents that overlap
│   ├── enhance/            straightens, fixes lighting, binarizes each document
│   ├── eval/               metrics and the benchmark
│   ├── data/               dataset loaders and the synthetic scene generator
│   ├── pipeline.py         runs everything on one photo
│   ├── cli.py              the `docscan run` command
│   ├── demo.py             the browser demo (`python -m docscan.demo`)
│   └── types.py, geometry.py, config.py, ...   shared helpers
├── tests/                  pytest tests
├── requirements-lock.txt   exact package versions we both use
└── pyproject.toml
```
