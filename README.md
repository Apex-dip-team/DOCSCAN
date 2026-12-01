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
# the web app: one or many photos (or the webcam) -> every page found, flattened and cleaned.
# Before/after slider, all binarization methods side by side, live sliders for their settings,
# drag the outlines to fix them, photo-quality tips, copy the text, one (searchable) PDF of all pages,
# and "Under the hood": the edge maps, the neural map, every candidate and why it was kept or rejected.
python -m docscan.demo
python -m docscan.demo --samples data/real/wikimedia24/scenes   # adds a row of one-click example photos
python -m docscan.demo --host 0.0.0.0   # also open it on a phone on the same Wi-Fi (prints the address)

# scan your own photo (or a whole folder of them)
python -m docscan.cli run --input my_photo.jpg --out results/mine

# make synthetic training scenes, then train the document / not-a-document classifier
python -m docscan.data.synth --split train --out data/synth/train
python -m docscan.data.synth --split val --out data/synth/val
python -m docscan.detect.train_cascade --train data/synth/train --val data/synth/val

# learned document map (models/docseg.pt; candidates.py uses it as an extra edge / region map)
python -m docscan.detect.train_docseg --train data/synth/train --val data/synth/val --epochs 18 --threads 16
# hard cases (handwriting, business cards, paper stacks, screens, plastic, light desks): an EXTRA split
python -m docscan.data.synth --split train --profile hard --out data/synth/train_hard --workers 4
python -m docscan.data.synth --split val --profile hard --out data/synth/val_hard --workers 4
# fine-tune the map on both, then retrain the classifier and the DL head on both (repeat --train)
python -m docscan.detect.train_docseg --train data/synth/train --train data/synth/train_hard --init models/docseg.pt --epochs 8 --lr 1e-3
python -m docscan.detect.train_cascade --train data/synth/train --train data/synth/train_hard --val data/synth/val --workers 7
python -m docscan.detect.train_cascade --dl-head --train data/synth/train --train data/synth/train_hard --val data/synth/val --workers 7
# pages cut by the photo edge: an evaluation split cropped from val
python -m docscan.data.crop_split --src data/synth/val --out data/synth/val_clip

# DocCornerDataset (real photos, one labelled document each; needs pyarrow): download + shrink (~11 GB fetched,
# resumable), then export as split folders. MIDV frames are ALWAYS left out (their card type / clip is unknown,
# so they could be our MIDV test photos). DocCorner's val/test repeat many TRAIN photos: export them with
# --dedupe-against train, or they are not held out once DocCorner train is used.
python -m docscan.data.doccorner --out data/raw/doccorner
python -m docscan.data.doccorner --splits train --export data/real/doccorner_train      # extra --train split
python -m docscan.data.doccorner --splits test --export data/real/doccorner_test_clean --dedupe-against train
python -m docscan.data.doccorner --splits val --export data/real/doccorner_val_clean --dedupe-against train

# MIDV-500 (real ID documents): download, then export real test photos
python -m docscan.data.midv --download data/raw/midv500
python -m docscan.data.midv --export-real --out data/midv_real/test
python -m docscan.data.midv --export-real --split val --out data/midv_real/val      # real dev set
# real training photos of the train card types (table / keyboard / hand only: the clutter and
# partial clips share the desk of the test photos), one more --train split
python -m docscan.data.midv --export-real --split train --out data/midv_real/train
```

Datasets go in `data/raw/` (`midv500/`, `dtd/`). Without them the generator still works, using
made-up desk textures and no ID cards. Nothing under `data/` or `results/` is committed.
The classifier in `models/` was trained with both datasets; one trained without MIDV-500 has never
seen an ID card and rejects most of them, so retrain only with `data/raw/midv500` in place.
(The `hard` profile drops ID cards when MIDV-500 is missing; the original split still holds them.)

`models/` holds the stage-2 classifier (`cascade_ml.joblib`, gradient boosting on 36 features), the
DL head (`cascade_dl_head.joblib`), the learned document map (`docseg.pt`, ~6 MB) and the classical
partner of the `cascade.combine` experiment (off). Parallel workers run OpenCV with 2 threads, not 1:
OpenCV 4.14's single-threaded `Canny` corrupts the heap on some image sizes.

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
