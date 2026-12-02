# DocScan

Give it one photo of a messy desk and it finds every document in it, straightens each one,
fixes the lighting and turns it into a clean black-and-white scan.

DIP course project at IIIT Hyderabad by Kummathi Nikhith Reddy and Guntesh Singh.

## How it works

1. **Find candidates.** Five classical edge maps (auto-Canny, strong Canny, morphological gradient,
   text-free borders, HSV paper regions) plus Hough line pairs propose page outlines. A small
   MobileNetV3-small U-Net predicts page interiors and borders; its output is read as one region
   per page, and four straight sides are fitted to each.
2. **Reject look-alikes.** A three-stage cascade: simple rules, a gradient-boosting classifier on
   36 features, and a MobileNetV3 tie-breaker for the unsure cases only.
3. **Straighten and clean.** A homography flattens each page, background division
   (`J = 255 * I / B`) removes shading, ink profiles (plus Tesseract OSD) turn it upright, and a
   Sauvola binarizer sized to the text height (Wolf-Jolion on faint pages) makes it black and white.

Everything runs on a laptop CPU in about a second per photo.

## Results

Detection at IoU >= 0.5 (full numbers and ablations are in the report):

| Set | Precision | Recall | F1 [95% CI] |
|---|---|---|---|
| Synthetic validation (150 scenes) | 0.961 | 0.959 | 0.960 [0.943, 0.975] |
| Synthetic hard (150 scenes) | 0.965 | 0.930 | 0.947 [0.927, 0.966] |
| DocCorner test (3,640 real photos) | 0.790 | 0.819 | 0.804 [0.791, 0.818] |
| Wikimedia24 (24 real photos) | 0.850 | 0.850 | 0.850 [0.686, 0.976] |

On Wikimedia24 it finds 17 of the 20 required documents. Our binarizer scores 83.2 / 83.0 / 80.2
DIBCO F-measure on clean / unevenly lit / faded pages.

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

### Web app

```bash
python -m docscan.demo
python -m docscan.demo --samples data/real/wikimedia24/scenes   # adds a row of one-click example photos
python -m docscan.demo --host 0.0.0.0                           # open it on a phone on the same Wi-Fi
```

One or many photos (or the webcam) in, every page found, flattened and cleaned out. It has a
before/after slider, all binarization methods side by side with live sliders for their settings,
draggable outlines, photo-quality tips, OCR text, one searchable PDF of all pages, and an
"Under the hood" view with the edge maps, the learned map, every candidate and why it was kept or
rejected.

### Command line

```bash
python -m docscan.cli run --input my_photo.jpg --out results/mine    # one photo or a whole folder
```

### Labelling real photos

```bash
python -m docscan.label --photos data/raw/real_photos --out data/real/test
```

## Training

```bash
# synthetic training scenes, then the document / not-a-document classifier
python -m docscan.data.synth --split train --out data/synth/train
python -m docscan.data.synth --split val --out data/synth/val
python -m docscan.detect.train_cascade --train data/synth/train --val data/synth/val

# learned document map (models/docseg.pt)
python -m docscan.detect.train_docseg --train data/synth/train --val data/synth/val --epochs 18 --threads 16

# hard cases (handwriting, business cards, paper stacks, screens, plastic, light desks): an extra split
python -m docscan.data.synth --split train --profile hard --out data/synth/train_hard --workers 4
python -m docscan.data.synth --split val --profile hard --out data/synth/val_hard --workers 4

# fine-tune the map on both, then retrain the classifier and the DL head on both (repeat --train)
python -m docscan.detect.train_docseg --train data/synth/train --train data/synth/train_hard --init models/docseg.pt --epochs 8 --lr 1e-3
python -m docscan.detect.train_cascade --train data/synth/train --train data/synth/train_hard --val data/synth/val --workers 7
python -m docscan.detect.train_cascade --dl-head --train data/synth/train --train data/synth/train_hard --val data/synth/val --workers 7

# pages cut by the photo edge: an evaluation split cropped from val
python -m docscan.data.crop_split --src data/synth/val --out data/synth/val_clip
```

### Real photos

```bash
# DocCornerDataset (needs pyarrow): download + shrink (~11 GB fetched, resumable), then export split folders.
# MIDV frames are always left out (their card type / clip is unknown, so they could be our MIDV test photos).
# DocCorner's val/test repeat many train photos: export them with --dedupe-against train.
python -m docscan.data.doccorner --out data/raw/doccorner
python -m docscan.data.doccorner --splits train --export data/real/doccorner_train
python -m docscan.data.doccorner --splits test --export data/real/doccorner_test_clean --dedupe-against train
python -m docscan.data.doccorner --splits val --export data/real/doccorner_val_clean --dedupe-against train

# MIDV-500: download (resumable), then export real photos
python -m docscan.data.midv --download data/raw/midv500
python -m docscan.data.midv --export-real --out data/midv_real/test
python -m docscan.data.midv --export-real --split val --out data/midv_real/val
# training photos of the train card types (table / keyboard / hand only: the clutter and
# partial clips share the desk of the test photos)
python -m docscan.data.midv --export-real --split train --out data/midv_real/train
```

## Evaluation

```bash
python -m docscan.eval.benchmark --split test --run-id r1                  # synthetic test split
python -m docscan.eval.benchmark --split-root data/real/wikimedia24 --run-id wiki --no-ocr
python -m docscan.eval.benchmark --compare r_full r_heur --run-id abl1     # ablation table
python -m docscan.eval.dibco_experiment tune  --years 2009-2013            # binarization parameters
python -m docscan.eval.dibco_experiment table --years 2014-2019            # held-out comparison
```

## Datasets

None of the data is committed: everything goes under `data/` (raw downloads in `data/raw/`).

| Dataset | Used for | Source |
|---|---|---|
| MIDV-500 | ID-card templates for the synthetic scenes; real ID-card video frames for training and testing | [arXiv:1807.05786](https://arxiv.org/abs/1807.05786), files at `ftp://smartengines.com/midv-500/` |
| Describable Textures Dataset (DTD) | desk backgrounds and look-alike textures in the synthetic scenes | [robots.ox.ac.uk/~vgg/data/dtd](https://www.robots.ox.ac.uk/~vgg/data/dtd/) |
| DocCornerDataset | real phone photos with one labelled document each (training and testing, leakage-audited) | [huggingface.co/datasets/mapo80/DocCornerDataset](https://huggingface.co/datasets/mapo80/DocCornerDataset) |
| DIBCO 2009–2019 | binarization tuning (2009–2013) and held-out testing (2014–2019) | contest pages, e.g. [DIBCO 2019](https://vc.ee.duth.gr/dibco2019/) and [H-DIBCO 2018](https://vc.ee.duth.gr/h-dibco2018/benchmark/); each year's page links its images and ground truth |
| Wikimedia24 | final real-photo test set, labelled by us | 24 openly licensed photos from [Wikimedia Commons](https://commons.wikimedia.org/), listed below |
| ImageNet (pretrained weights only) | MobileNetV3-small backbone of the learned map and the tie-breaker | via [torchvision](https://pytorch.org/vision/stable/models.html) |

Without MIDV-500 and DTD the generator still works, using made-up desk textures and no ID cards.
The shipped classifier was trained with both; one trained without MIDV-500 has never seen an ID card
and rejects most of them, so retrain only with `data/raw/midv500` in place. (The `hard` profile drops
ID cards when MIDV-500 is missing.)

<details>
<summary>Wikimedia24 photo credits</summary>

| Photo | Licence | Source |
|---|---|---|
| r01 Grocery Store Receipt in Vienna | Public domain | [link](https://commons.wikimedia.org/wiki/File:Grocery_Store_Receipt_in_Vienna.jpg) |
| r02 Receipt from BCA payment terminal in South Tangerang, Indonesia (2025-08-28) | CC BY 4.0 | [link](https://commons.wikimedia.org/wiki/File:Receipt_from_BCA_payment_terminal_in_South_Tangerang,_Indonesia_(2025-08-28).jpg) |
| r03 Receipt from Lawson in South Tangerang, Indonesia with QRIS CPM (2025-09-02) | CC BY 4.0 | [link](https://commons.wikimedia.org/wiki/File:Receipt_from_Lawson_in_South_Tangerang,_Indonesia_with_QRIS_CPM_(2025-09-02).jpg) |
| r04 Receipt from Sir Alec Rose, Fruiterer | CC BY 2.0 | [link](https://commons.wikimedia.org/wiki/File:Receipt_from_Sir_Alec_Rose,_Fruiterer_-_53632044650.jpg) |
| r05 TW Costco Photo receipt 20130612 | CC BY-SA 3.0 | [link](https://commons.wikimedia.org/wiki/File:TW_Costco_Photo_receipt_20130612.jpg) |
| r06 Tesco receipt, Easby Wood | CC BY-SA 2.0 | [link](https://commons.wikimedia.org/wiki/File:Tesco_receipt,Easby_Wood_-_geograph.org.uk_-_176290.jpg) |
| r07 An old receipt | CC BY-SA 2.0 | [link](https://commons.wikimedia.org/wiki/File:An_old_receipt_-_geograph.org.uk_-_1650024.jpg) |
| r08 Letter on the Table | CC BY-SA 2.0 | [link](https://commons.wikimedia.org/wiki/File:Letter_on_the_Table_-_geograph.org.uk_-_5321102.jpg) |
| r09 Japanese passport on a table | CC BY 2.0 | [link](https://commons.wikimedia.org/wiki/File:Japanese_passport_on_a_table.jpg) |
| r10 Passports on table | CC0 | [link](https://commons.wikimedia.org/wiki/File:Passports_on_table.jpg) |
| r11 Credit card sized objects | CC BY 2.5 | [link](https://commons.wikimedia.org/wiki/File:Credit_card_sized_objects.jpg) |
| r12 Fantasy Star TV Game business cards on the table 20180519 | CC BY-SA 4.0 | [link](https://commons.wikimedia.org/wiki/File:Fantasy_Star_TV_Game_business_cards_on_the_table_20180519.jpg) |
| r13 PSTW Jimmy Wang's business cards on the table 20230708 | CC BY-SA 4.0 | [link](https://commons.wikimedia.org/wiki/File:PSTW_Jimmy_Wang%27s_business_cards_on_the_table_20230708.jpg) |
| r14 Desk with notebook pens and glasses | CC BY 2.0 | [link](https://commons.wikimedia.org/wiki/File:Desk_with_notebook_pens_and_glasses.jpg) |
| r15 White work table with notes, smartphone and laptop (Unsplash) | CC0 | [link](https://commons.wikimedia.org/wiki/File:White_work_table_with_notes,_smartphone_and_laptop_(Unsplash).jpg) |
| r16 Cluttered office desk with a laptop, notebooks, papers and a microwave | Public domain | [link](https://commons.wikimedia.org/wiki/File:EFTA00002464_-_Cluttered_office_desk_with_a_laptop_notebooks_papers_and_a_microwave_on_top_of_a_small_refrigerator.jpg) |
| r17 Train ticket from Brighton to Portsmouth & S or Harbour | CC0 | [link](https://commons.wikimedia.org/wiki/File:Train_ticket_-_from_Brighton_to_Portsmouth_%26_S_or_Harbour.jpg) |
| r18 011 Shinkansen train ticket from Kyoto to Tokyo | CC BY 3.0 | [link](https://commons.wikimedia.org/wiki/File:011_Shinkansen_train_ticket_from_Kyoto_to_Tokyo.jpg) |
| r19 Paper train tickets for a 3rd class local train near Galle | CC BY-SA 4.0 | [link](https://commons.wikimedia.org/wiki/File:Paper_train_tickets_for_a_3rd_class_local_train_near_Galle.jpg) |
| r20 Ryhope East to Seaham Colliery train ticket | CC BY-SA 4.0 | [link](https://commons.wikimedia.org/wiki/File:Ryhope_East_to_Seaham_Colliery_train_ticket,.jpg) |
| r21 Nominet 2021 EGM members list on paper (575 pages) | CC BY 4.0 | [link](https://commons.wikimedia.org/wiki/File:Nominet-2021-egm-members-list-on-paper-575-pages.jpg) |
| r22 Legal papers on Robert Hall Tinker's desk | CC BY-SA 4.0 | [link](https://commons.wikimedia.org/wiki/File:Legal_papers_on_Robert_Hall_Tinker%27s_desk.png) |
| r23 Desktop workspace in transition 2008 | CC BY 2.0 | [link](https://commons.wikimedia.org/wiki/File:Desktop_workspace_in_transition_2008.jpg) |
| r24 SAKURAKO - ID card | CC BY 2.0 | [link](https://commons.wikimedia.org/wiki/File:SAKURAKO_-_ID_card._(6263675416).jpg) |

</details>

## Models

`models/` holds the stage-2 classifier (`cascade_ml.joblib`, gradient boosting on 36 features), the
DL head (`cascade_dl_head.joblib`), the learned document map (`docseg.pt`, about 6 MB), the
fit-quality regressor (`cascade_quality.joblib`, off by default) and the classical partner of the
`cascade.combine` experiment (off).

Parallel workers run OpenCV with 2 threads, not 1: OpenCV 4.14's single-threaded `Canny` corrupts
the heap on some image sizes.

## Repo structure

```
DOCSCAN/
├── configs/
│   └── default.yaml        every tunable number lives here
├── models/                 trained classifier, DL head and learned document map
├── report/                 the project report (LaTeX) and its figures
├── data/                   datasets and generated scenes (not committed)
├── results/                outputs of runs (not committed)
├── src/docscan/
│   ├── detect/             candidate outlines, the learned map, the rejection cascade
│   ├── overlap/            untangles documents that overlap
│   ├── enhance/            straightens, fixes lighting, binarizes each document
│   ├── eval/               metrics, the benchmark and the DIBCO experiments
│   ├── data/               dataset loaders and the synthetic scene generator
│   ├── pipeline.py         runs everything on one photo
│   ├── cli.py              the `docscan run` command
│   ├── demo.py             the web app (`python -m docscan.demo`)
│   ├── label.py            the labelling tool (`python -m docscan.label`)
│   └── types.py, geometry.py, config.py, ...   shared helpers
├── tests/                  pytest tests
├── requirements.txt
├── requirements-lock.txt   exact package versions we both use
└── pyproject.toml
```
