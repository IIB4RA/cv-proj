# ReefVision: Coral Reef Health Segmentation

Computer Vision 1905322, The University of Jordan, First Semester 2026–2027
**CV Team ReefVision:** Albara Ismail (0231580), Suhaib Al Halahla (0236401), Leen Abdel Rahman (0233010), Mera Musallam (0235733)

ReefVision takes a single underwater reef image, segments it into four coral health categories (Healthy, Bleached, Dead, Algae-covered) plus Non-coral, and reports the percentage of the image covered by each category.

This README describes the repository as submitted for **Stage 3: prepared data and working baseline**.

---

## 1. Stage 3 results (validation, 170 images)

All numbers come from the files in `outputs/` and can be reproduced with the commands in Section 5.

| Method | mIoU₅ | Healthy | Bleached | Dead | Algae | Non-coral | Healthy coverage error | Time / image (laptop CPU) |
|---|---|---|---|---|---|---|---|---|
| Random Forest (Baseline A) | 0.183 | 0.219 | 0.065 | 0.110 | 0.002 | 0.521 | 9.9 pp | 0.51 s |
| K-Means + morphology (Baseline B) | 0.221 | 0.244 | 0.138 | 0.059 | 0.000 | 0.663 | 18.5 pp | 0.12 s |
| Random Forest + prior correction (α = 0.5) | **0.230** | 0.263 | 0.146 | 0.000 | 0.001 | 0.741 | 12.8 pp | 0.57 s |

- **mIoU₅** is the mean intersection over union over the five categories; unlabeled pixels are ignored.
- A trivial predictor that labels every pixel Non-coral scores 0.155.
- Times are end to end (read + preprocessing + method), averaged over 20 validation images on a laptop CPU (Intel Core, 16 threads).
- **The test split has not been used.** It is reserved for the final evaluation in Stage 5.

---

## 2. Repository structure

```
cv-proj/
├── data/
│   ├── manifest.csv                    every frame: id, image/mask path, split, source group, excluded flag
│   ├── class_mapping.json              95 CoralscapesV2 labels -> 5 health categories
│   ├── exclusions.csv                  excluded frames and the reason
│   ├── category_pixel_statistics.csv   pixel counts per category and split
│   └── processed/                      images and masks (NOT in Git; created by prepare_data.py)
├── scripts/
│   └── prepare_data.py                 downloads CoralscapesV2 and exports images/masks as PNG
├── src/
│   ├── manifest.py                     load_manifest(), label mapping (categories 0-4, 255 = unlabeled)
│   ├── preprocess.py                   shared loading and preprocessing, load_sample()
│   ├── random_forest.py                Baseline A: per-pixel Random Forest
│   ├── evaluation.py                   shared metrics: confusion matrix, IoU, Dice, mIoU5
│   ├── coverage.py                     coverage per category, coverage error, comparison figures
│   └── slic_rf.py                      Stage 4 improvement (SLIC superpixels + Random Forest), in progress
├── notebooks/
│   ├── 01_dataset_exploration_fixed.ipynb   data inspection, mapping, exclusions, manifest
│   ├── kmeans_baseline.ipynb               Baseline B: K-Means + morphology
│   └── rf_prior_correction.ipynb           prior correction for the Random Forest
├── outputs/                            results (scores, JSON summaries, figures)
├── requirements.txt
└── README.md
```

| Part | Owner |
|---|---|
| Data inspection, mapping, manifest, shared preprocessing (`01_dataset_exploration_fixed.ipynb`, `manifest.py`, `preprocess.py`, `prepare_data.py`) | Leen Abdel Rahman |
| Baseline A, Random Forest (`random_forest.py`) | Suhaib Al Halahla |
| Baseline B, K-Means (`kmeans_baseline.ipynb`); prior correction (`rf_prior_correction.ipynb`); repository integration | Albara Ismail |
| Evaluation and coverage (`evaluation.py`, `coverage.py`) | Mera Musallam |

---

## 3. Setup

Python 3.12 was used. From the repository root:

```bash
pip install -r requirements.txt
```

Use the **same Python** for the terminal and for the notebook kernel (in VS Code: *Python: Select Interpreter*).

---

## 4. Data

**Dataset:** CoralscapesV2 (Sauder et al., 2026), Hugging Face `josauder/coralscapesV2`, default configuration, Apache-2.0 license. 2,433 expert-annotated frames of 2048×1024 pixels with 95 labels.

**Download and export the images** (several GB, first run only):

```bash
python scripts/prepare_data.py
```

It ends with `OK: every manifest path exists.` The images and masks are written to `data/processed/`, which is not tracked by Git.

**Partition (fixed, grouped by dive site):** the official site-disjoint splits are kept, so frames of one survey video never cross partitions.

| Split | Images | Dive sites | Use |
|---|---|---|---|
| train | 1,790 | 34 | fitting models |
| validation | 170 | 3 | choosing parameters, all Stage 3 results |
| test | 472 | 5 | Stage 5 only (not used yet) |

**Quality checks** (in `notebooks/01_dataset_exploration_fixed.ipynb`): every image and mask is readable, every frame is 2048×1024, masks contain only valid label IDs, and the mapping assigns every class exactly once (24 healthy, 19 bleached, 20 dead, 7 algae-covered, 25 non-coral). One exact duplicate was found (test frames 323 and 377); frame 377 is excluded and recorded in `data/exclusions.csv`.

**Labels:** `src/manifest.py` maps the 95 labels to categories **0 Healthy, 1 Bleached, 2 Dead, 3 Algae-covered, 4 Non-coral**, with unlabeled pixels as **255** (ignored in training and evaluation).

**Preprocessing** (`src/preprocess.py`, shared by every method): resize to 1024×512 (area interpolation for images, nearest neighbor for masks), gray-world color correction with gains limited to [1/1.5, 1.5], and CLAHE (clip 2.0, 8×8 tiles) on the L channel of Lab.

---

## 5. How to reproduce the Stage 3 results

Run every command **from the repository root**. Notebooks are run with *Run All* and expect to be opened from `notebooks/`.

### Quick checks of the shared code

```bash
python src/manifest.py          # split sizes and example label mappings
python src/preprocess.py        # shapes, valid labels, saves outputs/plots/preprocess_check.png
python src/evaluation.py --test # unit tests of IoU / Dice
python src/coverage.py --test   # unit test of coverage
```

### Baseline B: K-Means + morphology

Open `notebooks/kmeans_baseline.ipynb` and click *Run All* (about 5–10 minutes).
It fits K-Means on training pixels only, compares 28 settings (sampling × k × vote rule) on validation and saves:

- `outputs/kmeans/tuning_validation.csv` — all 28 settings
- `outputs/kmeans/results_validation.json` — chosen setting (balanced sampling, k = 96, majority vote), mIoU₅, time
- `outputs/kmeans/scores_validation.csv`, `confusion_validation.png`, `examples/`
- `outputs/kmeans/validation/` — predicted masks (values 0–4; not in Git)

### Baseline A: Random Forest

```bash
python src/random_forest.py fit --output outputs/rf_repro
python src/random_forest.py evaluate --output outputs/rf_repro
```

`fit` streams the training images from Hugging Face and extracts features (about 15 minutes), then trains two forests; `evaluate` scores both on validation and keeps the best (50 trees, depth 12). The output folder must be new or belong to the same run. Results: `outputs/rf_repro/results_validation.json`, `tuning_validation.csv`, `scores_validation.csv`.

### Prior correction for the Random Forest

Requires the forest trained above in `outputs/rf_repro/`. Open `notebooks/rf_prior_correction.ipynb` and click *Run All* (about 3–5 minutes). It rescales the forest's probabilities by the real / training category shares with strength α ∈ {0, 0.25, 0.5, 0.75, 1}, chosen on validation, without retraining. α = 0 reproduces the original forest. Results: `outputs/rf_prior/`.

### Shared evaluation and coverage

```bash
python src/evaluation.py --pred-dir outputs/kmeans/validation --output-dir outputs/evaluation/kmeans
python src/evaluation.py --pred-dir outputs/rf_repro/validation --output-dir outputs/evaluation/random_forest
python src/coverage.py   --pred-dir outputs/kmeans/validation --output-dir outputs/coverage/kmeans
python src/coverage.py   --pred-dir outputs/rf_repro/validation --output-dir outputs/coverage/random_forest
```

The evaluator reproduces the scores reported by each method (K-Means 0.2207, Random Forest 0.1834).

---

## 6. Conventions

- **Prediction files:** `outputs/<method>/validation/<image_id>.png`, 1024×512, values 0–4 (category order above).
- **Seeds:** K-Means 0, Random Forest 42.
- **Splits:** models are fitted on train, parameters are chosen on validation, and the test split is not used before Stage 5.
- **Not in Git:** `data/processed/` (images), `models/`, prediction-mask folders and large caches (see `.gitignore`).
- **Branches:** each member works on their own branch and merges into `main` when their part runs.

---

## 7. References and assistance

- J. Sauder et al., "Coralscapes V2: Panoptic and fine-grained visual scene understanding in coral reefs," arXiv:2609.12826, 2026.
- Libraries: OpenCV, scikit-learn, scikit-image, NumPy, pandas, Hugging Face `datasets`.
- Reused code: none. A generative AI assistant (Claude, Anthropic) helped draft and review code and documentation; every result was run and checked by the team.
