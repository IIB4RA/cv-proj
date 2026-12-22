# ReefVision: Coral Reef Health Segmentation

---

## Stage 4: improved system and experimental comparison (current)

All Stage 4 numbers are on the **170 validation images**, from the files in `outputs/`, one seed per method. **The test split has not been used.**

### Results

| Method | Key settings | mIoU₅ | Healthy | Bleached | Dead | Algae | Non-coral | Healthy coverage error | Images < 5 pp | Time / image |
|---|---|---|---|---|---|---|---|---|---|---|
| K-Means (Baseline B) | Lab, k = 96, balanced sampling | 22.1 | 24.4 | 13.8 | 5.9 | 0.0 | 66.3 | 18.5 pp | 14% | 0.12 s |
| Random Forest (Baseline A) | Lab + HSV + LBP pixels | 18.3 | 21.9 | 6.5 | 11.0 | 0.2 | 52.1 | 9.9 pp | 34% | 0.47 s |
| RF + prior correction | α = 0.5 | 23.0 | 26.3 | 14.6 | 0.0 | 0.1 | 74.1 | 12.8 pp | 29% | 0.52 s |
| **SLIC + RF (improvement)** | 1,000 regions, compactness 20, balanced weights | **28.0** | 26.6 | 22.4 | 24.0 | 0.3 | 66.7 | 11.0 pp | 29% | 0.57 s |
| DeepLabV3+ (deep reference) | ResNet-50, TTA (6 views) | 48.0 | 64.6 | 48.8 | 35.5 | 2.0 | 88.9 | 2.7 pp | 81% | 4.79 s (CPU) / 0.11 s (GPU) |

- IoU in %. Times are end to end (read + preprocessing + method), mean of 20 validation images on the Stage 3 laptop CPU (Intel Core i7-13620H), measured with `python src/time_all.py --label laptop-i7-13620H` (`outputs/timing/stage4_laptop-i7-13620H.csv`; run by Leen). DeepLab: 0.88 s on that CPU without TTA, 4.79 s with TTA, 0.11 s on an RTX 3060 GPU.
- Gap closed by SLIC: G = (28.0 − 23.0) / (48.0 − 23.0) = **20%** (target 25%).
- Controlled comparisons, robustness checks and failure cases: see the Stage 4 report and the folders below.

### Changes since Stage 3

- **One software environment.** The same SLIC + RF configuration gives **28.0%** with scikit-learn **1.7.1** and **27.1%** with scikit-learn 1.9.1 (the two versions build different class-weighted forests). All Stage 4 results come from the environment below, and `requirements.txt` now pins scikit-learn 1.7.1 and adds PyTorch and segmentation-models-pytorch.
- **Reference baseline** for Stage 4 is the best Stage 3 method, RF + prior correction (23.0%).
- **Timing** of all classical methods is end to end on one desktop CPU.

### Environment

Python 3.13 (Miniconda) with the versions in `requirements.txt` (scikit-learn 1.7.1, numpy 2.5.4, scikit-image 0.26.0, OpenCV 5.0.0, PyTorch 2.6.0 + CUDA 12.4, segmentation-models-pytorch 0.6.0). Run every script and notebook with this interpreter. DeepLab training needs an NVIDIA GPU (RTX 3060 used).

### How to reproduce Stage 4

Run from the repository root, in this order (steps 3–6 need step 1).

| # | What | Command | Output |
|---|---|---|---|
| 1 | SLIC + RF (final setting) | `python src/slic_rf.py --output outputs/slic_repro --experiment slic_1000_c20_balanced` | `outputs/slic_repro/slic_1000_c20_balanced/` (model, scores, predictions); first run also builds the training-region cache |
| 1b | Shared scoring of SLIC + RF (same tools as the baselines) | `python src/evaluation.py --pred-dir outputs/slic_repro/slic_1000_c20_balanced/validation --output-dir outputs/evaluation/slic_rf` and `python src/coverage.py --pred-dir outputs/slic_repro/slic_1000_c20_balanced/validation --output-dir outputs/coverage/slic_rf` | `outputs/evaluation/slic_rf/`, `outputs/coverage/slic_rf/` |
| 2 | SLIC settings + LBP comparison (Suhaib) | `python src/slic_rf.py --output outputs/slic_rf` | `outputs/slic_rf/` (`slic_tuning.csv`, `final_lbp_ablation.csv`) |
| 3 | Imbalance comparison (Albara) | `notebooks/ablation_imbalance.ipynb`, Run All | `outputs/ablation_imbalance/` |
| 4 | Dead threshold (Mera), e.g. 0.30 | `python src/slic_rf_dead_threshold_experiment.py --predict-only --experiment slic_1000_c20_balanced --model-path outputs/slic_repro/slic_1000_c20_balanced/slic_rf.joblib --dead-threshold 0.30 --output outputs/check_threshold_030` (also 0.35, 0.40, 0.50) | `outputs/check_threshold_0*/` |
| 5 | Robustness: illumination + blur (Leen) | `python src/robustness.py --rf-model outputs/rf_repro/random_forest.joblib --rf-samples outputs/rf_repro/training_samples.csv --slic-dir <folder with slic_rf.joblib and slic_config.json> --out outputs/robustness_both` | `outputs/robustness_both/` |
| 6 | Report figure + failure-case table | `python src/stage4_figures.py` | `outputs/stage4_figures/` |
| 7 | DeepLabV3+ reference (GPU, ~2 h) | `notebooks/deeplab_trial.ipynb`, Run All | `outputs/deeplab/`, `models/deeplab_best.pt` |
| 8 | Test-time augmentation | `notebooks/deeplab_tta.ipynb`, Run All | `outputs/deeplab_tta/` |

- For step 5, `slic_config.json` is a copy of `outputs/slic_repro/slic_1000_c20_balanced/config.json` placed next to the model.
- Failure cases selected by Mera: `outputs/selected_failure_cases/` (from the 15 lowest per-image mIoU of SLIC + RF, `outputs/stage4_figures/per_image_slic.csv`).
- Models, prediction masks and caches are not in Git (too large); the commands above recreate them.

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
- Times are end to end (read + preprocessing + method), averaged over 20 validation images on a laptop CPU (Intel Core i7-13620H, 10 cores, 16 threads).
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
│   ├── show_samples.py                 grid of validation images, preprocessed versions and category masks
│   ├── compare_color.py                plain gray-world vs gain caps vs CLAHE on four validation images
│   ├── kmeans_predict.py               Baseline B: masks from the trained K-Means model (no retraining)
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
| Data inspection, mapping, manifest, shared preprocessing (`01_dataset_exploration_fixed.ipynb`, `manifest.py`, `preprocess.py`, `show_samples.py`, `compare_color.py`, `prepare_data.py`) | Leen Abdel Rahman |
| Baseline A, Random Forest (`random_forest.py`) | Suhaib Al Halahla |
| Baseline B, K-Means (`kmeans_baseline.ipynb`, `kmeans_predict.py`); prior correction (`rf_prior_correction.ipynb`); repository integration | Albara Ismail |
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
python src/show_samples.py      # saves outputs/plots/samples_validation.png
python src/compare_color.py     # saves outputs/plots/color_compare.png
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
- `models/kmeans_baseline.joblib` — the trained model (not in Git; created by the notebook)

To segment new images with the saved model, without opening the notebook or retraining:

```bash
python src/kmeans_predict.py --images photo1.jpg photo2.png --output outputs/kmeans_predict
python src/kmeans_predict.py --split validation --output outputs/kmeans_predict
```

It applies the same preprocessing, clusters and morphology as the notebook and saves 1024×512 masks with values 0–4. On the 170 validation images its masks are identical, pixel for pixel, to the notebook's.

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
python src/evaluation.py --pred-dir outputs/rf_prior/validation --output-dir outputs/evaluation/rf_prior
python src/coverage.py   --pred-dir outputs/kmeans/validation --output-dir outputs/coverage/kmeans
python src/coverage.py   --pred-dir outputs/rf_repro/validation --output-dir outputs/coverage/random_forest
python src/coverage.py   --pred-dir outputs/rf_prior/validation --output-dir outputs/coverage/rf_prior
```

The evaluator reproduces the scores reported by each method (K-Means 0.2207, Random Forest 0.1834, Random Forest + prior 0.2303).

---

## 6. Conventions

- **Prediction files:** `outputs/<method>/validation/<image_id>.png`, 1024×512, values 0–4 (category order above).
- **Seeds:** K-Means 0, Random Forest 42.
- **Splits:** models are fitted on train, parameters are chosen on validation, and the test split is not used before Stage 5.
- **Not in Git:** `data/processed/` (images), `models/`, prediction-mask folders and large caches (see `.gitignore`).
- **Branches:** each member works on their own branch and merges into `main` when their part runs.

