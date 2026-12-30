# Dataset and Annotations

## 1. Dataset Source

This project uses the **CoralscapesV2** dataset for coral reef health and habitat mapping.

Dataset source: [CoralscapesV2 on Hugging Face](https://huggingface.co/datasets/josauder/coralscapesV2)

The dataset contains underwater images and their corresponding pixel-level annotation masks. The images and masks are organized into training, validation, and test splits.

## 2. Dataset Splits

After excluding the designated excluded sample, the dataset contains 2,432 usable images.

| Split | Number of Images |
|---|---:|
| Training | 1,790 |
| Validation | 170 |
| Test | 472 |
| **Total** | **2,432** |

The `manifest.csv` file contains 2,433 records, including one excluded record. The excluded record is not included in the split counts above.

The test split is reserved for final evaluation and is not used for model training or parameter selection.

## 3. Image Preprocessing

The original images have a resolution of 2048 × 1024 pixels. For this project, they are resized to 1024 × 512 pixels before further processing.

Image preprocessing includes:
- Conversion from BGR to RGB.
- Gray-world color correction, with a maximum gain of 1.5.
- Contrast Limited Adaptive Histogram Equalization (CLAHE).

The annotation masks are resized using nearest-neighbor interpolation to preserve their discrete label IDs.

## 4. Class Categories

The original annotations contain 95 labeled classes. These classes are grouped into five broader categories representing coral health conditions and non-coral objects.

| Category Index | Category | Description |
|---:|---|---|
| 0 | Healthy | Living, healthy coral |
| 1 | Bleached | Bleached coral |
| 2 | Dead | Dead coral |
| 3 | Algae-covered | Coral covered with algae |
| 4 | Non-coral | Non-coral objects and organisms that do not represent coral health conditions |

The 95 original annotation classes are distributed as follows:

| Category | Number of Original Annotation Classes |
|---|---:|
| Healthy | 24 |
| Bleached | 19 |
| Dead | 20 |
| Algae-covered | 7 |
| Non-coral | 25 |
| **Total** | **95** |

## 5. Label Mapping and Unlabelled Pixels

The original annotation IDs (1–95) are mapped into five project categories with indices 0–4. For example:
- Original label ID `2` (Acropora alive) maps to `Healthy`.
- Original label ID `3` (Acropora bleached) maps to `Bleached`.
- Original label ID `4` (Acropora dead) maps to `Dead`.
- Original label ID `5` (Algae-covered brain coral) maps to `Algae-covered`.
- Original label ID `1` (Acanthaster planci) maps to `Non-coral`.

The value `255` is used as the ignore index for unlabelled pixels. Original annotation ID `0` represents void or unlabelled pixels and is mapped to `255`. Any original label ID not defined in `class_mapping.json` is also mapped to `255`.

Pixels with value `255` are excluded from valid pixel selection during training and from metric calculations during evaluation. This behavior is implemented in `src/random_forest.py`, `src/slic_rf.py`, `src/kmeans_seeded.py`, and `src/evaluation.py`.

## 6. Data Files

The `data` directory contains the following important files:

### `manifest.csv`

The dataset manifest, which records the information associated with each image and its annotation mask.

Its columns are:
- `image_id`: Unique image identifier.
- `image_path`: Path to the image file.
- `mask_path`: Path to the corresponding annotation mask.
- `split`: Dataset split (`train`, `validation`, or `test`).
- `source_group`: Source group associated with the image.
- `excluded`: Indicates whether the record is excluded from the usable dataset.

The manifest is used by the project to load the appropriate images and masks for each split.

### `class_mapping.json`

Defines the mapping from each of the 95 original annotation IDs to one of the five health categories.

Each entry contains:
- `original_label`: Original annotation class name.
- `Health_category`: Assigned project category.
- `mapping_rule`: Explanation of the mapping decision.

### `category_pixel_statistics.csv`

Contains the number of pixels belonging to each of the five mapped categories, reported separately for the training, validation, and test splits, along with the total pixel count for each category.

---

The preprocessing and label-mapping implementation is available in `src/preprocess.py` and `src/manifest.py`.