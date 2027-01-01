"""
Evaluation utilities for ReefVision.

Computes:
- Confusion Matrix
- Per-category IoU
- Per-category Dice
- Mean IoU (mIoU_5)
- Mean Dice (mDice_5)
- Per-image evaluation scores

Saves:
- category_scores.csv
- per_image_scores.csv
- confusion_matrix.csv
- summary.json
- confusion_matrix.png

Label convention:
0 = Healthy
1 = Bleached
2 = Dead
3 = Algae-covered
4 = Non-coral
255 = Ignore / Unlabeled
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Imports
# --------------------------------------------------

try:
    from .manifest import (
        PROJECT_ROOT,
        CATEGORIES,
        IGNORE_INDEX,
        load_manifest,
        mask_to_categories,
    )
except ImportError:
    from manifest import (
        PROJECT_ROOT,
        CATEGORIES,
        IGNORE_INDEX,
        load_manifest,
        mask_to_categories,
    )


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_CLASSES = len(CATEGORIES)

TARGET_WIDTH = 1024
TARGET_HEIGHT = 512

TARGET_SIZE = (TARGET_WIDTH, TARGET_HEIGHT)


# --------------------------------------------------
# Load Ground Truth
# --------------------------------------------------

def load_ground_truth(mask_path, target_size=TARGET_SIZE):

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        raise FileNotFoundError(
            f"Could not read ground-truth mask: {mask_path}"
        )

    if mask.ndim != 2:
        raise ValueError(
            f"Expected a single-channel mask: {mask_path}"
        )

    if (
        mask.shape[1] != target_size[0]
        or mask.shape[0] != target_size[1]
    ):

        mask = cv2.resize(
            mask,
            target_size,
            interpolation=cv2.INTER_NEAREST
        )

    mask = mask_to_categories(mask)

    return mask.astype(np.uint8)


# --------------------------------------------------
# Load Prediction
# --------------------------------------------------

def load_prediction(pred_path):

    prediction = cv2.imread(
        str(pred_path),
        cv2.IMREAD_UNCHANGED
    )

    if prediction is None:
        raise FileNotFoundError(
            f"Could not read prediction: {pred_path}"
        )

    if prediction.ndim != 2:
        raise ValueError(
            f"Expected a single-channel prediction: {pred_path}"
        )

    expected_shape = (
        TARGET_HEIGHT,
        TARGET_WIDTH
    )

    if prediction.shape != expected_shape:
        raise ValueError(
            f"Invalid prediction dimensions in {pred_path}. "
            f"Expected {expected_shape}, got {prediction.shape}."
        )

    # Validate labels before converting to uint8.
    valid_values = set(
        np.unique(prediction).tolist()
    )

    allowed_values = set(range(NUM_CLASSES)) | {
        IGNORE_INDEX
    }

    unexpected = valid_values - allowed_values

    if unexpected:
        raise ValueError(
            f"Unexpected labels in {pred_path}: "
            f"{sorted(unexpected)}"
        )

    return prediction.astype(np.uint8)


# --------------------------------------------------
# Create Confusion Matrix
# --------------------------------------------------

def create_confusion_matrix():

    return np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )


# --------------------------------------------------
# Update Confusion Matrix
# --------------------------------------------------

def update_confusion_matrix(
    confusion_matrix,
    ground_truth,
    prediction
):

    if ground_truth.shape != prediction.shape:
        raise ValueError(
            "Ground truth and prediction shapes do not match."
        )

    # Ignore unlabeled pixels in Ground Truth.
    valid_mask = ground_truth != IGNORE_INDEX

    gt_valid = ground_truth[valid_mask]
    pred_valid = prediction[valid_mask]

    if gt_valid.size == 0:
        return confusion_matrix

    if np.any(
        (gt_valid < 0) | (gt_valid >= NUM_CLASSES)
    ):
        raise ValueError(
            "Ground truth contains invalid category labels."
        )

    # Predictions on valid GT pixels must be 0-4.
    if np.any(
        (pred_valid < 0) | (pred_valid >= NUM_CLASSES)
    ):
        raise ValueError(
            "Prediction contains invalid labels "
            "inside valid ground-truth regions."
        )

    encoded = (
        gt_valid.astype(np.int64) * NUM_CLASSES
        + pred_valid.astype(np.int64)
    )

    counts = np.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES
    )

    confusion_matrix += counts.reshape(
        NUM_CLASSES,
        NUM_CLASSES
    )

    return confusion_matrix


# --------------------------------------------------
# Calculate Dataset-Level Metrics
# --------------------------------------------------

def calculate_metrics(confusion_matrix):

    true_positive = np.diag(confusion_matrix)

    ground_truth_count = confusion_matrix.sum(axis=1)

    predicted_count = confusion_matrix.sum(axis=0)

    false_positive = predicted_count - true_positive

    false_negative = ground_truth_count - true_positive

    union = (
        true_positive
        + false_positive
        + false_negative
    )

    # IoU for each category.
    iou = np.divide(
        true_positive,
        union,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=union != 0
    )

    # Dice for each category.
    dice_denominator = (
        2 * true_positive
        + false_positive
        + false_negative
    )

    dice = np.divide(
        2 * true_positive,
        dice_denominator,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=dice_denominator != 0
    )

    category_scores = pd.DataFrame({

        "Category": CATEGORIES,

        "IoU": iou,

        "Dice": dice,

        "GT_Pixels": ground_truth_count,

        "Predicted_Pixels": predicted_count,

        "TP": true_positive,

        "FP": false_positive,

        "FN": false_negative,

    })

    summary = {

        "mIoU_5": float(np.mean(iou)),

        "mDice_5": float(np.mean(dice)),

        "total_valid_pixels": int(
            ground_truth_count.sum()
        ),

    }

    return category_scores, summary


# --------------------------------------------------
# Calculate Per-Image Metrics
# --------------------------------------------------

def calculate_per_image_metrics(confusion_matrix):

    true_positive = np.diag(confusion_matrix)

    ground_truth_count = confusion_matrix.sum(axis=1)

    predicted_count = confusion_matrix.sum(axis=0)

    false_positive = predicted_count - true_positive

    false_negative = ground_truth_count - true_positive

    union = (
        true_positive
        + false_positive
        + false_negative
    )

    dice_denominator = (
        2 * true_positive
        + false_positive
        + false_negative
    )

    iou = np.divide(
        true_positive,
        union,
        out=np.full(NUM_CLASSES, np.nan),
        where=union != 0
    )

    dice = np.divide(
        2 * true_positive,
        dice_denominator,
        out=np.full(NUM_CLASSES, np.nan),
        where=dice_denominator != 0
    )

    # Exclude categories absent from both GT and prediction.
    valid_categories = union > 0

    if np.any(valid_categories):

        mean_iou = float(
            np.mean(iou[valid_categories])
        )

        mean_dice = float(
            np.mean(dice[valid_categories])
        )

    else:

        mean_iou = float("nan")
        mean_dice = float("nan")

    return mean_iou, mean_dice


# --------------------------------------------------
# Save Confusion Matrix Plot
# --------------------------------------------------

def save_confusion_matrix_plot(
    confusion_matrix,
    output_path
):

    plt.figure(figsize=(9, 7))

    plt.imshow(
        confusion_matrix,
        interpolation="nearest",
        cmap="Blues"
    )

    plt.title("Confusion Matrix")

    plt.colorbar()

    tick_marks = np.arange(NUM_CLASSES)

    plt.xticks(
        tick_marks,
        CATEGORIES,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        tick_marks,
        CATEGORIES
    )

    threshold = confusion_matrix.max() / 2.0

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

            value = confusion_matrix[i, j]

            plt.text(
                j,
                i,
                format(value, "d"),
                horizontalalignment="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                )
            )

    plt.ylabel("Ground Truth")
    plt.xlabel("Prediction")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# Get Value From Manifest Row
# --------------------------------------------------

def get_row_value(row, possible_names):

    for name in possible_names:

        if name in row.index:
            return row[name]

    raise KeyError(
        f"Could not find any of these columns: {possible_names}. "
        f"Available columns: {list(row.index)}"
    )


# --------------------------------------------------
# Evaluate Dataset
# --------------------------------------------------

def evaluate_dataset(
    pred_dir,
    split="validation",
    output_dir=None
):

    pred_dir = Path(pred_dir)

    if not pred_dir.is_absolute():
        pred_dir = PROJECT_ROOT / pred_dir

    if not pred_dir.exists():
        raise FileNotFoundError(
            f"Prediction directory does not exist: {pred_dir}"
        )

    if output_dir is None:

        output_dir = (
            PROJECT_ROOT
            / "outputs"
            / "evaluation"
            / pred_dir.parent.name
        )

    else:

        output_dir = Path(output_dir)

        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load manifest.
    manifest = load_manifest(split)

    confusion_matrix = create_confusion_matrix()

    per_image_rows = []

    analyzed_images = 0

    for _, row in manifest.iterrows():

        image_id = str(
            get_row_value(
                row,
                ["image_id", "id", "frame_id"]
            )
        )

        mask_path = Path(
            get_row_value(
                row,
                ["mask_path", "label_path", "annotation_path"]
            )
        )

        if not mask_path.is_absolute():
            mask_path = PROJECT_ROOT / mask_path

        pred_path = pred_dir / f"{image_id}.png"

        if not pred_path.exists():
            raise FileNotFoundError(
                f"Missing prediction for image {image_id}: "
                f"{pred_path}"
            )

        # Load Ground Truth and Prediction.
        ground_truth = load_ground_truth(mask_path)

        prediction = load_prediction(pred_path)

        # Update overall confusion matrix.
        update_confusion_matrix(
            confusion_matrix,
            ground_truth,
            prediction
        )

        # Calculate individual image metrics.
        image_confusion = create_confusion_matrix()

        update_confusion_matrix(
            image_confusion,
            ground_truth,
            prediction
        )

        image_miou, image_mdice = (
            calculate_per_image_metrics(image_confusion)
        )

        per_image_rows.append({

            "Image_ID": image_id,

            "mIoU_5": image_miou,

            "mDice_5": image_mdice,

            "Valid_Pixels": int(
                np.count_nonzero(
                    ground_truth != IGNORE_INDEX
                )
            ),

        })

        analyzed_images += 1

    # Calculate overall dataset metrics.
    category_scores, summary = calculate_metrics(
        confusion_matrix
    )

    per_image_scores = pd.DataFrame(
        per_image_rows
    )

    summary["split"] = split

    summary["n_images"] = analyzed_images

    # Save category scores.
    category_scores.to_csv(
        output_dir / "category_scores.csv",
        index=False
    )

    # Save per-image scores.
    per_image_scores.to_csv(
        output_dir / "per_image_scores.csv",
        index=False
    )

    # Save confusion matrix.
    confusion_df = pd.DataFrame(
        confusion_matrix,
        index=CATEGORIES,
        columns=CATEGORIES
    )

    confusion_df.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    # Save summary JSON.
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # Save confusion matrix figure.
    save_confusion_matrix_plot(
        confusion_matrix,
        output_dir / "confusion_matrix.png"
    )

    # Print results.
    print("\nEvaluation completed!")

    print(f"Split: {split}")

    print(f"Number of images: {analyzed_images}")

    print(f"mIoU_5: {summary['mIoU_5']:.4f}")

    print(f"mDice_5: {summary['mDice_5']:.4f}")

    print(
        f"Valid pixels: {summary['total_valid_pixels']}"
    )

    print("\nPer-category results:")

    print(
        category_scores[
            [
                "Category",
                "IoU",
                "Dice",
                "GT_Pixels",
                "Predicted_Pixels"
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved in: {output_dir}")

    return category_scores, summary


# --------------------------------------------------
# Test 1: Known IoU
# --------------------------------------------------

def test_known_iou():

    gt = np.array([
        [0, 0, 1],
        [1, 255, 2]
    ], dtype=np.uint8)

    pred = np.array([
        [0, 1, 1],
        [0, 255, 2]
    ], dtype=np.uint8)

    confusion = create_confusion_matrix()

    update_confusion_matrix(
        confusion,
        gt,
        pred
    )

    scores, summary = calculate_metrics(confusion)

    healthy_iou = scores.loc[
        scores["Category"] == "Healthy",
        "IoU"
    ].iloc[0]

    expected_iou = 1 / 3

    assert np.isclose(
        healthy_iou,
        expected_iou
    ), (
        f"Expected Healthy IoU = {expected_iou}, "
        f"got {healthy_iou}"
    )

    assert summary["total_valid_pixels"] == 5

    print("Known-IoU test passed!")

    print(f"Healthy IoU = {healthy_iou:.4f}")

    print(
        f"Valid pixels = {summary['total_valid_pixels']}"
    )


# --------------------------------------------------
# Test 2: Absent Category Handling
# --------------------------------------------------

def test_absent_category_handling():

    gt = np.array([
        [0, 0],
        [1, 1]
    ], dtype=np.uint8)

    pred = np.array([
        [0, 1],
        [1, 1]
    ], dtype=np.uint8)

    confusion = create_confusion_matrix()

    update_confusion_matrix(
        confusion,
        gt,
        pred
    )

    mean_iou, mean_dice = (
        calculate_per_image_metrics(confusion)
    )

    # Categories 2, 3 and 4 are absent from both masks.
    # Only categories 0 and 1 should affect the mean.

    expected_iou = (0.5 + 2/3) / 2

    expected_dice = (2/3 + 4/5) / 2

    assert np.isclose(
        mean_iou,
        expected_iou
    ), (
        f"Expected mIoU = {expected_iou}, "
        f"got {mean_iou}"
    )

    assert np.isclose(
        mean_dice,
        expected_dice
    ), (
        f"Expected mDice = {expected_dice}, "
        f"got {mean_dice}"
    )

    print("Absent-category handling test passed!")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate ReefVision segmentation predictions."
    )

    parser.add_argument(
        "--pred-dir",
        type=str,
        help="Directory containing prediction masks."
    )

    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "validation", "test"],
        default="validation"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run evaluation unit tests."
    )

    args = parser.parse_args()

    if args.test:

        test_known_iou()

        test_absent_category_handling()

        return

    if args.pred_dir is None:

        parser.error(
            "--pred-dir is required unless --test is used."
        )

    evaluate_dataset(
        pred_dir=args.pred_dir,
        split=args.split,
        output_dir=args.output_dir
    )


if __name__ == "__main__":

    main()