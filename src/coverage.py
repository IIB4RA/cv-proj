"""
Coverage analysis for ReefVision.

Calculates:
- Per-category coverage percentage for each image.
- Coverage error compared with ground truth.
- Dataset-level coverage statistics.
- Healthy coverage error statistics.
- Prediction overlays and segmentation masks.
- Original / Ground Truth / Prediction comparison figures.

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


NUM_CLASSES = len(CATEGORIES)
HEALTHY_THRESHOLD_PP = 5.0

# Colors in RGB format
CATEGORY_COLORS = {
    "Healthy": (0, 180, 0),
    "Bleached": (255, 220, 0),
    "Dead": (220, 0, 0),
    "Algae-covered": (0, 150, 150),
    "Non-coral": (100, 100, 100),
}


# --------------------------------------------------
# 1. Load Ground Truth
# --------------------------------------------------

def load_ground_truth(mask_path, target_size):
    """Load original ground-truth mask and map it to five categories."""

    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise FileNotFoundError(
            f"Could not read ground-truth mask: {mask_path}"
        )

    if mask.ndim == 3:
        raise ValueError(
            f"Expected a single-channel mask, got shape {mask.shape}"
        )

    width, height = target_size

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask_to_categories(mask)


# --------------------------------------------------
# 2. Load Predictions
# --------------------------------------------------

def load_prediction(pred_path):
    """Load a five-category prediction mask."""

    prediction = cv2.imread(
        str(pred_path),
        cv2.IMREAD_UNCHANGED
    )

    if prediction is None:
        raise FileNotFoundError(
            f"Could not read prediction: {pred_path}"
        )

    if prediction.ndim == 3:
        raise ValueError(
            f"Expected a single-channel prediction, got {prediction.shape}"
        )

    # Validate labels BEFORE converting to uint8.
    valid_values = set(np.unique(prediction).tolist())
    allowed_values = set(range(NUM_CLASSES)) | {IGNORE_INDEX}

    unexpected = valid_values - allowed_values

    if unexpected:
        raise ValueError(
            f"Unexpected labels in {pred_path}: {sorted(unexpected)}"
        )

    prediction = prediction.astype(np.uint8)

    return prediction


# --------------------------------------------------
# 3. Calculate Coverage
# --------------------------------------------------

def calculate_coverage(mask, valid_mask=None):
    """
    Calculate category pixel counts and percentages.

    Pixels with label 255 are excluded.
    If valid_mask is provided, only those pixels are counted.
    """

    if valid_mask is None:
        valid_mask = mask != IGNORE_INDEX
    else:
        valid_mask = valid_mask & (mask != IGNORE_INDEX)

    total_valid = int(np.count_nonzero(valid_mask))

    result = {
        "Total_Valid_Pixels": total_valid
    }

    for class_id, category in enumerate(CATEGORIES):

        count = int(
            np.count_nonzero(
                (mask == class_id) & valid_mask
            )
        )

        percentage = (
            (count / total_valid) * 100
            if total_valid > 0
            else 0.0
        )

        result[f"{category}_Pixels"] = count
        result[f"{category}_Coverage_Percent"] = percentage

    return result


# --------------------------------------------------
# 4. Calculate Coverage Error
# --------------------------------------------------

def calculate_coverage_error(prediction, ground_truth):
    """Compare predicted coverage with ground-truth coverage."""

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: prediction {prediction.shape}, "
            f"ground truth {ground_truth.shape}"
        )

    # Use the same valid ground-truth pixels for a fair comparison.
    valid_mask = ground_truth != IGNORE_INDEX

    # Predictions must contain a valid category (0-4)
    # wherever the ground truth contains a valid pixel.
    invalid_predictions = (
        (prediction == IGNORE_INDEX) & valid_mask
    )

    if np.any(invalid_predictions):
        invalid_count = int(np.count_nonzero(invalid_predictions))

        raise ValueError(
            f"Prediction contains {invalid_count} ignored pixels "
            "inside valid ground-truth regions."
        )

    gt_coverage = calculate_coverage(
        ground_truth,
        valid_mask,
    )

    pred_coverage = calculate_coverage(
        prediction,
        valid_mask,
    )

    errors = {}

    for category in CATEGORIES:

        pred_value = pred_coverage[
            f"{category}_Coverage_Percent"
        ]

        gt_value = gt_coverage[
            f"{category}_Coverage_Percent"
        ]

        errors[f"{category}_Coverage_Error_pp"] = abs(
            pred_value - gt_value
        )

    return gt_coverage, pred_coverage, errors


# --------------------------------------------------
# 5. Create Color Mask
# --------------------------------------------------

def create_color_mask(mask):
    """Convert category IDs into an RGB color mask."""

    height, width = mask.shape

    color_mask = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    for class_id, category in enumerate(CATEGORIES):
        color_mask[mask == class_id] = CATEGORY_COLORS[category]

    # Unlabeled pixels appear black.
    color_mask[mask == IGNORE_INDEX] = (0, 0, 0)

    return color_mask


# --------------------------------------------------
# 6. Create Prediction Overlay
# --------------------------------------------------

def create_overlay(image_path, prediction, output_path):
    """Create an overlay of prediction on the original image."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    height, width = prediction.shape

    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )

    color_mask_rgb = create_color_mask(prediction)

    color_mask_bgr = cv2.cvtColor(
        color_mask_rgb,
        cv2.COLOR_RGB2BGR,
    )

    overlay = cv2.addWeighted(
        image,
        0.5,
        color_mask_bgr,
        0.5,
        0,
    )

    # Keep unlabeled pixels unchanged.
    valid = prediction != IGNORE_INDEX
    overlay[~valid] = image[~valid]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv2.imwrite(str(output_path), overlay)


# --------------------------------------------------
# 7. Create Original / GT / Prediction Comparison
# --------------------------------------------------

def create_comparison_figure(
    image_path,
    ground_truth,
    prediction,
    output_path,
):
    """
    Save a three-panel comparison:
    Original image | Ground Truth | Prediction.
    """

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    height, width = prediction.shape

    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    gt_color = create_color_mask(ground_truth)
    pred_color = create_color_mask(prediction)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5)
    )

    axes[0].imshow(image_rgb)
    axes[0].set_title("Original Image")

    axes[1].imshow(gt_color)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(pred_color)
    axes[2].set_title("Prediction")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "ReefVision - Segmentation Comparison",
        fontsize=14
    )

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------
# 8. Coverage Comparison Chart
# --------------------------------------------------

def create_coverage_chart(
    gt_coverage,
    pred_coverage,
    output_path,
):
    """Compare ground-truth and predicted coverage."""

    gt_values = [
        gt_coverage[f"{category}_Coverage_Percent"]
        for category in CATEGORIES
    ]

    pred_values = [
        pred_coverage[f"{category}_Coverage_Percent"]
        for category in CATEGORIES
    ]

    x = np.arange(NUM_CLASSES)
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    bars_gt = ax.bar(
        x - width / 2,
        gt_values,
        width,
        label="Ground Truth"
    )

    bars_pred = ax.bar(
        x + width / 2,
        pred_values,
        width,
        label="Prediction"
    )

    ax.set_ylabel("Coverage (%)")
    ax.set_xlabel("Category")

    ax.set_title(
        "Ground Truth vs Predicted Category Coverage"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        CATEGORIES,
        rotation=20,
        ha="right"
    )

    ax.set_ylim(0, 100)
    ax.legend()

    for bars in [bars_gt, bars_pred]:
        for bar in bars:
            value = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------
# 9. Analyze Dataset
# --------------------------------------------------

def analyze_dataset(pred_dir, split="validation", output_dir=None):
    """Analyze coverage for every image in the selected split."""

    pred_dir = Path(pred_dir)

    if not pred_dir.is_absolute():
        pred_dir = PROJECT_ROOT / pred_dir

    if not pred_dir.exists():
        raise FileNotFoundError(
            f"Prediction folder does not exist: {pred_dir}"
        )

    if output_dir is None:
        output_dir = (
            PROJECT_ROOT
            / "outputs"
            / "coverage"
            / pred_dir.parent.name
        )
    else:
        output_dir = Path(output_dir)

        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_manifest(split)

    if manifest.empty:
        raise ValueError(
            f"No images found for split: {split}"
        )

    overlay_dir = output_dir / "overlays"
    mask_dir = output_dir / "segmentation_masks"
    comparison_dir = output_dir / "comparisons"

    overlay_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    total_predicted_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    total_ground_truth_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64,
    )

    for _, row in manifest.iterrows():

        image_id = str(row["image_id"])

        pred_path = pred_dir / f"{image_id}.png"

        if not pred_path.exists():
            raise FileNotFoundError(
                f"Missing prediction for image {image_id}: {pred_path}"
            )

        image_path = PROJECT_ROOT / row["image_path"]
        gt_path = PROJECT_ROOT / row["mask_path"]

        prediction = load_prediction(pred_path)

        ground_truth = load_ground_truth(
            gt_path,
            target_size=(
                prediction.shape[1],
                prediction.shape[0],
            ),
        )

        gt_coverage, pred_coverage, errors = (
            calculate_coverage_error(
                prediction,
                ground_truth,
            )
        )

        result = {
            "image_id": image_id,
            "Total_Valid_Pixels": gt_coverage[
                "Total_Valid_Pixels"
            ],
        }

        for category in CATEGORIES:

            result[f"{category}_GT_Percent"] = (
                gt_coverage[
                    f"{category}_Coverage_Percent"
                ]
            )

            result[f"{category}_Predicted_Percent"] = (
                pred_coverage[
                    f"{category}_Coverage_Percent"
                ]
            )

            result[f"{category}_Coverage_Error_pp"] = (
                errors[
                    f"{category}_Coverage_Error_pp"
                ]
            )

            class_id = CATEGORIES.index(category)

            total_ground_truth_counts[class_id] += (
                gt_coverage[f"{category}_Pixels"]
            )

            total_predicted_counts[class_id] += (
                pred_coverage[f"{category}_Pixels"]
            )

        rows.append(result)

        # Save segmentation mask.
        cv2.imwrite(
            str(mask_dir / f"{image_id}.png"),
            prediction,
        )

        # Save prediction overlay.
        create_overlay(
            image_path,
            prediction,
            overlay_dir / f"{image_id}.png",
        )

        # Save side-by-side comparison.
        create_comparison_figure(
            image_path,
            ground_truth,
            prediction,
            comparison_dir / f"{image_id}.png",
        )

    # --------------------------------------------------
    # Save Per-image Coverage Table
    # --------------------------------------------------

    results_df = pd.DataFrame(rows)

    results_df.to_csv(
        output_dir / "coverage_per_image.csv",
        index=False,
    )

    # --------------------------------------------------
    # Dataset-level Coverage
    # --------------------------------------------------

    total_gt = int(total_ground_truth_counts.sum())
    total_pred = int(total_predicted_counts.sum())

    summary = {
        "Split": split,
        "Number_of_Images": len(results_df),
        "Total_GT_Valid_Pixels": total_gt,
        "Total_Predicted_Valid_Pixels": total_pred,
    }

    for class_id, category in enumerate(CATEGORIES):

        gt_percentage = (
            total_ground_truth_counts[class_id] / total_gt * 100
            if total_gt > 0
            else 0.0
        )

        pred_percentage = (
            total_predicted_counts[class_id] / total_pred * 100
            if total_pred > 0
            else 0.0
        )

        summary[f"{category}_GT_Coverage_Percent"] = (
            float(gt_percentage)
        )

        summary[f"{category}_Predicted_Coverage_Percent"] = (
            float(pred_percentage)
        )

        summary[f"{category}_Coverage_Error_pp"] = (
            float(abs(pred_percentage - gt_percentage))
        )

    # --------------------------------------------------
    # Healthy Coverage Error Statistics
    # --------------------------------------------------

    healthy_error_column = "Healthy_Coverage_Error_pp"

    healthy_errors = results_df[healthy_error_column]

    successful_images = int(
        (healthy_errors < HEALTHY_THRESHOLD_PP).sum()
    )

    failed_images = int(
        (healthy_errors >= HEALTHY_THRESHOLD_PP).sum()
    )

    mean_healthy_error = float(
        healthy_errors.mean()
    )

    success_rate = (
        successful_images / len(results_df) * 100
        if len(results_df) > 0
        else 0.0
    )

    summary.update({
        "Healthy_Coverage_Error_Threshold_pp": HEALTHY_THRESHOLD_PP,
        "Mean_Healthy_Coverage_Error_pp": mean_healthy_error,
        "Images_Within_5pp": successful_images,
        "Images_Outside_5pp": failed_images,
        "Healthy_Coverage_Success_Rate_Percent": float(success_rate),
    })

    # --------------------------------------------------
    # Save JSON Summary
    # --------------------------------------------------

    with open(
        output_dir / "coverage_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # Save Dataset-level Coverage Chart
    # --------------------------------------------------

    dataset_gt_coverage = {
        f"{category}_Coverage_Percent":
            summary[f"{category}_GT_Coverage_Percent"]
        for category in CATEGORIES
    }

    dataset_pred_coverage = {
        f"{category}_Coverage_Percent":
            summary[f"{category}_Predicted_Coverage_Percent"]
        for category in CATEGORIES
    }

    create_coverage_chart(
        dataset_gt_coverage,
        dataset_pred_coverage,
        output_dir / "coverage_chart.png",
    )

    # --------------------------------------------------
    # Print Results
    # --------------------------------------------------

    print("\nCoverage analysis completed!")

    print(f"Images analyzed: {len(results_df)}")

    print(f"Results saved in: {output_dir}")

    print("\nDataset coverage summary:")

    for category in CATEGORIES:

        print(
            f"{category}: "
            f"GT = {summary[f'{category}_GT_Coverage_Percent']:.2f}% | "
            f"Predicted = "
            f"{summary[f'{category}_Predicted_Coverage_Percent']:.2f}% | "
            f"Error = "
            f"{summary[f'{category}_Coverage_Error_pp']:.2f} pp"
        )

    print("\nHealthy Coverage Evaluation:")

    print(
        f"Mean error: {mean_healthy_error:.2f} pp"
    )

    print(
        f"Images within 5 pp: "
        f"{successful_images}/{len(results_df)}"
    )

    print(
        f"Images outside 5 pp: "
        f"{failed_images}/{len(results_df)}"
    )

    print(
        f"Success rate: {success_rate:.2f}%"
    )

    print(
        f"\nComparison images saved in: {comparison_dir}"
    )

    return results_df, summary


# --------------------------------------------------
# 10. Coverage Test
# --------------------------------------------------

def test_coverage():
    """Test coverage calculations using a hand-made mask."""

    mask = np.array([
        [0, 0, 1],
        [1, 2, 255],
    ], dtype=np.uint8)

    result = calculate_coverage(mask)

    assert result["Total_Valid_Pixels"] == 5

    assert np.isclose(
        result["Healthy_Coverage_Percent"],
        40.0,
    )

    assert np.isclose(
        result["Bleached_Coverage_Percent"],
        40.0,
    )

    assert np.isclose(
        result["Dead_Coverage_Percent"],
        20.0,
    )

    print("Coverage test passed!")
    print("Healthy = 40%")
    print("Bleached = 40%")
    print("Dead = 20%")
    print("Unlabeled pixels ignored.")


# --------------------------------------------------
# 11. Main
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Analyze ReefVision category coverage."
    )

    parser.add_argument(
        "--pred-dir",
        type=str,
        help="Folder containing prediction masks.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation", "test"],
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--test",
        action="store_true",
    )

    args = parser.parse_args()

    if args.test:

        test_coverage()

    elif args.pred_dir:

        analyze_dataset(
            pred_dir=args.pred_dir,
            split=args.split,
            output_dir=args.output_dir,
        )

    else:

        parser.error(
            "Provide --pred-dir or use --test."
        )
