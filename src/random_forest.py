
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import local_binary_pattern
from tqdm.auto import tqdm

from .manifest import (
    CATEGORIES,
    load_manifest,
    mask_to_categories
)

from .preprocess import (
    resize_image,
    resize_mask,
    preprocess,
    to_lab,
    to_hsv
)


# ==========================================
# 1. Configuration
# ==========================================

DATASET = "josauder/coralscapesV2"

SEED = 42
MAX_PER_IMAGE = 500
MAX_PER_CLASS = 100000
BLOCK_SIZE = 20

LBP_RADIUS = 1

PARAMS = [
    (50, 12),
    (100, 20)
]


# ==========================================
# 2. Dataset Loading
# ==========================================

def stream(split):

    return load_dataset(
        DATASET,
        name="default",
        split=split,
        streaming=True
    )


def prepare_sample(sample):

    raw_image = np.asarray(
        sample["image"].convert("RGB")
    )

    raw_mask = np.asarray(sample["label"])

    image = preprocess(
        resize_image(raw_image)
    )

    mask = mask_to_categories(
        resize_mask(raw_mask)
    )

    return image, mask


# ==========================================
# 3. Feature Extraction: Lab + HSV + LBP
# ==========================================

def extract_features(image, lbp_radius=None):

    if lbp_radius is None:
        lbp_radius = LBP_RADIUS

    lab = to_lab(image)

    hsv = to_hsv(image)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    lbp = local_binary_pattern(
        gray,
        P=8 * lbp_radius,
        R=lbp_radius,
        method="uniform"
    )

    features = np.concatenate(
        [lab, hsv, lbp[..., None]],
        axis=2
    )

    return features.astype(np.float32)


# ==========================================
# 4. Class-Capped Pixel Sampling
# ==========================================

def sample_pixels(features, mask, seed):

    rng = np.random.default_rng(seed)

    X = features.reshape(-1, 7)
    y = mask.ravel()

    selected = []

    for class_id in range(5):

        indices = np.flatnonzero(
            y == class_id
        )

        if len(indices) == 0:
            continue

        n = min(
            len(indices),
            MAX_PER_IMAGE
        )

        ids = rng.choice(
            indices,
            size=n,
            replace=False
        )

        selected.append(ids)

    if not selected:
        return X[:0], y[:0]

    ids = np.concatenate(selected)

    return X[ids], y[ids]


# ==========================================
# 5. Checkpoint Saving
# ==========================================

def atomic_save(path, **arrays):

    temp_path = path.with_suffix(
        ".tmp.npz"
    )

    np.savez_compressed(
        temp_path,
        **arrays
    )

    temp_path.replace(path)


# ==========================================
# 6. Collect Real Training Samples
# ==========================================

def collect_training_samples(root):

    cache = root / "training_blocks"

    cache.mkdir(
        parents=True,
        exist_ok=True
    )

    total_images = len(
        load_manifest("train")
    )

    blocks = range(
        0,
        total_images,
        BLOCK_SIZE
    )

    first = next(
        (
            i for i in blocks
            if not (
                cache / f"{i:05d}.npz"
            ).exists()
        ),
        total_images
    )

    print("Total training images:", total_images)
    print("Starting from image:", first)

    if first < total_images:

        X_block = []
        y_block = []

        dataset = stream("train").skip(first)

        for i, sample in enumerate(
            tqdm(
                dataset,
                total=total_images-first,
                desc="Training samples"
            ),
            start=first
        ):

            if i >= total_images:
                raise ValueError(
                    "Unexpected training split length"
                )

            image, mask = prepare_sample(
                sample
            )

            features = extract_features(
                image
            )

            X, y = sample_pixels(
                features,
                mask,
                seed=SEED+i
            )

            X_block.append(X)
            y_block.append(y)

            if (
                (i+1) % BLOCK_SIZE == 0
                or i+1 == total_images
            ):

                block_start = (
                    i // BLOCK_SIZE
                ) * BLOCK_SIZE

                atomic_save(
                    cache / f"{block_start:05d}.npz",
                    X=np.concatenate(X_block),
                    y=np.concatenate(y_block)
                )

                X_block = []
                y_block = []

    if not all(
        (cache / f"{i:05d}.npz").exists()
        for i in blocks
    ):

        raise RuntimeError(
            "Incomplete training data. Rerun to resume."
        )

    X_list = []
    y_list = []

    for i in blocks:

        with np.load(
            cache / f"{i:05d}.npz"
        ) as data:

            X_list.append(data["X"])
            y_list.append(data["y"])

    X_all = np.concatenate(X_list)
    y_all = np.concatenate(y_list)

    rng = np.random.default_rng(SEED)

    selected = []

    for class_id in range(5):

        ids = np.flatnonzero(
            y_all == class_id
        )

        if len(ids) == 0:

            raise ValueError(
                f"Missing class: {CATEGORIES[class_id]}"
            )

        n = min(
            len(ids),
            MAX_PER_CLASS
        )

        selected.append(
            rng.choice(
                ids,
                size=n,
                replace=False
            )
        )

    ids = np.concatenate(selected)

    rng.shuffle(ids)

    X_train = X_all[ids]
    y_train = y_all[ids]

    counts = np.bincount(
        y_train,
        minlength=5
    )

    summary = pd.DataFrame({
        "Category": CATEGORIES,
        "Samples": counts
    })

    summary.to_csv(
        root / "training_samples.csv",
        index=False
    )

    print(summary.to_string(index=False))

    print("Total samples:", len(y_train))

    return X_train, y_train


# ==========================================
# 7. Random Forest Training
# ==========================================

def fit(root):

    model_dir = root / "candidates"

    model_dir.mkdir(
        exist_ok=True
    )

    paths = [
        model_dir / f"rf_{trees}_{depth}.joblib"
        for trees, depth in PARAMS
    ]

    if all(p.exists() for p in paths):

        print("Candidate models already trained.")

        return

    X_train, y_train = collect_training_samples(
        root
    )

    for trees, depth in PARAMS:

        model_path = model_dir / (
            f"rf_{trees}_{depth}.joblib"
        )

        if model_path.exists():

            print("Already trained:", model_path.name)

            continue

        print("\nTraining Random Forest")

        print("Trees:", trees)
        print("Maximum depth:", depth)

        start = time.perf_counter()

        model = RandomForestClassifier(
            n_estimators=trees,
            max_depth=depth,
            random_state=SEED,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train
        )

        temp_path = model_path.with_suffix(".tmp")

        joblib.dump(
            model,
            temp_path,
            compress=3
        )

        temp_path.replace(model_path)

        elapsed = (
            time.perf_counter() - start
        )

        print("Training completed!")
        print("Time:", round(elapsed, 2))
        print("Saved:", model_path)

        del model


# ==========================================
# 8. Predict Segmentation Mask
# ==========================================

def predict_mask(model, image):

    features = extract_features(image)

    h, w, _ = features.shape

    X = features.reshape(-1, 7)

    prediction = model.predict(X)

    return prediction.reshape(
        h, w
    ).astype(np.uint8)


# ==========================================
# 9. Evaluation Metrics
# ==========================================

def calculate_metrics(cm):

    tp = np.diag(cm).astype(float)

    fp = cm.sum(axis=0) - tp

    fn = cm.sum(axis=1) - tp

    union = tp + fp + fn

    iou = np.divide(
        tp,
        union,
        out=np.zeros(5),
        where=union > 0
    )

    denominator = 2 * tp + fp + fn

    dice = np.divide(
        2 * tp,
        denominator,
        out=np.zeros(5),
        where=denominator > 0
    )

    return iou, dice


# ==========================================
# 10. Validation and Hyperparameter Tuning
# ==========================================

def evaluate(root):

    rows = load_manifest("validation")

    total_images = len(rows)

    results = []

    for trees, depth in PARAMS:

        model_path = (
            root / "candidates" /
            f"rf_{trees}_{depth}.joblib"
        )

        model = joblib.load(model_path)

        folder = (
            root / "candidates" /
            f"val_{trees}_{depth}"
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        def completed(i):

            name = str(rows.iloc[i]["image_id"])

            return (
                (folder / f"{name}.npz").exists()
                and
                (folder / f"{name}.png").exists()
            )

        first = next(
            (
                i for i in range(total_images)
                if not completed(i)
            ),
            total_images
        )

        if first < total_images:

            dataset = stream(
                "validation"
            ).skip(first)

            for i, sample in enumerate(
                tqdm(
                    dataset,
                    total=total_images-first,
                    desc=f"Validation RF {trees}/{depth}"
                ),
                start=first
            ):

                if i >= total_images:

                    raise ValueError(
                        "Unexpected validation length"
                    )

                if completed(i):
                    continue

                # End-to-end time: decode + resize + preprocess + features + prediction
                start = time.perf_counter()

                image, mask = prepare_sample(
                    sample
                )

                prediction = predict_mask(
                    model,
                    image
                )

                elapsed = (
                    time.perf_counter() - start
                )

                valid = mask != 255

                y_true = mask[valid].astype(
                    np.int64
                )

                y_pred = prediction[valid].astype(
                    np.int64
                )

                cm = np.bincount(
                    5 * y_true + y_pred,
                    minlength=25
                ).reshape(5, 5)

                if valid.any():

                    true_coverage = (
                        np.mean(y_true == 0) * 100
                    )

                    pred_coverage = (
                        np.mean(y_pred == 0) * 100
                    )

                    error = abs(
                        true_coverage -
                        pred_coverage
                    )

                else:
                    error = np.nan

                name = str(
                    rows.iloc[i]["image_id"]
                )

                saved = cv2.imwrite(
                    str(folder / f"{name}.png"),
                    prediction
                )

                if not saved:

                    raise IOError(
                        "Could not save prediction"
                    )

                atomic_save(
                    folder / f"{name}.npz",
                    cm=cm,
                    seconds=elapsed,
                    coverage_error=error
                )

        if not all(
            completed(i)
            for i in range(total_images)
        ):

            raise RuntimeError(
                "Validation incomplete. Rerun to resume."
            )

        total_cm = np.zeros(
            (5, 5),
            dtype=np.int64
        )

        times = []
        errors = []

        for name in rows["image_id"]:

            with np.load(
                folder / f"{name}.npz"
            ) as data:

                total_cm += data["cm"]

                times.append(
                    float(data["seconds"])
                )

                errors.append(
                    float(data["coverage_error"])
                )

        iou, dice = calculate_metrics(
            total_cm
        )

        result = {
            "n_estimators": trees,
            "max_depth": depth,
            "lbp_radius": LBP_RADIUS,
            "seed": SEED,
            "n_validation_images": total_images,
            "mIoU5": float(np.mean(iou)),
            "Mean_Dice": float(np.mean(dice)),
            "seconds_per_image": float(np.mean(times)),
            "healthy_coverage_error_pp": float(np.nanmean(errors))
        }

        results.append(result)

        print(result)

        del model

    tuning = pd.DataFrame(results)

    tuning.to_csv(
        root / "tuning_validation.csv",
        index=False
    )

    best_index = tuning["mIoU5"].idxmax()

    best = results[best_index]

    trees = best["n_estimators"]
    depth = best["max_depth"]

    print("\nBest parameters:")

    print(best)

    best_folder = (
        root / "candidates" /
        f"val_{trees}_{depth}"
    )

    best_model = (
        root / "candidates" /
        f"rf_{trees}_{depth}.joblib"
    )

    shutil.copy2(
        best_model,
        root / "random_forest.joblib"
    )

    output = root / "validation"

    output.mkdir(exist_ok=True)

    total_cm = np.zeros(
        (5, 5),
        dtype=np.int64
    )

    for name in rows["image_id"]:

        shutil.copy2(
            best_folder / f"{name}.png",
            output / f"{name}.png"
        )

        with np.load(
            best_folder / f"{name}.npz"
        ) as data:

            total_cm += data["cm"]

    iou, dice = calculate_metrics(total_cm)

    scores = pd.DataFrame({
        "Category": CATEGORIES,
        "IoU": iou,
        "Dice": dice
    })

    scores.to_csv(
        root / "scores_validation.csv",
        index=False
    )

    np.save(
        root / "confusion_validation.npy",
        total_cm
    )

    with open(
        root / "results_validation.json",
        "w"
    ) as f:

        json.dump(
            best,
            f,
            indent=4
        )

    print("\nFinal validation results:")

    print(scores.to_string(index=False))

    print("\nmIoU:", best["mIoU5"])


# ==========================================
# 11. Command Line Interface
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["fit", "evaluate"]
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    parser.add_argument("--lbp-radius", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    LBP_RADIUS = args.lbp_radius
    if LBP_RADIUS == 2:
        PARAMS = [(50, 12)]

    # Prevent mixing cached samples or models from different radii.
    config_file = args.output / "experiment_config.json"
    config = {"lbp_radius": LBP_RADIUS, "seed": SEED}
    if config_file.exists():
        if json.loads(config_file.read_text()) != config:
            parser.error("Use a separate output directory for each radius.")
    elif args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory for reproduction.")
    args.output.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(config, indent=2))

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.command == "fit":

        fit(args.output)

    elif args.command == "evaluate":

        evaluate(args.output)
