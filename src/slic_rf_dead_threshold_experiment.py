
import cv2
import numpy as np
import joblib
import time

from skimage.segmentation import slic
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier

from .preprocess import to_lab, to_hsv


# 1. SLIC Superpixel Segmentation

def create_superpixels(
    image,
    n_segments=1000,
    compactness=10
):

    segments = slic(
        image,
        n_segments=n_segments,
        compactness=compactness,
        sigma=1,
        start_label=0,
        channel_axis=-1
    )

    return segments


# 2. Region-Level Feature Extraction

def extract_region_features(
    image,
    segments,
    lbp_radius=1,
    use_lbp=True
):

    lab = to_lab(image)
    hsv = to_hsv(image)

    colors = np.concatenate(
        [lab, hsv],
        axis=2
    ).astype(np.float64)

    ids = segments.ravel()
    n_regions = int(ids.max()) + 1

    counts = np.bincount(
        ids,
        minlength=n_regions
    )

    counts = np.maximum(counts, 1)

    means = []
    stds = []

    for channel in range(6):

        values = colors[:, :, channel].ravel()

        mean = np.bincount(
            ids,
            weights=values,
            minlength=n_regions
        ) / counts

        mean_square = np.bincount(
            ids,
            weights=values ** 2,
            minlength=n_regions
        ) / counts

        std = np.sqrt(
            np.maximum(
                mean_square - mean ** 2,
                0
            )
        )

        means.append(mean)
        stds.append(std)

    features = np.column_stack(
        means + stds
    )

    if use_lbp:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        P = 8 * lbp_radius

        lbp = local_binary_pattern(
            gray,
            P=P,
            R=lbp_radius,
            method="uniform"
        ).astype(np.int32)

        n_bins = P + 2

        histogram = np.bincount(
            ids * n_bins + lbp.ravel(),
            minlength=n_regions * n_bins
        ).reshape(n_regions, n_bins)

        histogram = histogram / counts[:, None]

        features = np.column_stack(
            [features, histogram]
        )

    return features.astype(np.float32)


# 3. Region Ground Truth Labels

def get_region_labels(segments, mask):

    n_regions = int(segments.max()) + 1

    ids = segments.ravel()
    labels = mask.ravel()

    valid = (labels >= 0) & (labels < 5)

    histogram = np.bincount(
        ids[valid] * 5 + labels[valid].astype(int),
        minlength=n_regions * 5
    ).reshape(n_regions, 5)

    region_labels = histogram.argmax(
        axis=1
    ).astype(np.uint8)

    region_labels[
        histogram.sum(axis=1) == 0
    ] = 255

    return region_labels


# 4. Random Forest Training

def train_model(
    X,
    y,
    n_estimators=50,
    max_depth=12,
    seed=42
):

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X, y)

    return model


# 5. Predict Full Segmentation Mask

def predict_mask(
    model,
    image,
    n_segments=1000,
    compactness=10,
    lbp_radius=1,
    use_lbp=True,
    dead_threshold=None
):

    segments = create_superpixels(
        image,
        n_segments,
        compactness
    )

    X = extract_region_features(
        image,
        segments,
        lbp_radius,
        use_lbp
    )

    # Original prediction: Baseline
    if dead_threshold is None:
        predictions = model.predict(X)

    else:
        if not 0 < dead_threshold < 1:
            raise ValueError(
                "dead_threshold must be between 0 and 1"
            )

        probabilities = model.predict_proba(X)

        classes = np.asarray(model.classes_)

        dead_indices = np.where(classes == 2)[0]

        if len(dead_indices) != 1:
            raise ValueError(
                "Model must contain class 2 (Dead)"
            )

        dead_index = dead_indices[0]

        # Highest probability among all classes
        predictions = classes[
            probabilities.argmax(axis=1)
        ].copy()

        # Dead probability
        dead_mask = (
            probabilities[:, dead_index] >= dead_threshold
        )

        # Select the best non-Dead class
        non_dead_indices = np.where(classes != 2)[0]

        non_dead_predictions = classes[
            non_dead_indices[
                probabilities[:, non_dead_indices].argmax(axis=1)
            ]
        ]

        predictions[~dead_mask] = non_dead_predictions[~dead_mask]
        predictions[dead_mask] = 2

    return predictions[segments].astype(np.uint8)


from pathlib import Path
from datasets import load_dataset
from tqdm.auto import tqdm

from .manifest import CATEGORIES, load_manifest

from .preprocess import (
    resize_image,
    resize_mask,
    preprocess
)

from .manifest import mask_to_categories


DATASET = "josauder/coralscapesV2"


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


def collect_training_regions(
    output_dir,
    n_segments=1000,
    compactness=10,
    lbp_radius=1,
    max_per_class=100000,
    seed=42
):

    output_dir = Path(output_dir)

    cache = output_dir / (
        f"regions_{n_segments}_{compactness}_r{lbp_radius}"
    )

    cache.mkdir(
        parents=True,
        exist_ok=True
    )

    total = len(load_manifest("train"))

    block_size = 20

    blocks = range(0, total, block_size)

    first = next(
        (
            i for i in blocks
            if not (cache / f"{i:05d}.npz").exists()
        ),
        total
    )

    print("Total training images:", total)
    print("Starting from image:", first)

    if first < total:

        dataset = load_dataset(
            DATASET,
            name="default",
            split="train",
            streaming=True
        ).skip(first)

        X_block = []
        y_block = []

        for i, sample in enumerate(
            tqdm(
                dataset,
                total=total-first,
                desc="Extracting SLIC regions"
            ),
            start=first
        ):

            if i >= total:
                raise ValueError("Unexpected split length")

            image, mask = prepare_sample(sample)

            segments = create_superpixels(
                image,
                n_segments=n_segments,
                compactness=compactness
            )

            X = extract_region_features(
                image,
                segments,
                lbp_radius=lbp_radius,
                use_lbp=True
            )

            y = get_region_labels(
                segments,
                mask
            )

            valid = y != 255

            X_block.append(X[valid])
            y_block.append(y[valid])

            if (
                (i+1) % block_size == 0
                or i+1 == total
            ):

                block_start = (
                    i // block_size
                ) * block_size

                target = cache / f"{block_start:05d}.npz"

                temp = target.with_suffix(".tmp.npz")

                np.savez_compressed(
                    temp,
                    X=np.concatenate(X_block),
                    y=np.concatenate(y_block)
                )

                temp.replace(target)

                X_block = []
                y_block = []

    if not all(
        (cache / f"{i:05d}.npz").exists()
        for i in blocks
    ):

        raise RuntimeError(
            "Incomplete features. Rerun to resume."
        )

    rng = np.random.default_rng(seed)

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

    selected = []

    for class_id in range(5):

        ids = np.flatnonzero(y_all == class_id)

        if len(ids) == 0:

            raise ValueError(
                f"Missing class: {CATEGORIES[class_id]}"
            )

        n = min(
            len(ids),
            max_per_class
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

    return X_all[ids], y_all[ids]


def evaluate_model(model, config, output_dir, dead_threshold=None):

    import pandas as pd
    import json

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions_dir = output_dir / "validation"
    predictions_dir.mkdir(exist_ok=True)

    cache_dir = output_dir / "validation_cache"
    cache_dir.mkdir(exist_ok=True)

    rows = load_manifest("validation")
    total = len(rows)

    def completed(i):

        name = str(rows.iloc[i]["image_id"])

        return (
            (cache_dir / f"{name}.npz").exists()
            and
            (predictions_dir / f"{name}.png").exists()
        )

    first = next(
        (i for i in range(total)
         if not completed(i)),
        total
    )

    print("Validation images:", total)
    print("Starting from image:", first)

    if first < total:

        dataset = load_dataset(
            DATASET,
            name="default",
            split="validation",
            streaming=True
        ).skip(first)

        for i, sample in enumerate(
            tqdm(
                dataset,
                total=total-first,
                desc="SLIC Validation"
            ),
            start=first
        ):

            if i >= total:
                raise ValueError(
                    "Unexpected validation length"
                )

            if completed(i):
                continue

            image, mask = prepare_sample(sample)

            start = time.perf_counter()

            prediction = predict_mask(
                model,
                image,
                n_segments=config["n_segments"],
                compactness=config["compactness"],
                lbp_radius=config["lbp_radius"],
                use_lbp=config["use_lbp"],
                dead_threshold=dead_threshold
            )

            elapsed = time.perf_counter() - start

            valid = (mask >= 0) & (mask < 5)

            y_true = mask[valid].astype(np.int64)
            y_pred = prediction[valid].astype(np.int64)

            cm = np.bincount(
                5 * y_true + y_pred,
                minlength=25
            ).reshape(5, 5)

            if valid.any():

                true_coverage = np.mean(
                    y_true == 0
                ) * 100

                pred_coverage = np.mean(
                    y_pred == 0
                ) * 100

                error = abs(
                    true_coverage - pred_coverage
                )

            else:
                error = np.nan

            name = str(rows.iloc[i]["image_id"])

            saved = cv2.imwrite(
                str(predictions_dir / f"{name}.png"),
                prediction
            )

            if not saved:
                raise IOError(
                    "Failed to save prediction"
                )

            target = cache_dir / f"{name}.npz"
            temp = target.with_suffix(".tmp.npz")

            np.savez_compressed(
                temp,
                cm=cm,
                seconds=elapsed,
                coverage_error=error
            )

            temp.replace(target)

    if not all(completed(i) for i in range(total)):

        raise RuntimeError(
            "Incomplete validation. Rerun to resume."
        )

    total_cm = np.zeros(
        (5, 5),
        dtype=np.int64
    )

    times = []
    errors = []

    for name in rows["image_id"]:

        with np.load(
            cache_dir / f"{name}.npz"
        ) as data:

            total_cm += data["cm"]

            times.append(
                float(data["seconds"])
            )

            errors.append(
                float(data["coverage_error"])
            )

    tp = np.diag(total_cm).astype(float)

    fp = total_cm.sum(axis=0) - tp
    fn = total_cm.sum(axis=1) - tp

    union = tp + fp + fn

    iou = np.divide(
        tp,
        union,
        out=np.zeros(5),
        where=union > 0
    )

    dice_denominator = 2 * tp + fp + fn

    dice = np.divide(
        2 * tp,
        dice_denominator,
        out=np.zeros(5),
        where=dice_denominator > 0
    )

    scores = pd.DataFrame({
        "Category": CATEGORIES,
        "IoU": iou,
        "Dice": dice
    })

    results = {
        **config,
        "dead_threshold": dead_threshold,
        "n_validation_images": total,
        "mIoU5": float(np.mean(iou)),
        "Mean_Dice": float(np.mean(dice)),
        "seconds_per_image": float(np.mean(times)),
        "healthy_coverage_error_pp": float(
            np.nanmean(errors)
        )
    }

    scores.to_csv(
        output_dir / "scores_validation.csv",
        index=False
    )

    np.save(
        output_dir / "confusion_validation.npy",
        total_cm
    )

    with open(
        output_dir / "results_validation.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    return scores, results


def main():
    """Reproduce the six completed Stage 4 experiments."""
    import argparse
    import json
    import pandas as pd

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--dead-threshold',
        type=float,
        default=None
    )

    parser.add_argument(
        '--predict-only',
        action='store_true'
    )

    parser.add_argument(
        '--model-path',
        type=Path,
        default=None
    )
    parser.add_argument('--experiment', default='all', choices=[
        'all', 'slic_1000_c10', 'slic_1000_c10_balanced',
        'slic_1000_c10_no_lbp', 'slic_500_c10_balanced',
        'slic_1000_c20_balanced', 'slic_1000_c20_no_lbp'])
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    specs = [
        ('slic_1000_c10', 1000, 10, 50, 12, None, True),
        ('slic_1000_c10_balanced', 1000, 10, 100, 20, 'balanced', True),
        ('slic_1000_c10_no_lbp', 1000, 10, 100, 20, 'balanced', False),
        ('slic_500_c10_balanced', 500, 10, 100, 20, 'balanced', True),
        ('slic_1000_c20_balanced', 1000, 20, 100, 20, 'balanced', True),
        ('slic_1000_c20_no_lbp', 1000, 20, 100, 20, 'balanced', False),
    ]
        # Evaluate an existing model without retraining
    if args.predict_only:

        if args.model_path is None:
            parser.error(
                "--model-path is required with --predict-only"
            )

        if args.experiment == "all":
            parser.error(
                "Choose one experiment with --predict-only"
            )

        if args.dead_threshold is None:
            parser.error(
                "--dead-threshold is required with --predict-only"
            )

        if not 0 < args.dead_threshold < 1:
            parser.error(
                "--dead-threshold must be between 0 and 1"
            )

        if not args.model_path.exists():
            parser.error("Model file does not exist")

        config_path = args.model_path.parent / "config.json"

        if not config_path.exists():
            parser.error("Model config.json does not exist")

        config = json.loads(
            config_path.read_text()
        )

        model = joblib.load(args.model_path)

        print("Loaded existing model:", args.model_path)
        print("Dead threshold:", args.dead_threshold)
        print("Training skipped.")

        scores, results = evaluate_model(
            model,
            config,
            root,
            dead_threshold=args.dead_threshold
        )

        print(scores.to_string(index=False))
        print(json.dumps(results, indent=4))

        return
    for name, n, c, trees, depth, weights, lbp in specs:
        if args.experiment not in ('all', name):
            continue
        folder = root / name
        folder.mkdir(exist_ok=True)
        config = dict(n_segments=n, compactness=c, lbp_radius=1,
                      n_estimators=trees, max_depth=depth, seed=42,
                      use_lbp=lbp, max_per_class=100000, class_weight=weights)
        config_path = folder / 'config.json'
        if config_path.exists():
            previous = json.loads(config_path.read_text())
            previous.setdefault('class_weight', None)
            if previous != config:
                raise ValueError(f'Existing configuration differs: {folder}')
        config_path.write_text(json.dumps(config, indent=4))
        path = folder / 'slic_rf.joblib'
        if path.exists():
            model = joblib.load(path)
        else:
            X, y = collect_training_regions(root, n, c, 1, 100000, 42)
            counts = np.bincount(y.astype(int), minlength=5)
            pd.DataFrame({'Category': CATEGORIES, 'Region Samples': counts}).to_csv(folder / 'training_samples.csv', index=False)
            if not lbp:
                X = X[:, :12].copy()
            model = RandomForestClassifier(n_estimators=trees, max_depth=depth,
                         class_weight=weights, random_state=42, n_jobs=-1)
            model.fit(X, y)
            tmp = path.with_suffix('.tmp')
            joblib.dump(model, tmp, compress=3)
            tmp.replace(path)
            del X, y
        scores, results = evaluate_model(model, config, folder)
        print(scores.to_string(index=False))
        print(json.dumps(results, indent=4))
        del model
    # Collect any completed experiments, including resumed runs.
    records = []
    for name, *_ in specs:
        path = root / name / 'results_validation.json'
        if path.exists():
            records.append({'Experiment': name, **json.loads(path.read_text())})
    if records:
        pd.DataFrame(records).sort_values('mIoU5', ascending=False).to_csv(root / 'all_experiments.csv', index=False)


if __name__ == '__main__':
    main()
