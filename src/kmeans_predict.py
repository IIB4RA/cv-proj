# Baseline B: predict 5-category masks with the trained K-Means model.

import argparse
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from manifest import PROJECT_ROOT, load_manifest
from preprocess import load_image, resize_image, preprocess

MODEL_PATH = PROJECT_ROOT / "models" / "kmeans_baseline.joblib"


def load_model(path=MODEL_PATH):
    saved = joblib.load(path)
    return saved["kmeans"], saved["cluster_to_category"], saved["morph_kernel"]


def clean(mask, kernel_size):
    """Opening then closing per category; a pixel changes only if exactly one category claims it."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    claims = np.stack([
        cv2.morphologyEx(cv2.morphologyEx((mask == c).astype(np.uint8), cv2.MORPH_OPEN, kernel),
                         cv2.MORPH_CLOSE, kernel)
        for c in range(1, 6)
    ]).astype(bool)
    out = mask.copy()
    one = claims.sum(0) == 1
    out[one] = claims.argmax(0)[one] + 1
    return out


def predict_image(rgb, km, cluster_to_category, kernel_size):
    """RGB image of any size -> mask 512x1024 with values 0-4."""
    rgb = preprocess(resize_image(rgb))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    clusters = km.predict(lab.reshape(-1, 3).astype(np.float32)).reshape(h, w)
    return clean(cluster_to_category[clusters], kernel_size) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", type=Path, help="image files to segment")
    source.add_argument("--split", choices=["train", "validation", "test"], help="every image of a manifest split")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "kmeans_predict")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    km, cluster_to_category, kernel_size = load_model(args.model)
    if args.images:
        items = [(p.stem, p) for p in args.images]
    else:
        rows = load_manifest(args.split)
        items = [(r["image_id"], PROJECT_ROOT / r["image_path"]) for _, r in rows.iterrows()]

    args.output.mkdir(parents=True, exist_ok=True)
    times = []
    for name, path in items:
        start = time.perf_counter()                       # end to end: read + preprocess + K-Means + morphology
        mask = predict_image(load_image(path), km, cluster_to_category, kernel_size)
        times.append(time.perf_counter() - start)
        cv2.imwrite(str(args.output / f"{name}.png"), mask)
    print(f"{len(items)} masks saved to {args.output} ({np.mean(times):.3f} s per image)")


if __name__ == "__main__":
    main()
