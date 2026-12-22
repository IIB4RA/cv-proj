"""Stage 4: end-to-end time per image for every method on this machine.

Each image is read from disk, resized, colour-corrected (gray-world + CLAHE) and predicted;
the clock covers all of that. Same validation images and same steps for every method.

Run from the repository root:
    python src/time_all.py --label laptop-i7-13620H
"""
import argparse
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from manifest import PROJECT_ROOT, CATEGORIES, load_manifest
from preprocess import load_image, resize_image, preprocess
from random_forest import predict_mask as rf_predict
from slic_rf import predict_mask as slic_predict
from kmeans_predict import clean
from prior_correction import prior_weights, predict_prior

ROOT = PROJECT_ROOT


def kmeans_method(path):
    saved = joblib.load(path)
    km, cmap, kernel = saved["kmeans"], saved["cluster_to_category"], saved["morph_kernel"]

    def predict(image):
        import cv2
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        ids = km.predict(lab.reshape(-1, 3).astype(np.float32)).reshape(lab.shape[:2])
        return clean(cmap[ids], kernel) - 1
    return predict


def deeplab_method(path, tta):
    import torch
    import torch.nn.functional as F
    import segmentation_models_pytorch as smp
    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, classes=5).eval()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)                # ImageNet statistics
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    sizes, mirror = ([0.75, 1.0, 1.25], True) if tta else ([1.0], False)

    @torch.no_grad()
    def predict(image):
        x = (torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255 - mean) / std
        h, w = x.shape[2:]
        total = 0
        for s in sizes:
            xs = F.interpolate(x, size=(int(h * s) // 16 * 16, int(w * s) // 16 * 16), mode="bilinear", align_corners=False)
            for flip in ([False, True] if mirror else [False]):
                p = model(xs.flip(3) if flip else xs).softmax(1)
                total = total + F.interpolate(p.flip(3) if flip else p, size=(h, w), mode="bilinear", align_corners=False)
        return total.argmax(1)[0].numpy().astype(np.uint8)
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="name of this machine, e.g. laptop-i7-13620H")
    parser.add_argument("--n", type=int, default=20, help="number of validation images (spread over the split)")
    parser.add_argument("--kmeans", type=Path, default=ROOT / "models" / "kmeans_baseline.joblib")
    parser.add_argument("--rf", type=Path, default=ROOT / "outputs" / "rf_repro" / "random_forest.joblib")
    parser.add_argument("--slic", type=Path, default=ROOT / "outputs" / "slic_repro" / "slic_1000_c20_balanced" / "slic_rf.joblib")
    parser.add_argument("--deeplab", type=Path, default=ROOT / "models" / "deeplab_best.pt")
    parser.add_argument("--skip-deeplab", action="store_true")
    args = parser.parse_args()

    rf = joblib.load(args.rf)
    train_counts = pd.read_csv(ROOT / "outputs" / "rf_repro" / "training_samples.csv").set_index("Category").loc[CATEGORIES, "Samples"]
    real = pd.read_csv(ROOT / "data" / "category_pixel_statistics.csv").set_index("category").loc[CATEGORIES, "train"]
    weights = prior_weights(train_counts.to_numpy(), real.to_numpy(), 0.5)    # same alpha as Stage 3
    slic = joblib.load(args.slic)

    methods = {
        "K-Means": kmeans_method(args.kmeans),
        "Random Forest": lambda im: rf_predict(rf, im),
        "RF + prior": lambda im: predict_prior(rf, im, weights),
        "SLIC + RF": lambda im: slic_predict(slic, im, 1000, 20, 1, True),
    }
    if not args.skip_deeplab:
        methods["DeepLabV3+ (CPU)"] = deeplab_method(args.deeplab, tta=False)
        methods["DeepLabV3+ + TTA (CPU)"] = deeplab_method(args.deeplab, tta=True)

    val = load_manifest("validation")
    rows = val.iloc[np.linspace(0, len(val) - 1, args.n).astype(int)]
    cpu = platform.processor() or platform.machine()
    results = []
    for name, predict in methods.items():
        predict(preprocess(resize_image(load_image(ROOT / rows.iloc[0]["image_path"]))))   # warm-up, not timed
        times = []
        for _, r in rows.iterrows():
            start = time.perf_counter()
            pred = predict(preprocess(resize_image(load_image(ROOT / r["image_path"]))))   # read + preprocess + predict
            times.append(time.perf_counter() - start)
            assert pred.shape == (512, 1024)
        results.append({"method": name, "seconds_per_image": np.mean(times), "max_seconds": np.max(times),
                        "n_images": len(times), "machine": args.label, "cpu": cpu})
        print(f"{name:24s} {np.mean(times):6.3f} s per image")

    out = ROOT / "outputs" / "timing" / f"stage4_{args.label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).round(4).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
