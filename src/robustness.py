import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from manifest import PROJECT_ROOT, CATEGORIES, IGNORE_INDEX, load_manifest, mask_to_categories
from preprocess import load_image, load_mask, resize_image, resize_mask, preprocess, to_lab, to_hsv

from random_forest import extract_features
from slic_rf import create_superpixels, extract_region_features


N = len(CATEGORIES)
DARK_FACTORS = [0.7, 0.5, 0.3]
BLUR_SIGMAS = [1.0, 2.0, 4.0]

CONDITIONS = (
    [{"name": "clean", "kind": "clean", "param": None}]
    + [{"name": f"dark_{f}", "kind": "darkness", "param": f} for f in DARK_FACTORS]
    + [{"name": f"blur_{s}", "kind": "blur", "param": s} for s in BLUR_SIGMAS]
)
METHOD_LABELS = {"rfprior": "RF + prior", "slic": "SLIC + RF"}


def degrade(image, kind, param):
    if kind == "clean":
        return image
    if kind == "darkness":
        return np.clip(np.rint(image.astype(np.float32) * param), 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), sigmaX=param)
    raise ValueError(kind)


'''Random Forest + prior correction (rf_prior_correction.ipynb)'''
def make_rf_prior_predictor(model_path, samples_csv, alpha, lbp_radius=1):
    model = joblib.load(model_path)
    if list(model.classes_) != list(range(N)):
        raise ValueError(f"Unexpected model classes: {model.classes_}")
    train_counts = pd.read_csv(samples_csv).set_index("Category").loc[CATEGORIES, "Samples"]
    pi_train = (train_counts / train_counts.sum()).to_numpy()
    stats = (pd.read_csv(PROJECT_ROOT / "data" / "category_pixel_statistics.csv")
             .set_index("category").loc[CATEGORIES, "train"])
    pi_real = (stats / stats.sum()).to_numpy()            # labelled TRAINING pixels only
    weights = (pi_real / pi_train) ** alpha

    def predict(image):
        features = extract_features(image, lbp_radius).reshape(-1, 7)
        scores = model.predict_proba(features) * weights
        return scores.argmax(1).reshape(image.shape[:2]).astype(np.uint8)

    return predict, {"alpha": alpha, "lbp_radius": lbp_radius, "weights": weights.round(4).tolist()}


'''SLIC + Random Forest predictor (slic_rf.py)'''
def make_slic_predictor(folder):
    folder = Path(folder)
    model = joblib.load(folder / "slic_rf.joblib")
    cfg = json.loads((folder / "slic_config.json").read_text())

    def predict(image):
        segments = create_superpixels(image, cfg["n_segments"], cfg["compactness"])
        X = extract_region_features(image, segments, cfg["lbp_radius"], cfg["use_lbp"])
        return model.predict(X)[segments].astype(np.uint8)

    return predict, cfg


def iou_dice(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.zeros(N), where=union > 0)
    denom = 2 * tp + fp + fn
    dice = np.divide(2 * tp, denom, out=np.zeros(N), where=denom > 0)
    return iou, dice



def run(methods, rows, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)

    for _, row in tqdm(rows.iterrows(), total=len(rows), desc="Images"):
        target = cache_dir / f"{row['image_id']}.npz"
        if target.exists():
            continue

        raw = resize_image(load_image(PROJECT_ROOT / row["image_path"]))
        cats = mask_to_categories(resize_mask(load_mask(PROJECT_ROOT / row["mask_path"])))
        valid = cats != IGNORE_INDEX
        y_true = cats[valid].astype(np.int64)

        out = {}
        for cond in CONDITIONS:
            image = degrade(raw, cond["kind"], cond["param"])
            t0 = time.perf_counter()
            image = preprocess(image)
            prep_seconds = time.perf_counter() - t0
            for key, predict in methods.items():
                m0 = time.perf_counter()
                pred = predict(image)
                seconds = prep_seconds + (time.perf_counter() - m0)
                y_pred = pred[valid].astype(np.int64)
                prefix = f"{key}__{cond['name']}"
                out[f"{prefix}__cm"] = np.bincount(
                    N * y_true + y_pred, minlength=N * N).reshape(N, N)
                out[f"{prefix}__sec"] = np.float64(seconds)
                out[f"{prefix}__err"] = (
                    np.float64(abs((y_true == 0).mean() - (y_pred == 0).mean()) * 100)
                    if valid.any() else np.float64(np.nan))

        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **out)
        temp.replace(target)


def aggregate(methods, rows, cache_dir):
    records = []
    for key in methods:
        for cond in CONDITIONS:
            prefix = f"{key}__{cond['name']}"
            total = np.zeros((N, N), dtype=np.int64)
            seconds, errors = [], []
            for image_id in rows["image_id"]:
                with np.load(cache_dir / f"{image_id}.npz") as data:
                    total += data[f"{prefix}__cm"]
                    seconds.append(float(data[f"{prefix}__sec"]))
                    errors.append(float(data[f"{prefix}__err"]))
            iou, dice = iou_dice(total)
            records.append({
                "method": METHOD_LABELS[key], "condition": cond["name"],
                "type": cond["kind"], "setting": cond["param"],
                "n_images": len(rows),
                "mIoU5": iou.mean(), "Mean_Dice": dice.mean(),
                **{f"IoU_{c}": v for c, v in zip(CATEGORIES, iou)},
                "healthy_coverage_error_pp": float(np.nanmean(errors)),
                "predict_seconds_per_image": float(np.mean(seconds)),
            })
    df = pd.DataFrame(records)
    clean = df[df["condition"] == "clean"].set_index("method")["mIoU5"]
    df["mIoU5_change"] = df["mIoU5"] - df["method"].map(clean)
    df["mIoU5_retained_pct"] = df["mIoU5"] / df["method"].map(clean) * 100
    return df


def save_chart(df, out_path, split="validation"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    panels = [("darkness", "Darkness (pixel values multiplied by)", DARK_FACTORS),
              ("blur", "Gaussian blur (sigma in pixels)", BLUR_SIGMAS)]
    for ax, (kind, title, levels) in zip(axes, panels):
        for method in df["method"].unique():
            sub = df[df["method"] == method]
            values = [sub[sub["condition"] == "clean"]["mIoU5"].iloc[0]] + [
                sub[(sub["type"] == kind) & (sub["setting"] == lv)]["mIoU5"].iloc[0] for lv in levels]
            ax.plot(range(4), values, marker="o", label=method)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["clean"] + [str(lv) for lv in levels])
        ax.set_title(title)
        ax.set_xlabel("severity (mild to strong)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"mIoU5 ({split})")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def save_examples(row, out_path):
    raw = resize_image(load_image(PROJECT_ROOT / row["image_path"]))
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(3.2 * len(CONDITIONS), 3.6))
    for c, cond in enumerate(CONDITIONS):
        degraded = degrade(raw, cond["kind"], cond["param"])
        axes[0, c].imshow(degraded)
        axes[0, c].set_title(cond["name"], fontsize=9)
        axes[1, c].imshow(preprocess(degraded))
        for r in range(2):
            axes[r, c].axis("off")
    axes[0, 0].text(-0.05, 0.5, "input", transform=axes[0, 0].transAxes,
                    rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.05, 0.5, "after preprocessing", transform=axes[1, 0].transAxes,
                    rotation=90, va="center", ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rf-model", type=Path, help="pixel Random Forest (.joblib)")
    parser.add_argument("--rf-samples", type=Path, help="training_samples.csv of that forest")
    parser.add_argument("--prior-alpha", type=float, default=0.5,
                        help="prior-correction strength chosen on validation (default 0.5)")
    parser.add_argument("--rf-lbp-radius", type=int, default=1)
    parser.add_argument("--slic-dir", type=Path,
                        help="folder containing slic_rf.joblib and config.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "robustness")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    def absolute(p):
        return p if p.is_absolute() else PROJECT_ROOT / p

    methods, sources, slic_cfg, rf_cfg = {}, {}, None, None
    if args.rf_model:
        if not args.rf_samples:
            parser.error("--rf-model needs --rf-samples (training_samples.csv)")
        methods["rfprior"], rf_cfg = make_rf_prior_predictor(
            absolute(args.rf_model), absolute(args.rf_samples), args.prior_alpha, args.rf_lbp_radius)
        sources["rfprior"] = str(absolute(args.rf_model))
    if args.slic_dir:
        methods["slic"], slic_cfg = make_slic_predictor(absolute(args.slic_dir))
        sources["slic"] = str(absolute(args.slic_dir))
    if not methods:
        parser.error("give at least one of --rf-model and --slic-dir")

    rows = load_manifest(args.split)
    if args.limit:
        rows = rows.iloc[np.linspace(0, len(rows) - 1, args.limit).astype(int)]
    rows = rows.reset_index(drop=True)

    out_dir = absolute(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {"conditions": CONDITIONS, "methods": sources, "slic_config": slic_cfg, "rf_prior_config": rf_cfg,
                "split": args.split, "n_images": len(rows),
                "degradation_stage": "after resize to 1024x512, before gray-world and CLAHE",
                "random_seed": "none (all steps deterministic)"}
    tag = hashlib.md5(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:8]
    cache_dir = out_dir / f"cache_{tag}"
    (out_dir / "robustness_settings.json").write_text(json.dumps(settings, indent=4, default=str))

    run(methods, rows, cache_dir)
    df = aggregate(methods, rows, cache_dir)
    df.to_csv(out_dir / "robustness_results.csv", index=False)
    save_chart(df, out_dir / "robustness_chart.png", split=args.split)
    save_examples(rows.iloc[len(rows) // 2], out_dir / "robustness_examples.png")

    show = ["method", "condition", "mIoU5", "mIoU5_change", "mIoU5_retained_pct",
            "healthy_coverage_error_pp"]
    print("\n", df[show].round(4).to_string(index=False))
    print("\nSaved to", out_dir)


if __name__ == "__main__":
    main()