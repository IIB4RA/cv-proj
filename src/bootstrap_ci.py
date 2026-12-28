"""
    python -m src.bootstrap_ci --split test --ref "RF + prior" ^
        --pred "K-Means=outputs/kmeans/test" ^
        --pred "RF + prior=outputs/rf_prior/test" ^
        --pred "SLIC + RF=outputs/slic/test" ^
        --out outputs/bootstrap_test
   Each folder holds one PNG per image (<image_id>.png, values 0-4, 1024x512).

"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import PROJECT_ROOT, CATEGORIES, IGNORE_INDEX, load_manifest, mask_to_categories
from preprocess import load_mask, resize_mask

N = len(CATEGORIES)


# IoU per category from confusion matrices
def ious(sum_cms):
    tp = np.einsum("...ii->...i", sum_cms).astype(float)
    fp = sum_cms.sum(axis=-2) - tp
    fn = sum_cms.sum(axis=-1) - tp
    union = tp + fp + fn
    return np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)


def resample_indices(n_images, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n_images, size=(n_boot, n_images))


# (n_boot, N) IoU values: one row per resample of the images
def boot_ious(cms, idx, chunk=100):
    out = []
    for start in range(0, len(idx), chunk):
        out.append(ious(cms[idx[start:start + chunk]].sum(axis=1)))
    return np.concatenate(out)


def boot_mean(values, idx):
    return values[idx].mean(axis=1)


def interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)



def per_image_from_masks(split, pred_dir):
    rows = load_manifest(split)
    cms = np.zeros((len(rows), N, N), dtype=np.int64)
    errors = np.zeros(len(rows))
    for i, row in rows.iterrows():
        truth = mask_to_categories(resize_mask(load_mask(PROJECT_ROOT / row["mask_path"])))
        pred = cv2.imread(str(pred_dir / f"{row['image_id']}.png"), cv2.IMREAD_UNCHANGED)
        if pred is None:
            raise FileNotFoundError(f"missing prediction: {pred_dir / (row['image_id'] + '.png')}")
        if pred.shape != truth.shape:
            raise ValueError(f"{row['image_id']}: prediction is {pred.shape}, expected {truth.shape}")
        valid = truth != IGNORE_INDEX
        y_true = truth[valid].astype(np.int64)
        y_pred = pred[valid].astype(np.int64)
        if y_pred.size and y_pred.max() >= N:
            raise ValueError(f"{row['image_id']}: prediction values must be 0-{N - 1}")
        cms[i] = np.bincount(N * y_true + y_pred, minlength=N * N).reshape(N, N)
        errors[i] = abs((y_true == 0).mean() - (y_pred == 0).mean()) * 100 if valid.any() else np.nan
    return rows["image_id"].tolist(), cms, errors


def run_masks(args):
    preds = {}
    for item in args.pred:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--pred must look like name=folder, got: {item}")
        p = Path(path)
        preds[name] = p if p.is_absolute() else PROJECT_ROOT / p
    if args.ref not in preds:
        raise SystemExit(f"--ref {args.ref!r} must be one of the --pred names: {list(preds)}")

    data, ids = {}, None
    for name, folder in preds.items():
        image_ids, cms, errors = per_image_from_masks(args.split, folder)
        if ids is not None and image_ids != ids:
            raise SystemExit("methods were scored on different image lists")
        ids = image_ids
        data[name] = (cms, errors)
        print(f"{name}: {len(image_ids)} images read from {folder}")

    return summarise(data, args.ref, args.boot, args.seed, Path(args.out), f"{args.split}, {len(ids)} images")




def summarise(data, ref, n_boot, seed, out_dir, description):
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_images = len(next(iter(data.values()))[0])
    idx = resample_indices(n_images, n_boot, seed)

    boot = {name: boot_ious(cms, idx) for name, (cms, _) in data.items()}
    err_boot = {name: boot_mean(errors, idx) for name, (_, errors) in data.items()}

    summary = []
    for name, (cms, errors) in data.items():
        point = ious(cms.sum(axis=0))
        for j, cat in enumerate(CATEGORIES):
            lo, hi = interval(boot[name][:, j])
            summary.append({"method": name, "metric": f"IoU {cat}", "estimate": point[j], "ci_low": lo, "ci_high": hi})
        lo, hi = interval(boot[name].mean(axis=1))
        summary.append({"method": name, "metric": "mIoU5", "estimate": point.mean(), "ci_low": lo, "ci_high": hi})
        lo, hi = interval(err_boot[name])
        summary.append({"method": name, "metric": "healthy coverage error (pp)",
                        "estimate": float(np.nanmean(errors)), "ci_low": lo, "ci_high": hi})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "bootstrap_summary.csv", index=False)

    ref_point = ious(data[ref][0].sum(axis=0)).mean()
    diffs = []
    for name in data:
        if name == ref:
            continue
        d = boot[name].mean(axis=1) - boot[ref].mean(axis=1)
        lo, hi = interval(d)
        e = err_boot[name] - err_boot[ref]
        elo, ehi = interval(e)
        diffs.append({"method": name, "reference": ref,
                      "mIoU5_difference": ious(data[name][0].sum(axis=0)).mean() - ref_point,
                      "ci_low": lo, "ci_high": hi,
                      "share_of_resamples_method_better": float((d > 0).mean()),
                      "coverage_error_difference_pp": float(np.nanmean(data[name][1]) - np.nanmean(data[ref][1])),
                      "coverage_ci_low": elo, "coverage_ci_high": ehi})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out_dir / "bootstrap_differences.csv", index=False)

    config = {"description": description, "n_images": n_images, "bootstrap_rounds": n_boot,
              "seed": seed, "interval": "95% percentile", "reference": ref,
              "resampling": "images, with replacement, same draws for every method"}
    (out_dir / "bootstrap_settings.json").write_text(json.dumps(config, indent=4))

    miou = summary[summary["metric"] == "mIoU5"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(miou) + 1.5))
    y = np.arange(len(miou))[::-1]
    ax.errorbar(miou["estimate"], y,
                xerr=[miou["estimate"] - miou["ci_low"], miou["ci_high"] - miou["estimate"]],
                fmt="o", capsize=4)
    ax.set_yticks(y)
    ax.set_yticklabels(miou["method"])
    ax.set_xlabel("mIoU5 with 95% bootstrap interval")
    ax.set_title(f"Bootstrap over images ({description})", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "bootstrap_miou5.png", dpi=140)
    plt.close(fig)

    print("\nmIoU5 and healthy coverage error with 95% intervals:")
    print(summary[summary["metric"].isin(["mIoU5", "healthy coverage error (pp)"])].round(4).to_string(index=False))
    print(f"\nDifference to {ref} (paired, same resampled images):")
    print(diffs.round(4).to_string(index=False))
    print("\nSaved to", out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["validation", "test"])
    parser.add_argument("--pred", action="append", required=True, help='"Method name=folder" (repeat per method)')
    parser.add_argument("--ref", required=True, help="method that the others are compared with")
    parser.add_argument("--out", required=True)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    run_masks(args)


if __name__ == "__main__":
    main()