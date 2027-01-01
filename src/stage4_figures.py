"""Stage 4 report: Figure 1 (example predictions) and Table 3 (failure cases).

Uses the saved validation predictions (masks 0-4) of the three methods:
    RF + prior    outputs/rf_prior/validation/                         (rf_prior_correction.ipynb)
    SLIC + RF     outputs/slic_repro/slic_1000_c20_balanced/validation/ (slic_rf.py --output outputs/slic_repro)
    DeepLabV3+    outputs/deeplab/validation/                          (deeplab_trial.ipynb)

Run from the repository root:
    python src/stage4_figures.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.segmentation import find_boundaries

from manifest import PROJECT_ROOT, CATEGORIES, load_manifest
from preprocess import load_sample
from slic_rf import create_superpixels

PRED = {
    "rf_prior": PROJECT_ROOT / "outputs" / "rf_prior" / "validation",
    "slic": PROJECT_ROOT / "outputs" / "slic_repro" / "slic_1000_c20_balanced" / "validation",
    "deeplab": PROJECT_ROOT / "outputs" / "deeplab" / "validation",
}
OUT = PROJECT_ROOT / "outputs" / "stage4_figures"
EXAMPLES = ["validation_0158", "validation_0147"]                # a large gain and a typical frame
FAILURES = ["validation_0137", "validation_0032", "validation_0087", "validation_0004", "validation_0041"]  # Mera's 5 cases
COL = np.array([(46, 204, 113), (236, 240, 241), (139, 69, 19), (155, 89, 182), (52, 152, 219)], np.uint8)


def colour(mask):
    out = np.zeros(mask.shape + (3,), np.uint8)                 # black = unlabelled
    ok = mask != 255
    out[ok] = COL[mask[ok]]
    return out


def read_pred(method, image_id):
    return cv2.imread(str(PRED[method] / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)


def image_miou(pred, mask):
    ok = mask != 255
    cm = np.bincount(mask[ok].astype(np.int64) * 5 + pred[ok], minlength=25).reshape(5, 5)
    tp = np.diag(cm)
    present = cm.sum(0) + cm.sum(1) > 0                          # categories in the truth or the prediction
    return (tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1))[present].mean()


def figure_examples(val):
    rows = []
    for image_id in EXAMPLES:
        image, mask = load_sample(val.loc[image_id])
        regions = image.copy()
        regions[find_boundaries(create_superpixels(image, 1000, 20), mode="thin")] = (255, 255, 0)   # SLIC borders
        tiles = [regions, colour(mask)] + [colour(read_pred(m, image_id)) for m in ["rf_prior", "slic", "deeplab"]]
        tiles = [cv2.resize(t, (512, 256), interpolation=cv2.INTER_AREA if i == 0 else cv2.INTER_NEAREST)
                 for i, t in enumerate(tiles)]
        gap = np.full((256, 6, 3), 255, np.uint8)
        rows.append(np.hstack([x for t in tiles for x in (t, gap)][:-1]))
    fig = np.vstack([rows[0], np.full((6, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
    cv2.imwrite(str(OUT / "examples_stage4.jpg"), cv2.cvtColor(fig, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def table_failures(val):
    rows = []
    for image_id, r in val.iterrows():
        mask = load_sample(r)[1]
        pred = read_pred("slic", image_id)
        gray = cv2.cvtColor(cv2.resize(cv2.imread(str(PROJECT_ROOT / r["image_path"])), (1024, 512),
                                       interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        ok = mask != 255
        row = {"image_id": image_id, "mIoU": image_miou(pred, mask) * 100, "labelled_%": ok.mean() * 100,
               "brightness": gray.mean(), "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var()}   # Laplacian variance
        for c, name in enumerate(CATEGORIES):
            row[f"{name}_true_%"] = (mask[ok] == c).mean() * 100
            row[f"{name}_pred_%"] = (pred[ok] == c).mean() * 100
        rows.append(row)
    df = pd.DataFrame(rows)
    df["brightness_percentile"] = [(df.brightness < x).mean() * 100 for x in df.brightness]   # % of frames darker
    df["sharpness_percentile"] = [(df.sharpness < x).mean() * 100 for x in df.sharpness]      # % of frames blurrier
    df["rank_worst"] = df.mIoU.rank(method="first").astype(int)
    df.sort_values("mIoU").to_csv(OUT / "per_image_slic.csv", index=False)
    df[df.image_id.isin(FAILURES)].sort_values("mIoU").round(1).to_csv(OUT / "failure_cases.csv", index=False)
    print(df[df.image_id.isin(FAILURES)].sort_values("mIoU")[["image_id", "rank_worst", "mIoU", "labelled_%"]].round(1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_manifest("validation").set_index("image_id", drop=False)
    figure_examples(val)
    table_failures(val)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
