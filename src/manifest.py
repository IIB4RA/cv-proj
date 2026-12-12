"""Manifest loading and 95-class -> 5-category label mapping"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

CATEGORIES = ["Healthy", "Bleached", "Dead", "Algae-covered", "Non-coral"]
IGNORE_INDEX = 255  # unlabeled pixels (original ID 0)


# Return the manifest as a DataFrame with excluded rows removed and optionally filter by split
def load_manifest(split=None):
    df = pd.read_csv(DATA_DIR / "manifest.csv")
    df = df[~df["excluded"]]
    if split is not None:
        df = df[df["split"] == split]
    return df.reset_index(drop=True)

# 256-entry lookup table: original mask ID -> category index (0-4) or 255
def build_label_lut():
    with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as f:
        mapping = json.load(f)

    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)  # ID 0 and unknown IDs -> ignore
    for class_id, info in mapping.items():
        lut[int(class_id)] = CATEGORIES.index(info["Health_category"])
    return lut


LUT = build_label_lut()

# Convert IDs 0-95 to category indices 0-4 (255 = ignore)
def mask_to_categories(mask):
    return LUT[mask]


# Quick check :)
if __name__ == "__main__":
    for s in ["train", "validation", "test"]:
        print(s, len(load_manifest(s)))

    print("ID 0  (void) ->", LUT[0])
    print("ID 2  (acropora alive) ->", CATEGORIES[LUT[2]])
    print("ID 3  (acropora bleached) ->", CATEGORIES[LUT[3]])
    print("ID 51 (millepora)  ->", CATEGORIES[LUT[51]])
    print("ID 5  (algae covered brain coral) ->", CATEGORIES[LUT[5]])
    print("ID 14 (background) ->", CATEGORIES[LUT[14]])