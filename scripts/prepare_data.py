"""Download CoralscapesV2 and export images/masks as PNG."""

import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm.auto import tqdm

REPO = "josauder/coralscapesV2"
CONFIG = "default"
EXPECTED = {"train": 1790, "validation": 170, "test": 473}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def export_split(dataset, split):
    images_dir = PROCESSED_DIR / "images" / split
    masks_dir = PROCESSED_DIR / "masks" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    new, skipped = 0, 0
    for index, sample in enumerate(tqdm(dataset[split], desc=split)):
        name = f"{split}_{index:04d}.png"
        image_path, mask_path = images_dir / name, masks_dir / name
        if image_path.exists() and mask_path.exists():
            skipped += 1
            continue
        sample["image"].convert("RGB").save(image_path, format="PNG")
        sample["label"].save(mask_path, format="PNG")
        new += 1
    print(f"  {split}: {new} exported, {skipped} already present")


def verify_manifest():
    manifest_path = DATA_DIR / "manifest.csv"
    if not manifest_path.exists():
        sys.exit("data/manifest.csv not found. Run git pull first.")
    manifest = pd.read_csv(manifest_path)
    missing = [
        row.image_id
        for row in manifest.itertuples()
        if not (PROJECT_ROOT / row.image_path).exists()
        or not (PROJECT_ROOT / row.mask_path).exists()
    ]
    print(f"\nManifest rows: {len(manifest)}")
    print(f"Excluded rows: {int(manifest['excluded'].sum())}")
    print(f"Missing files: {len(missing)}")
    if missing:
        sys.exit(f"FAILED. First missing: {missing[:5]}")
    print("OK: every manifest path exists.")


def main():
    print("Loading dataset (first run downloads it, several GB)...")
    dataset = load_dataset(REPO, name=CONFIG)

    for split, n in EXPECTED.items():
        if len(dataset[split]) != n:
            sys.exit(f"Unexpected size for {split}: {len(dataset[split])} (expected {n})")

    print("Exporting PNGs to", PROCESSED_DIR)
    for split in EXPECTED:
        export_split(dataset, split)

    verify_manifest()


if __name__ == "__main__":
    main()