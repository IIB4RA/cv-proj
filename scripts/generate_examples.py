"""Copy five real validation images and generate outputs with the SAME frozen model."""
from __future__ import annotations
import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import load_frozen_model, predict_one, sha256

DEFAULT_IDS = ("validation_0000", "validation_0042", "validation_0084",
               "validation_0126", "validation_0169")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--examples", type=Path, default=ROOT / "examples")
    parser.add_argument("--images", nargs=5, type=Path,
                        help="Optional 5 original, authorized images (not screenshots/montages).")
    args = parser.parse_args()
    root = args.examples.resolve()
    if args.images:
        paths = args.images
    else:
        from manifest import load_manifest
        rows = load_manifest("validation").set_index("image_id")
        paths = [ROOT / rows.loc[i, "image_path"] for i in DEFAULT_IDS]
    if any(not p.is_file() for p in paths):
        missing = [str(p) for p in paths if not p.is_file()]
        parser.error("Missing original images. Provide --images with 5 paths, or use the team's existing data/processed validation images: " + ", ".join(missing))
    if len({p.stem for p in paths}) != 5:
        parser.error("Five unique image stems are required.")
    if len({sha256(p) for p in paths}) != 5:
        parser.error("Five distinct images are required.")
    targets = [root / "input", root / "expected"]
    if (root / "manifest.csv").exists() or any(d.exists() and any(p.name != ".gitkeep" for p in d.iterdir()) for d in targets):
        parser.error("Existing examples detected; choose a fresh --examples directory to avoid overwriting evidence.")
    model, model_path = load_frozen_model(args.model)
    digest = sha256(model_path)
    root.mkdir(parents=True, exist_ok=True)
    # Stage all five cases so an inference failure cannot publish partial expected examples.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=root) as tmp:
        tmp = Path(tmp)
        (tmp / "input").mkdir()
        (tmp / "expected").mkdir()
        records = []
        for path in paths:
            dst = tmp / "input" / path.name
            shutil.copy2(path, dst)
            predict_one(dst, tmp / "expected" / path.stem, model, model_path, digest)
            records.append((path.name, path.stem, sha256(dst), digest,
                            "CoralscapesV2 validation" if not args.images else "user-supplied original image"))
            print(f"Generated {path.name}")
        with (tmp / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["input_file","expected_dir","input_sha256","model_sha256","source"])
            w.writerows(records)
        for d in targets:
            if d.exists():
                (d / ".gitkeep").unlink(missing_ok=True)
                d.rmdir()
            (tmp / d.name).rename(d)
        (tmp / "manifest.csv").rename(root / "manifest.csv")
    print(f"Five actual examples generated in {root}")


if __name__ == "__main__":
    main()
