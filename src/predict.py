
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("Healthy", "Bleached", "Dead", "Algae-covered", "Non-coral")
# RGB palette used in the Stage 4 report (src/stage4_figures.py).
PALETTE = np.array([(46,204,113), (236,240,241), (139,69,19),
                    (155,89,182), (52,152,219)], dtype=np.uint8)
CONFIG = dict(n_segments=1000, compactness=20, lbp_radius=1, use_lbp=True,
              n_estimators=100, max_depth=20, class_weight="balanced",
              max_per_class=100000, seed=42)
FINAL_CONFIG = ROOT / "configs" / "final.json"
REQUIRED_OUTPUTS = ("mask.png", "overlay.png", "coverage.csv", "labels.png", "prediction_info.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_final_config():
    """Fail closed if the team changes the pre-test frozen settings."""
    with FINAL_CONFIG.open(encoding="utf-8") as f:
        final = json.load(f)
    method = final["methods"]["slic_rf"]
    for key, expected in CONFIG.items():
        # max_per_class is a training-only cap, not repeated in final.json.
        if key != "max_per_class" and method.get(key) != expected:
            raise ValueError(f"Frozen config mismatch for {key}: {method.get(key)!r}")
    if final.get("preprocessing") != {"resize":[1024,512], "gray_world":True, "clahe":True}:
        raise ValueError("Frozen preprocessing does not match the Stage 4 pipeline.")
    if final.get("environment", {}).get("scikit-learn") != "1.7.1":
        raise ValueError("Frozen config must require scikit-learn 1.7.1.")
    return final


def resolve_model(path=None):
    frozen = load_final_config()["methods"]["slic_rf"]
    configured = ROOT / frozen["model"]
    # No implicit fallback to other forests or seeds. An override must be
    # a trusted copy of the exact final model, not a replacement model.
    candidate = Path(path).resolve() if path is not None else configured
    if not candidate.is_file():
        raise FileNotFoundError(f"Frozen model not found: {candidate}. Obtain the team's original "
                                "pre-test model listed in configs/final.json. No training is performed.")
    if path is not None and configured.is_file() and sha256(candidate) != sha256(configured):
        raise ValueError("Explicit model does not match the configured frozen model bytes.")
    return candidate


def validate_model(model):
    from sklearn.ensemble import RandomForestClassifier
    if not isinstance(model, RandomForestClassifier):
        raise ValueError("Expected a fitted scikit-learn RandomForestClassifier.")
    if getattr(model, "n_features_in_", None) != 22:
        raise ValueError("Expected 22 region features (12 colour features + 10 LBP bins).")
    if not np.array_equal(getattr(model, "classes_", []), np.arange(5)):
        raise ValueError("Model must predict class IDs 0–4 in ReefVision category order.")
    expected = {"n_estimators":100, "max_depth":20, "class_weight":"balanced", "random_state":42}
    actual = model.get_params()
    for k, v in expected.items():
        if actual[k] != v:
            raise ValueError(f"Frozen model mismatch for {k}: expected {v}, got {actual[k]}")
    if len(getattr(model, "estimators_", [])) != 100:
        raise ValueError("Model is not a fitted 100-tree forest.")
    return model


def load_frozen_model(path=None):
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning
    path = resolve_model(path)
    if sklearn.__version__ != "1.7.1":
        raise RuntimeError(f"Stage 4 uses scikit-learn 1.7.1; found {sklearn.__version__}. "
                           "Use the team's pinned environment.")
    # Joblib uses pickle. ONLY load an artifact supplied by your trusted team.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        obj = joblib.load(path)
    return validate_model(obj), path


def coverage_rows(labels):
    labels = np.asarray(labels)
    if labels.ndim != 2 or not labels.size or not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, np.arange(5)).all():
        raise ValueError("Expected nonempty 2-D integer prediction mask with IDs 0–4.")
    counts = np.bincount(labels.ravel().astype(np.int64), minlength=5)
    return [(i, name, int(n), float(n * 100.0 / labels.size))
            for i, (name, n) in enumerate(zip(CATEGORIES, counts))]


def render_outputs(labels, original_rgb):
    rows = coverage_rows(labels)
    if original_rgb.shape != (*labels.shape, 3) or original_rgb.dtype != np.uint8:
        raise ValueError("RGB image must align with the mask and be uint8.")
    coloured = PALETTE[labels]
    overlay = np.rint(original_rgb.astype(np.float32) * 0.55 +
                      coloured.astype(np.float32) * 0.45).astype(np.uint8)
    return coloured, overlay, rows


def save_outputs(labels, original_rgb, out_dir, info):
    from PIL import Image
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}. Choose a fresh directory.")
    coloured, overlay, rows = render_outputs(labels, original_rgb)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(coloured).save(out_dir / "mask.png")
    Image.fromarray(overlay).save(out_dir / "overlay.png")
    Image.fromarray(labels.astype(np.uint8)).save(out_dir / "labels.png")
    with (out_dir / "coverage.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "category", "pixel_count", "coverage_percent"])
        writer.writerows((i, name, count, f"{pct:.8f}") for i, name, count, pct in rows)
    (out_dir / "prediction_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return rows


def predict_one(image_path, out_dir, model, model_path, model_digest=None):
    import cv2
    from manifest import CATEGORIES as PROJECT_CATEGORIES
    from preprocess import load_image, resize_image, preprocess
    from slic_rf import predict_mask
    if tuple(PROJECT_CATEGORIES) != CATEGORIES:
        raise ValueError("Project category mapping changed.")
    image_path = Path(image_path)
    original = resize_image(load_image(image_path))
    prepared = preprocess(original)
    labels = predict_mask(model, prepared, n_segments=CONFIG["n_segments"],
                          compactness=CONFIG["compactness"], lbp_radius=CONFIG["lbp_radius"],
                          use_lbp=CONFIG["use_lbp"])
    if labels.shape != (512, 1024):
        raise ValueError(f"Unexpected prediction shape: {labels.shape}")
    info = {
        "method": "slic_rf", "configuration": CONFIG,
        "final_config_sha256": sha256(FINAL_CONFIG),
        "frozen_on": load_final_config()["frozen_on"],
        "input_file": image_path.name, "input_sha256": sha256(image_path),
        "model_file": Path(model_path).name,
        "model_sha256": model_digest or sha256(model_path),
        "image_width": 1024, "image_height": 512,
        "coverage_denominator": "all 524288 predicted image pixels; no ground-truth mask required",
        "palette_rgb": dict(zip(CATEGORIES, PALETTE.tolist())),
        "overlay_alpha_mask": 0.45,
        "versions": {**{n: metadata.version(n) for n in ("numpy","scikit-learn","scikit-image","joblib")}, "opencv": cv2.__version__},
    }
    return save_outputs(labels, original, out_dir, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Trusted copy of the exact frozen forest; default path in configs/final.json")
    args = parser.parse_args()
    try:
        if not args.image.is_file():
            raise FileNotFoundError(f"Input image not found: {args.image}")
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f"Choose an empty output directory: {args.output}")
        model, path = load_frozen_model(args.model)
        rows = predict_one(args.image, args.output, model, path)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"ReefVision: {exc}", file=sys.stderr)
        return 1
    print("Predicted coverage (all image pixels):")
    for _, name, _, pct in rows:
        print(f"  {name}: {pct:.2f}%")
    print(f"Saved outputs: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
