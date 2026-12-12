"""Save a grid of example images next to their 5-category masks."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from manifest import PROJECT_ROOT, CATEGORIES, IGNORE_INDEX, load_manifest
from preprocess import load_image, resize_image, load_sample

COLORS = np.array(
    [(46, 204, 113), (236, 240, 241), (139, 69, 19), (155, 89, 182), (52, 152, 219)],
    dtype=np.uint8,
)


def colorize(categories):
    out = np.zeros((*categories.shape, 3), dtype=np.uint8)
    valid = categories != IGNORE_INDEX
    out[valid] = COLORS[categories[valid]]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load_manifest(args.split)
    rows = rows.sample(min(args.n, len(rows)), random_state=args.seed)

    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 2.7 * len(rows)), squeeze=False)
    for r, (_, row) in enumerate(rows.iterrows()):
        original = resize_image(load_image(PROJECT_ROOT / row["image_path"]))
        processed, categories = load_sample(row)
        panels = [(original, "Original (resized)"),
                  (processed, "Preprocessed"),
                  (colorize(categories), "Category mask")]
        for c, (img, title) in enumerate(panels):
            axes[r, c].imshow(img)
            axes[r, c].axis("off")
            axes[r, c].set_title(f"{row['image_id']}: {title}" if c == 0 else title, fontsize=9)

    fig.legend(
        [Patch(color=COLORS[i] / 255) for i in range(len(CATEGORIES))],
        CATEGORIES, loc="lower center", ncol=len(CATEGORIES), frameon=False,
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))

    out = PROJECT_ROOT / "outputs" / "plots" / f"samples_{args.split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
