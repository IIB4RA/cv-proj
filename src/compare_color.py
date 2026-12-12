"""Visual comparison of colour-correction settings: python -m src.compare_color"""
import matplotlib.pyplot as plt

from manifest import load_manifest
from preprocess import PROJECT_ROOT, load_image, resize_image, gray_world, apply_clahe

INDICES = [0, 40, 80, 120]
VARIANTS = [
    ("Resized", lambda im: im),
    ("gray-world (no cap)", lambda im: gray_world(im)),
    ("cap 2.0", lambda im: gray_world(im, max_gain=2.0)),
    ("cap 1.5", lambda im: gray_world(im, max_gain=1.5)),
    ("cap 1.5 + CLAHE", lambda im: apply_clahe(gray_world(im, max_gain=1.5))),
]

val = load_manifest("validation")
fig, axes = plt.subplots(len(INDICES), len(VARIANTS), figsize=(4.2 * len(VARIANTS), 2.6 * len(INDICES)))
for r, idx in enumerate(INDICES):
    img = resize_image(load_image(PROJECT_ROOT / val.iloc[idx]["image_path"]))
    for c, (name, fn) in enumerate(VARIANTS):
        axes[r, c].imshow(fn(img))
        axes[r, c].axis("off")
        if r == 0:
            axes[r, c].set_title(name)

out = PROJECT_ROOT / "outputs" / "plots" / "color_compare.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out, dpi=100)
print("saved", out)