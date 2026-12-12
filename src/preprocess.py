"""Shared preprocessing: loading, resizing, colour correction, CLAHE."""
import cv2
import numpy as np

from .manifest import PROJECT_ROOT, mask_to_categories, load_manifest

import matplotlib.pyplot as plt

TARGET_SIZE = (1024, 512)  # (width, height), half of the original 2048x1024

#Read an image file
def load_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# Read a mask file
def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return mask


def resize_image(image, size=TARGET_SIZE):
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


# Resize a mask with nearest-neighbour
def resize_mask(mask, size=TARGET_SIZE):
    return cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)


def gray_world(image, max_gain=None):
    img = image.astype(np.float32)
    channel_means = img.reshape(-1, 3).mean(axis=0)
    gray_mean = channel_means.mean()
    gains = gray_mean / np.maximum(channel_means, 1e-6)
    if max_gain is not None:
        gains = np.clip(gains, 1.0 / max_gain, max_gain)
    return np.clip(img * gains, 0, 255).astype(np.uint8)

def to_lab(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2LAB)


def to_hsv(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


def apply_clahe(image, clip_limit=2.0, tile_grid=(8, 8)):
    lab = to_lab(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(image, color_correct=True, clahe=True):
    if color_correct:
        image = gray_world(image, max_gain=1.5)
    if clahe:
        image = apply_clahe(image)
    return image



def load_sample(row, color_correct=True, clahe=True):
    image = resize_image(load_image(PROJECT_ROOT / row["image_path"]))
    mask = resize_mask(load_mask(PROJECT_ROOT / row["mask_path"]))
    image = preprocess(image, color_correct=color_correct, clahe=clahe)
    return image, mask_to_categories(mask)

# Quick test :)
if __name__ == "__main__":
    row = load_manifest("validation").iloc[0]
    raw_img = load_image(PROJECT_ROOT / row["image_path"])
    raw_mask = load_mask(PROJECT_ROOT / row["mask_path"])

    small_img = resize_image(raw_img)
    small_mask = resize_mask(raw_mask)

    assert small_img.shape == (512, 1024, 3), small_img.shape
    assert small_mask.shape == (512, 1024), small_mask.shape
    assert set(np.unique(small_mask)) <= set(np.unique(raw_mask)), "new label IDs appeared"

    image, cats = load_sample(row)
    assert image.dtype == np.uint8 and cats.dtype == np.uint8
    print("shapes OK:", image.shape, cats.shape)
    print("category values present:", np.unique(cats))

    out_dir = PROJECT_ROOT / "outputs" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 4, figsize=(22, 4))
    ax[0].imshow(small_img);                                   ax[0].set_title("Resized")
    ax[1].imshow(gray_world(small_img));                       ax[1].set_title("+ gray-world")
    ax[2].imshow(image);                                       ax[2].set_title("+ gray-world + CLAHE")
    ax[3].imshow(np.where(cats == 255, np.nan, cats), cmap="viridis", vmin=0, vmax=4)
    ax[3].set_title("Categories (blank = unlabeled)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "preprocess_check.png", dpi=120)
    print("saved", out_dir / "preprocess_check.png")