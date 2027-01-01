"""Shared fixed validation protocol; no test access."""
import numpy as np

SEEDS = (0, 42, 123)
CONFIGS = {
    "random_forest": dict(n_estimators=50, max_depth=12, lbp_radius=1, max_per_image=500, max_per_class=100000),
    "rf_prior": dict(n_estimators=50, max_depth=12, lbp_radius=1, max_per_image=500, max_per_class=100000, alpha=0.5),
    "kmeans": dict(k=96, sampling="balanced", vote="majority", morph_kernel=5, batch_size=8192, n_init=5),
    "slic_rf": dict(n_segments=1000, compactness=20, n_estimators=100, max_depth=20, lbp_radius=1, max_per_class=100000, class_weight="balanced", use_lbp=True),
}
TIMING_PROTOCOL = "local_png_read_resize_preprocess_features_predict; excludes_GT_metrics_write; all_170_validation_images"

def metrics_for_image(ref, pred):
    if ref.shape != pred.shape or not np.isin(pred, range(5)).all():
        raise ValueError("Invalid prediction mask")
    valid = ref != 255
    if not np.isin(ref[valid], range(5)).all():
        raise ValueError("Invalid ground truth")
    y, p = ref[valid].astype(np.int64), pred[valid].astype(np.int64)
    cm = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    error = abs((y == 0).mean() - (p == 0).mean()) * 100 if y.size else np.nan
    return cm, error

def summarize(cm, errors, times):
    tp = np.diag(cm).astype(float)
    total = cm.sum(0) + cm.sum(1)
    iou = np.divide(tp, total-tp, out=np.zeros(5), where=total>tp)
    dice = np.divide(2*tp, total, out=np.zeros(5), where=total>0)
    errors = np.asarray(errors)
    valid = errors[np.isfinite(errors)]
    if not len(valid):
        raise ValueError("No labelled validation images")
    return dict(mIoU5=float(iou.mean()), Mean_Dice=float(dice.mean()),
                healthy_coverage_error_pp=float(valid.mean()),
                healthy_within_5pp_percent=float((valid<5).mean()*100),
                seconds_per_image=float(np.mean(times)), total_valid_pixels=int(cm.sum())), iou, dice

def capped_sample(X, y, seed, limit=100000):
    rng = np.random.default_rng(seed)
    selected = []
    for c in range(5):
        ix = np.flatnonzero(y == c)
        if not len(ix):
            raise ValueError(f"Missing class {c}")
        selected.append(rng.choice(ix,min(limit,len(ix)),replace=False))
    ix = np.concatenate(selected)
    rng.shuffle(ix)
    return X[ix], y[ix]
