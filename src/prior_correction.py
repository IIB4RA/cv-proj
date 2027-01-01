"""Stage 3 alpha=0.5 correction using the current seed's RF sample counts."""
import numpy as np

def prior_weights(train_counts, real_counts, alpha=0.5):
    train = np.asarray(train_counts, dtype=float)
    real = np.asarray(real_counts, dtype=float)
    if train.shape != (5,) or real.shape != (5,) or not np.all(train > 0) or not np.all(real > 0):
        raise ValueError("Expected five positive training-class counts for both priors")
    return ((real / real.sum()) / (train / train.sum())) ** alpha

def predict_prior(model, image, weights):
    from random_forest import extract_features
    if list(model.classes_) != [0, 1, 2, 3, 4]:
        raise ValueError("Unexpected forest class order")
    X = extract_features(image, lbp_radius=1)
    return (model.predict_proba(X.reshape(-1, 7)) * weights).argmax(1).reshape(image.shape[:2]).astype(np.uint8)
