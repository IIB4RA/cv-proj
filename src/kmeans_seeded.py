"""Fixed Stage 3 K-Means configuration, without repeating tuning."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from preprocess import to_lab
from kmeans_predict import clean

def sample_balanced(image, mask, rng):
    lab = to_lab(image).reshape(-1, 3)
    ref = mask.ravel()
    # Preserve the original notebook's RNG sequence: random draw preceded balanced draw.
    valid = np.flatnonzero(ref != 255)
    rng.choice(valid, min(1500, len(valid)), replace=False)
    ids = np.concatenate([rng.choice(ix, min(300, len(ix)), replace=False)
                          for c in range(5) for ix in [np.flatnonzero(ref == c)]])
    return lab[ids], ref[ids]

def fit_kmeans(X, y, seed):
    km = MiniBatchKMeans(n_clusters=96, random_state=seed, batch_size=8192, n_init=5)
    km.fit(X.astype(np.float32))
    counts = np.zeros((96, 5), dtype=np.int64)
    np.add.at(counts, (km.labels_, y), 1)
    return km, (counts.argmax(1) + 1).astype(np.uint8)

def predict_kmeans(bundle, image):
    km, cmap = bundle
    lab = to_lab(image)
    ids = km.predict(lab.reshape(-1, 3).astype(np.float32)).reshape(lab.shape[:2])
    return clean(cmap[ids], 5) - 1
