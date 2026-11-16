import numpy as np
from PIL import Image
from .data import DATA_DIR


def color_hist(rel_path, bins=8):
    """Per-channel color histogram, normalized to fraction of pixels. Length = 3 * bins."""
    a = np.asarray(Image.open(DATA_DIR / rel_path).convert("RGB"))
    h = [np.histogram(a[..., ch], bins=bins, range=(0, 256))[0] for ch in range(3)]
    return np.concatenate(h) / (a.shape[0] * a.shape[1])


def histogram_features(paths, bins=8):
    return np.stack([color_hist(p, bins) for p in paths])
