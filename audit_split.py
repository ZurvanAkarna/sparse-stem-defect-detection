"""Screen for translated overlap using images alone. Never runs inside inference."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import fft, ndimage

from inputs import ROOT, TRAIN, VALID, image
from sampling import FIELDS

DEVELOPMENT = (
    24,
    25,
    33,
    41,
    45,
    50,
    57,
    66,
    67,
    69,
    71,
    84,
    85,
    95,
    99,
    36,
    23,
    103,
    38,
    104,
    62,
    20,
    70,
    94,
    74,
    43,
    54,
)


def fingerprint(a):
    # Remove the dominant periodic peaks before comparing structural detail.
    a = a.astype("float32").reshape(256, 4, 256, 4).mean((1, 3))
    spectrum = fft.rfft2(a - ndimage.gaussian_filter(a, 6))
    scale = np.abs(spectrum)
    spectrum /= np.maximum(scale / np.percentile(scale, 97), 1)
    return spectrum / np.linalg.norm(fft.irfft2(spectrum))


def screen(fields):
    codes = {k: fingerprint(image(k)) for k in TRAIN + VALID + DEVELOPMENT + fields}
    rows = []
    for i, j in combinations(codes, 2):
        if j in fields or (j in VALID and i in TRAIN):
            peak = fft.irfft2(codes[i] * codes[j].conj()).max()
            rows.append((i, j, peak))
    return pd.DataFrame(rows, columns=["first", "second", "peak"]).sort_values(
        "peak", ascending=False
    )


if __name__ == "__main__":
    report = screen(FIELDS)
    report.to_csv(ROOT / "overlap.csv", index=False)
    print(report.head(12))
