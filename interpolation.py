"""Gaussian normalized convolution using measured values only."""

import numpy as np
from scipy import ndimage as nd


def interpolate(obs, mask, f):
    s = 0.5 / np.sqrt(f)
    num = nd.gaussian_filter(np.where(mask, obs, 0.0), s)
    den = nd.gaussian_filter(mask.astype(float), s)
    return num / np.maximum(den, 1e-6)
