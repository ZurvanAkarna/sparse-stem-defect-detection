"""Stratified sampling with a fixed 8 × 8 grid of pixels per block."""

import numpy as np

RATES = (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625)
FIELDS = (1, 9, 13, 16, 22, 29, 32, 42, 47, 51)
BLOCK = 8
REPEATS = 5
TRIALS = [(BLOCK, f, r) for f in RATES for r in range(1 if f == 1 else REPEATS)]


def view_id(k, block, f, rep):
    return f"{k}_{block}_{f}_r{rep}"


def observation(a, k, f, rep=0, role=3):
    block = BLOCK
    if f not in RATES or a.shape != (1024, 1024):
        raise ValueError("Unexpected view")
    rng = np.random.default_rng([9125, role, k, rep])
    side = 1024 // block
    n = round(f * block**2)
    rank = rng.random((side, side, block**2)).argsort(-1).argsort(-1)
    rank = rank.reshape(side, side, block, block).transpose(0, 2, 1, 3).reshape(a.shape)
    m = rank < n
    ch = np.array([m & (rank % 4 == j) for j in range(4)])
    assert np.array_equal(ch.sum(0), m) and m.sum() == f * a.size
    return np.where(m, a, 0.0), m, ch
