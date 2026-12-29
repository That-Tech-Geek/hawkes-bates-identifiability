"""Lee-Mykland style jump detection on a price path."""
import numpy as np


def lee_mykland_jumps(price, window=20, threshold=4.0):
    ret   = np.diff(np.log(np.maximum(price, 1e-12)))
    n     = len(ret)
    jumps = np.zeros(n, dtype=int)

    for i in range(window, n):
        sigma = np.sqrt(np.mean(ret[i - window:i] ** 2))
        if sigma > 0 and abs(ret[i]) > threshold * sigma:
            jumps[i] = 1

    return jumps