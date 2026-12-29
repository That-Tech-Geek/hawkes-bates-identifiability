"""Lee-Mykland style jump detection with robust MAD local volatility."""
import numpy as np


def lee_mykland_jumps(price, window=50, threshold=4.0):
    ret = np.diff(np.log(np.maximum(price, 1e-12)))
    n = len(ret)
    jumps = np.zeros(n, dtype=int)

    for i in range(window, n):
        local = ret[i - window:i]
        sigma = 1.4826 * np.median(np.abs(local))
        if sigma > 0 and abs(ret[i]) > threshold * sigma:
            jumps[i] = 1

    return jumps