"""Lee-Mykland style jump detection with bipower variation local volatility.

BPV is robust to jump contamination in the rolling window: for Gaussian returns
E[|r_i * r_{i+1}|] = (2/pi) * sigma_step^2, so sigma_step = sqrt((pi/2) * mean(|r_i r_{i+1}|)).
"""
import numpy as np


def lee_mykland_jumps(price, window=30, threshold=3.5):
    """price is cumulative log-return; per-step return = np.diff(price)."""
    ret = np.diff(price)
    n = len(ret)
    jumps = np.zeros(n, dtype=int)

    for i in range(window, n):
        local = ret[i - window:i]
        if len(local) < 2:
            continue
        bpv = np.mean(np.abs(local[:-1] * local[1:]))
        sigma = np.sqrt((np.pi / 2.0) * bpv)
        if sigma > 0 and abs(ret[i]) > threshold * sigma:
            jumps[i] = 1

    return jumps