"""Lee-Mykland jump detection on a cumulative log-price path.

price is cumulative log-return (S[0] ~ 0, S[i] = S[i-1] + dS).
So per-step log-return is np.diff(price), NOT np.diff(np.log(price)).
"""
import numpy as np


def lee_mykland_jumps(price, window=50, threshold=4.0):
    ret = np.diff(price)
    n = len(ret)
    jumps = np.zeros(n, dtype=int)

    for i in range(window, n):
        local = ret[i - window:i]
        sigma = 1.4826 * np.median(np.abs(local))
        if sigma > 0 and abs(ret[i]) > threshold * sigma:
            jumps[i] = 1

    return jumps