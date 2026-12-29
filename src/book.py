"""L2 vs L3 order-flow imbalance (exponentially weighted cumulative).

L2: only market orders observed (limit orders hidden -> granularity loss)
L3: full order-level attribution including limit orders (partial weight)
"""
import numpy as np


def build_book(events, mode="L2", dt=1.0 / 390.0, T=1.0, beta=None):
    n = int(T / dt)
    grid = np.arange(n) * dt
    ofi = np.zeros(n)

    if beta is None:
        beta = np.array([17.5, 17.5, 17.5, 17.5])
    else:
        beta = np.asarray(beta, dtype=float)

    if n == 0 or len(events) == 0:
        return ofi, grid

    for (te, ch) in events:
        if mode == "L2":
            if ch == 0:   sign = 1.0
            elif ch == 2: sign = -1.0
            else: continue
        else:  # L3
            if   ch == 0: sign = 1.0
            elif ch == 1: sign = 0.75
            elif ch == 2: sign = -1.0
            elif ch == 3: sign = -0.75
            else: continue

        beta_ch = beta[ch] if ch < len(beta) else beta.mean()
        diff = grid - te
        valid = diff > 0
        contrib = np.where(valid, sign * np.exp(-beta_ch * np.maximum(diff, 0)), 0.0)
        ofi += contrib

    return ofi, grid