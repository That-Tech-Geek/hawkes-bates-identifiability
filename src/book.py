"""L2 vs L3 order book construction and OFI series."""
import numpy as np


def build_book(events, mode="L2", dt=1.0 / 390.0, T=0.5,
               base_price=22000.0, tick_size=0.05):
    """Aggregate event stream into per-dt OFI buckets.

    L2: only net best-level changes count (lossy).
    L3: full order-level attribution (finer).
    """
    n   = int(T / dt)
    ofi = np.zeros(n)

    if n == 0 or len(events) == 0:
        return ofi, np.arange(n) * dt

    for (te, ch) in events:
        i = int(te / dt)
        if i < 0 or i >= n:
            continue

        if mode == "L2":
            if   ch == 0: ofi[i] += 1.0
            elif ch == 2: ofi[i] -= 1.0
            elif ch == 1: ofi[i] += 0.5
            elif ch == 3: ofi[i] -= 0.5
        else:
            if   ch == 0: ofi[i] += 1.0
            elif ch == 1: ofi[i] += 0.75
            elif ch == 2: ofi[i] -= 1.0
            elif ch == 3: ofi[i] -= 0.75

    return ofi, np.arange(n) * dt