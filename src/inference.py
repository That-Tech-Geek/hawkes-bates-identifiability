"""Paired percentile bootstrap, sign-flip, Holm (machinery from 7741558)."""
import numpy as np


def paired_percentile_bootstrap(diffs, n_boot=1000, seed=0):
    rng   = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=float)
    n     = len(diffs)
    if n == 0:
        return (0.0, 0.0), 0.0

    boots = np.array([
        np.mean(rng.choice(diffs, size=n, replace=True))
        for _ in range(n_boot)
    ])
    ci = np.percentile(boots, [2.5, 97.5])
    return (float(ci[0]), float(ci[1])), float(np.mean(boots))


def sign_flip_test(diffs, n_boot=1000, seed=0):
    rng   = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=float)
    n     = len(diffs)
    if n == 0:
        return 1.0

    obs   = np.mean(diffs)
    boots = np.array([
        np.mean(diffs * rng.choice([-1, 1], size=n))
        for _ in range(n_boot)
    ])
    return float(np.mean(np.abs(boots) >= abs(obs)))


def holm(pvals):
    pvals    = np.asarray(pvals, dtype=float)
    n        = len(pvals)
    order    = np.argsort(pvals)
    adjusted = np.zeros(n)
    running  = 0.0

    for i, idx in enumerate(order):
        val     = min(1.0, pvals[idx] * (n - i))
        running = max(running, val)
        adjusted[idx] = running

    return adjusted