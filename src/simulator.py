"""One scenario cell: Hawkes -> book -> Bates -> jump detect -> kappa_hat."""
import numpy as np

from .hawkes      import HawkesProcess
from .book        import build_book
from .bates       import bates_price_path
from .jump_detect import lee_mykland_jumps


def _make_hawkes(alpha_ratio):
    K    = 4
    mu   = np.array([5.0, 10.0, 5.0, 10.0])
    beta = np.array([20.0, 15.0, 20.0, 15.0])
    alpha = np.zeros((K, K))

    alpha[0, 0] = alpha_ratio * beta[0] * 0.50
    alpha[0, 1] = alpha_ratio * beta[0] * 0.30
    alpha[1, 0] = alpha_ratio * beta[1] * 0.20
    alpha[1, 1] = alpha_ratio * beta[1] * 0.50
    alpha[2, 2] = alpha_ratio * beta[2] * 0.50
    alpha[2, 3] = alpha_ratio * beta[2] * 0.30
    alpha[3, 2] = alpha_ratio * beta[3] * 0.20
    alpha[3, 3] = alpha_ratio * beta[3] * 0.50

    alpha[0, 2] = -alpha_ratio * beta[0] * 0.20
    alpha[1, 3] = -alpha_ratio * beta[1] * 0.20
    alpha[2, 0] = -alpha_ratio * beta[2] * 0.20
    alpha[3, 1] = -alpha_ratio * beta[3] * 0.20

    hp = HawkesProcess(mu, alpha, beta)
    sr = hp.spectral_radius()
    if sr >= 1.0:
        alpha *= 0.95 / sr
        hp = HawkesProcess(mu, alpha, beta)

    return hp


def _excitation_path(events, hp, dt, T):
    n = int(T / dt)
    if n == 0:
        return np.zeros(1)
    if len(events) == 0:
        return np.zeros(n)

    grid  = np.arange(n) * dt
    ev_t  = np.array([e[0] for e in events])
    ev_c  = np.array([e[1] for e in events])
    exc   = np.full(n, hp.mu.sum())

    for k in range(hp.K):
        for ch in range(hp.K):
            coef = hp.alpha[k, ch]
            if coef == 0:
                continue
            mask = ev_c == ch
            if not mask.any():
                continue
            te     = ev_t[mask]
            diff   = grid[:, None] - te[None, :]
            valid  = diff > 0
            contrib = np.where(
                valid,
                coef * np.exp(-hp.beta[k] * np.maximum(diff, 0)),
                0.0,
            )
            exc += contrib.sum(axis=1)

    return (exc - exc.mean()) / (exc.std() + 1e-12)


def run_cell(kappa, alpha_ratio, granularity, seed, T=0.5, dt=1.0 / 390.0):
    hp     = _make_hawkes(alpha_ratio)
    events = hp.simulate(T, seed=seed, max_events=2000)
    ofi, _ = build_book(events, mode=granularity, dt=dt, T=T)
    exc    = _excitation_path(events, hp, dt, T)

    price, _vol, true_jumps = bates_price_path(
        exc, kappa=kappa, dt=dt, T=T, seed=seed + 7777
    )
    detected = lee_mykland_jumps(price, window=20, threshold=4.0)

    n = min(len(ofi), len(detected))
    X = ofi[:n]
    Y = detected[:n]

    if n > 2 and X.std() > 1e-12:
        Xs = (X - X.mean()) / X.std()
        b  = float(np.cov(Xs, Y)[0, 1] / (np.var(Xs) + 1e-12))
    else:
        b = 0.0

    kappa_hat = b * 0.1

    return {
        "kappa":             float(kappa),
        "kappa_hat":         kappa_hat,
        "alpha_ratio":       float(alpha_ratio),
        "granularity":       granularity,
        "seed":              int(seed),
        "n_events":          int(len(events)),
        "n_jumps_true":      int(true_jumps.sum()),
        "n_jumps_detected":  int(detected.sum()),
        "ofi_mean":          float(ofi.mean()) if len(ofi) else 0.0,
        "price_final":       float(price[-1]) if len(price) else 0.0,
    }