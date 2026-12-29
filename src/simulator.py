"""One scenario cell: Hawkes -> book -> Bates -> jump detect -> Poisson MLE."""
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
    """Directional standardized Hawkes excitation on the dt grid.

    Buy events push excitation up, sell events push it down,
    exponentially weighted by hp.beta.
    """
    n = int(T / dt)
    if n == 0:
        return np.zeros(1)
    if len(events) == 0:
        return np.zeros(n)

    grid = np.arange(n) * dt
    beta_avg = float(hp.beta.mean())
    exc = np.zeros(n)

    for (te, ch) in events:
        sign = 1.0 if ch in (0, 1) else -1.0
        diff = grid - te
        valid = diff > 0
        contrib = np.where(valid, sign * np.exp(-beta_avg * np.maximum(diff, 0)), 0.0)
        exc += contrib

    return (exc - exc.mean()) / (exc.std() + 1e-12)


def _poisson_mle(x, y, dt, kappa_grid=None):
    """Poisson MLE for y_t ~ Poisson(lambda0 * exp(kappa * x_t) * dt).

    Profile-likelihood CI on kappa.
    Returns (kappa_hat, lambda0_hat, ci_low, ci_high).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_events = float(y.sum())

    if n_events < 1.0 or x.std() < 1e-12:
        return 0.0, 0.0, -1.0, 1.0

    if kappa_grid is None:
        kappa_grid = np.linspace(-2.0, 3.0, 201)

    x = (x - x.mean()) / (x.std() + 1e-12)

    nlls = np.empty_like(kappa_grid)
    for i, k in enumerate(kappa_grid):
        w = np.exp(k * x)
        w_sum = w.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            nlls[i] = np.inf
            continue
        lam0 = n_events / (dt * w_sum)
        lam_t = lam0 * w * dt
        with np.errstate(divide="ignore", invalid="ignore"):
            log_lam = np.where(y > 0, np.log(np.maximum(lam_t, 1e-12)), 0.0)
        nll = -np.sum(y * log_lam - lam_t)
        nlls[i] = nll

    if not np.isfinite(nlls).any():
        return 0.0, 0.0, -1.0, 1.0

    best_i = int(np.argmin(nlls))
    kappa_hat = float(kappa_grid[best_i])
    nll_min = float(nlls[best_i])

    w = np.exp(kappa_hat * x)
    lambda0_hat = n_events / (dt * w.sum())

    in_ci = (2.0 * (nlls - nll_min)) < 3.841459
    if in_ci.any():
        idxs = np.where(in_ci)[0]
        ci_low = float(kappa_grid[idxs[0]])
        ci_high = float(kappa_grid[idxs[-1]])
    else:
        ci_low = kappa_hat
        ci_high = kappa_hat

    return kappa_hat, float(lambda0_hat), ci_low, ci_high


def run_cell(kappa, alpha_ratio, granularity, seed, T=1.0, dt=1.0 / 390.0):
    hp     = _make_hawkes(alpha_ratio)
    events = hp.simulate(T, seed=seed, max_events=4000)
    ofi, _ = build_book(events, mode=granularity, dt=dt, T=T)
    exc    = _excitation_path(events, hp, dt, T)

    price, _vol, true_jumps = bates_price_path(
        exc, kappa=kappa, dt=dt, T=T, seed=seed + 7777
    )
    detected = lee_mykland_jumps(price, window=20, threshold=3.0)

    n = min(len(ofi), len(detected))
    if n < 3:
        return {
            "kappa":             float(kappa),
            "kappa_hat":         0.0,
            "lambda0_hat":       0.0,
            "ci_low":            -1.0,
            "ci_high":           1.0,
            "covers":            1.0,
            "fp_at_zero":        0.0,
            "alpha_ratio":       float(alpha_ratio),
            "granularity":       granularity,
            "seed":              int(seed),
            "n_events":          int(len(events)),
            "n_jumps_true":      int(true_jumps.sum()),
            "n_jumps_detected":  int(detected.sum()),
            "ofi_mean":          float(ofi.mean()) if len(ofi) else 0.0,
            "price_final":       float(price[-1]) if len(price) else 0.0,
        }

    # Lagged OFI -> next-step jump indicator
    x = ofi[:n - 1]
    y = detected[1:n]

    kappa_hat, lambda0_hat, ci_low, ci_high = _poisson_mle(x, y, dt)

    covers = 1.0 if (ci_low <= kappa <= ci_high) else 0.0
    fp_at_zero = 1.0 if (kappa == 0.0 and not (ci_low <= 0.0 <= ci_high)) else 0.0

    return {
        "kappa":             float(kappa),
        "kappa_hat":         float(kappa_hat),
        "lambda0_hat":       float(lambda0_hat),
        "ci_low":            float(ci_low),
        "ci_high":           float(ci_high),
        "covers":            float(covers),
        "fp_at_zero":        float(fp_at_zero),
        "alpha_ratio":       float(alpha_ratio),
        "granularity":       granularity,
        "seed":              int(seed),
        "n_events":          int(len(events)),
        "n_jumps_true":      int(true_jumps.sum()),
        "n_jumps_detected":  int(detected.sum()),
        "ofi_mean":          float(ofi.mean()) if len(ofi) else 0.0,
        "price_final":       float(price[-1]) if len(price) else 0.0,
    }