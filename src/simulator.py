"""One scenario cell: Hawkes -> book -> Bates -> jump detect -> dual Poisson MLE."""
import numpy as np

from .hawkes      import HawkesProcess
from .book        import build_book
from .bates       import bates_price_path
from .jump_detect import lee_mykland_jumps


def _make_hawkes(alpha_ratio):
    """Limit-order-dominant Hawkes: limit self-excite 0.8, market self-excite 0.3.

    Makes L2 (market-only) a genuinely lossy proxy while L3 retains most signal.
    """
    K = 4  # 0=buy_mkt, 1=buy_limit, 2=sell_mkt, 3=sell_limit
    mu   = np.array([5.0, 10.0, 5.0, 10.0])
    beta = np.array([20.0, 15.0, 20.0, 15.0])
    alpha = np.zeros((K, K))

    alpha[0, 0] = alpha_ratio * beta[0] * 0.30
    alpha[1, 1] = alpha_ratio * beta[1] * 0.80
    alpha[2, 2] = alpha_ratio * beta[2] * 0.30
    alpha[3, 3] = alpha_ratio * beta[3] * 0.80
    alpha[0, 1] = alpha_ratio * beta[0] * 0.30
    alpha[1, 0] = alpha_ratio * beta[1] * 0.20
    alpha[2, 3] = alpha_ratio * beta[2] * 0.30
    alpha[3, 2] = alpha_ratio * beta[3] * 0.20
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
    """True per-channel standardized Hawkes excitation on the dt grid."""
    n = int(T / dt)
    if n == 0: return np.zeros(1)
    if len(events) == 0: return np.zeros(n)

    grid = np.arange(n) * dt
    exc = np.zeros(n)
    for (te, ch) in events:
        sign = 1.0 if ch in (0, 1) else -1.0
        beta_ch = hp.beta[ch] if ch < hp.K else float(hp.beta.mean())
        diff = grid - te
        valid = diff > 0
        contrib = np.where(valid, sign * np.exp(-beta_ch * np.maximum(diff, 0)), 0.0)
        exc += contrib
    return (exc - exc.mean()) / (exc.std() + 1e-12)


def _poisson_mle(x, y, dt, kappa_grid=None):
    """Poisson MLE for y_t ~ Poisson(lambda0 * exp(kappa * x_t) * dt).

    Returns (kappa_hat, lambda0_hat, ci_low, ci_high).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_events = float(y.sum())

    if n_events < 1.0 or x.std() < 1e-12:
        return 0.0, n_events / (dt * max(len(y), 1)), -1.0, 1.0

    x = (x - x.mean()) / (x.std() + 1e-12)

    if kappa_grid is None:
        kappa_grid = np.linspace(-2.0, 3.0, 201)

    nlls = np.empty_like(kappa_grid)
    for i, k in enumerate(kappa_grid):
        w = np.exp(np.clip(k * x, -20.0, 20.0))
        w_sum = w.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            nlls[i] = np.inf
            continue
        lam0 = n_events / (dt * w_sum)
        mu = lam0 * w * dt
        with np.errstate(divide="ignore", invalid="ignore"):
            ll = np.sum(np.where(y > 0, y * np.log(np.maximum(mu, 1e-12)), 0.0) - mu)
        nlls[i] = -ll

    if not np.isfinite(nlls).any():
        return 0.0, 0.0, -1.0, 1.0

    best_i = int(np.argmin(nlls))
    khat = float(kappa_grid[best_i])
    nll_min = float(nlls[best_i])

    in_ci = (2.0 * (nlls - nll_min)) < 3.841459
    if in_ci.any():
        idxs = np.where(in_ci)[0]
        ci_low = float(kappa_grid[idxs[0]])
        ci_high = float(kappa_grid[idxs[-1]])
    else:
        ci_low = ci_high = khat

    w = np.exp(np.clip(khat * x, -20.0, 20.0))
    lam0_hat = n_events / (dt * w.sum())
    return khat, float(lam0_hat), ci_low, ci_high


def _empty_result(kappa, alpha_ratio, gran, seed, n_events, n_true, n_det):
    return {
        "kappa": float(kappa), "alpha_ratio": float(alpha_ratio),
        "granularity": gran, "seed": int(seed),
        "khat_oracle": 0.0, "khat_ofi": 0.0,
        "lam0_oracle": 0.0, "lam0_ofi": 0.0,
        "ci_oracle_low": -1.0, "ci_oracle_high": 1.0,
        "ci_ofi_low": -1.0, "ci_ofi_high": 1.0,
        "covers_oracle": 1.0, "covers_ofi": 1.0,
        "fp_oracle": 0.0, "fp_ofi": 0.0,
        "n_events": int(n_events), "n_jumps_true": int(n_true),
        "n_jumps_detected": int(n_det),
    }


def run_cell(kappa, alpha_ratio, granularity, seed, T=1.0, dt=1.0 / 390.0):
    hp     = _make_hawkes(alpha_ratio)
    events = hp.simulate(T, seed=seed, max_events=4000)
    ofi, _ = build_book(events, mode=granularity, dt=dt, T=T, beta=hp.beta)
    exc    = _excitation_path(events, hp, dt, T)

    price, _vol, true_jumps = bates_price_path(exc, kappa=kappa, dt=dt, T=T, seed=seed + 7777)
    detected = lee_mykland_jumps(price, window=50, threshold=4.0)

    n = min(len(ofi), len(exc), len(detected))
    if n < 5:
        return _empty_result(kappa, alpha_ratio, granularity, seed,
                             len(events), int(true_jumps.sum()), int(detected.sum()))

    ofi_lag = ofi[:n - 1]
    exc_lag = exc[:n - 1]
    y = detected[1:n]

    khat_oracle, lam0_oracle, ci_o_lo, ci_o_hi = _poisson_mle(exc_lag, y, dt)
    khat_ofi,    lam0_ofi,    ci_f_lo, ci_f_hi = _poisson_mle(ofi_lag, y, dt)

    covers_oracle = 1.0 if (ci_o_lo <= kappa <= ci_o_hi) else 0.0
    covers_ofi    = 1.0 if (ci_f_lo <= kappa <= ci_f_hi) else 0.0
    fp_oracle = 1.0 if (kappa == 0.0 and not (ci_o_lo <= 0 <= ci_o_hi)) else 0.0
    fp_ofi    = 1.0 if (kappa == 0.0 and not (ci_f_lo <= 0 <= ci_f_hi)) else 0.0

    return {
        "kappa": float(kappa), "alpha_ratio": float(alpha_ratio),
        "granularity": granularity, "seed": int(seed),
        "khat_oracle": float(khat_oracle), "khat_ofi": float(khat_ofi),
        "lam0_oracle": float(lam0_oracle), "lam0_ofi": float(lam0_ofi),
        "ci_oracle_low": float(ci_o_lo), "ci_oracle_high": float(ci_o_hi),
        "ci_ofi_low": float(ci_f_lo), "ci_ofi_high": float(ci_f_hi),
        "covers_oracle": float(covers_oracle), "covers_ofi": float(covers_ofi),
        "fp_oracle": float(fp_oracle), "fp_ofi": float(fp_ofi),
        "n_events": int(len(events)), "n_jumps_true": int(true_jumps.sum()),
        "n_jumps_detected": int(detected.sum()),
    }