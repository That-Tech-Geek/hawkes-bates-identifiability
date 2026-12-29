"""One scenario cell: Hawkes -> book -> Bates -> jump detect -> triple MLE."""
import numpy as np

from .hawkes      import HawkesProcess
from .book        import build_book
from .bates       import bates_price_path
from .jump_detect import lee_mykland_jumps


def _make_hawkes(alpha_ratio):
    K = 4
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
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_events = float(y.sum())

    if n_events < 1.0 or x.std() < 1e-12:
        return 0.0, n_events / (dt * max(len(y), 1)), -1.0, 1.0

    x = (x - x.mean()) / (x.std() + 1e-12)
    if kappa_grid is None:
        kappa_grid = np.linspace(-4.0, 5.0, 361)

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


def _empty(kappa, alpha_ratio, gran, seed, n_events, n_true, n_det):
    return {
        "kappa": float(kappa), "alpha_ratio": float(alpha_ratio),
        "granularity": gran, "seed": int(seed),
        "k_true": 0.0, "k_oracle": 0.0, "k_ofi": 0.0,
        "lam0_true": 0.0, "lam0_oracle": 0.0, "lam0_ofi": 0.0,
        "ci_true_low": -1.0, "ci_true_high": 1.0,
        "ci_oracle_low": -1.0, "ci_oracle_high": 1.0,
        "ci_ofi_low": -1.0, "ci_ofi_high": 1.0,
        "covers_true": 1.0, "covers_oracle": 1.0, "covers_ofi": 1.0,
        "fp_true": 0.0, "fp_oracle": 0.0, "fp_ofi": 0.0,
        "corr_exc_ofi": 0.0,
        "n_events": int(n_events), "n_jumps_true": int(n_true),
        "n_jumps_detected": int(n_det), "n_jumps_tp": 0,
        "recall": None, "precision": None,
    }


def run_cell(kappa, alpha_ratio, granularity, seed, T=1.0, dt=1.0 / 390.0):
    hp     = _make_hawkes(alpha_ratio)
    events = hp.simulate(T, seed=seed, max_events=4000)
    ofi, _ = build_book(events, mode=granularity, dt=dt, T=T, beta=hp.beta)
    exc    = _excitation_path(events, hp, dt, T)

    price, _vol, true_jumps = bates_price_path(exc, kappa=kappa, dt=dt, T=T, seed=seed + 7777)
    detected = lee_mykland_jumps(price, window=50, threshold=4.0)

    n = min(len(ofi), len(exc), len(detected))
    if n < 10:
        return _empty(kappa, alpha_ratio, granularity, seed, len(events),
                      int((true_jumps > 0).sum()), int(detected.sum()))

    # Alignment: detected[j] = (jump at step j+1), which depends on exc[j].
    # So pair exc[j] with detected[j]. true_jumps[j+1] is the ground truth
    # for detected[j]. => x = exc[:n-1], y = detected[:n-1], y_true = (true_jumps[1:n] > 0)
    x_exc  = exc[:n - 1]
    x_ofi  = ofi[:n - 1]
    y_det  = detected[:n - 1]
    y_true = (true_jumps[1:n] > 0).astype(int)

    corr = float(np.corrcoef(x_exc, x_ofi)[0, 1]) if (x_exc.std() > 0 and x_ofi.std() > 0) else 0.0

    k_true, l_true, cit_lo, cit_hi = _poisson_mle(x_exc, y_true, dt)
    k_orac, l_orac, cio_lo, cio_hi = _poisson_mle(x_exc, y_det,  dt)
    k_ofi,  l_ofi,  cif_lo, cif_hi = _poisson_mle(x_ofi, y_det,  dt)

    covers_true = 1.0 if (cit_lo <= kappa <= cit_hi) else 0.0
    covers_orac = 1.0 if (cio_lo <= kappa <= cio_hi) else 0.0
    covers_ofi  = 1.0 if (cif_lo <= kappa <= cif_hi) else 0.0

    fp_true = 1.0 if (kappa == 0.0 and not (cit_lo <= 0 <= cit_hi)) else 0.0
    fp_orac = 1.0 if (kappa == 0.0 and not (cio_lo <= 0 <= cio_hi)) else 0.0
    fp_ofi  = 1.0 if (kappa == 0.0 and not (cif_lo <= 0 <= cif_hi)) else 0.0

    n_det = int(y_det.sum())
    n_true = int(y_true.sum())
    n_tp = int(((y_det == 1) & (y_true == 1)).sum())
    recall = (n_tp / n_true) if n_true > 0 else None
    precision = (n_tp / n_det) if n_det > 0 else None

    return {
        "kappa": float(kappa), "alpha_ratio": float(alpha_ratio),
        "granularity": granularity, "seed": int(seed),
        "k_true": float(k_true), "k_oracle": float(k_orac), "k_ofi": float(k_ofi),
        "lam0_true": float(l_true), "lam0_oracle": float(l_orac), "lam0_ofi": float(l_ofi),
        "ci_true_low": float(cit_lo), "ci_true_high": float(cit_hi),
        "ci_oracle_low": float(cio_lo), "ci_oracle_high": float(cio_hi),
        "ci_ofi_low": float(cif_lo), "ci_ofi_high": float(cif_hi),
        "covers_true": float(covers_true), "covers_oracle": float(covers_orac),
        "covers_ofi": float(covers_ofi),
        "fp_true": float(fp_true), "fp_oracle": float(fp_orac), "fp_ofi": float(fp_ofi),
        "corr_exc_ofi": corr,
        "n_events": int(len(events)),
        "n_jumps_true": n_true, "n_jumps_detected": n_det, "n_jumps_tp": n_tp,
        "recall": recall, "precision": precision,
    }