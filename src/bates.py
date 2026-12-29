"""Bates-like price layer with jump intensity coupled to Hawkes excitation."""
import numpy as np


def bates_price_path(
    exc,
    kappa,
    lambda0=5.0,
    mu_J=0.0,
    sigma_J=0.06,
    kappa_v=2.0,
    theta_v=0.02,
    xi_v=0.3,
    rho_v=-0.5,
    v0=0.02,
    dt=1.0 / 390.0,
    T=1.0,
    seed=0,
):
    """Returns cumulative log-return S, stochastic variance v, jump counts.

    S is NOT a price level; it is log(P_t/P_0). Per-step return = np.diff(S).
    """
    rng = np.random.default_rng(seed)
    n = int(T / dt)
    S = np.zeros(n)
    v = np.zeros(n)
    v[0] = v0
    jumps = np.zeros(n, dtype=int)

    if len(exc) > 0:
        exc_grid = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(exc)), exc)
    else:
        exc_grid = np.zeros(n)
    exc_grid = np.clip(exc_grid, -3.0, 3.0)

    for i in range(1, n):
        v[i - 1] = max(v[i - 1], 1e-8)
        dW_S = rng.normal() * np.sqrt(dt)
        dW_v = rho_v * dW_S + np.sqrt(1.0 - rho_v ** 2) * rng.normal() * np.sqrt(dt)
        v[i] = v[i - 1] + kappa_v * (theta_v - v[i - 1]) * dt + xi_v * np.sqrt(v[i - 1]) * dW_v
        v[i] = max(v[i], 1e-8)

        lam_J = lambda0 * np.exp(np.clip(kappa * exc_grid[i - 1], -3.0, 3.0))
        n_j = rng.poisson(lam_J * dt)
        jump_sum = 0.0
        if n_j > 0:
            jump_sum = float(np.sum(rng.normal(mu_J, sigma_J, size=n_j)))
            jumps[i] = n_j

        dS = 0.5 * v[i - 1] * dt + np.sqrt(v[i - 1]) * dW_S + jump_sum
        S[i] = S[i - 1] + dS

    return S, v, jumps