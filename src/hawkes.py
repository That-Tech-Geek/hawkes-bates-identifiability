"""Multivariate Hawkes event layer (buy/sell x market/limit)."""
import numpy as np


class HawkesProcess:
    def __init__(self, mu, alpha, beta):
        self.mu    = np.asarray(mu, dtype=float)
        self.alpha = np.asarray(alpha, dtype=float)
        self.beta  = np.asarray(beta, dtype=float)
        self.K     = len(self.mu)

    def spectral_radius(self):
        M = self.alpha / self.beta[:, None]
        return float(np.max(np.abs(np.linalg.eigvals(M))))

    def simulate(self, T, seed=0, max_events=3000):
        rng = np.random.default_rng(seed)
        t   = 0.0
        lam = np.maximum(self.mu.copy(), 1e-12)
        events = []

        while t < T and len(events) < max_events:
            total = lam.sum()
            if total <= 0:
                break
            dt     = rng.exponential(1.0 / total)
            t_new  = t + dt
            if t_new >= T:
                break
            lam *= np.exp(-self.beta * dt)
            t     = t_new
            probs = lam / lam.sum()
            k     = int(rng.choice(self.K, p=probs))
            events.append((t, k))
            lam  += self.alpha[:, k]
            lam   = np.maximum(lam, 1e-12)

        return events