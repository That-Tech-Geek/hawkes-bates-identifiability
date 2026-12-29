# When Can Order Flow Identify Jump Risk?
### A Hawkes-Bates L2/L3 Scenario-Family Stress Test

A simulation-based identifiability / design study. We build a Hawkes-Bates
hybrid limit-order-book simulator and ask: under what structural conditions
does an OFI-conditioned jump-intensity estimator recover the true jump
coupling parameter `kappa` - and where does it fail?

**Not evidence about NIFTY.** The yfinance OHLCV seeding step calibrates
stylized facts; the estimand is the identifiability region of OFI-driven
jump risk, not market predictability.

## Design

- **Simulator**: Hawkes event layer (limit-dominant, so L2 loses signal) ->
  Bates price layer with jump intensity `lambda_J = lambda0 * exp(kappa * exc)`
  where `exc` is the standardized, causal Hawkes excitation.
- **Regressor**: exponentially-weighted cumulative OFI.
  - L3: market orders (weight 1) + limit orders (weight 0.75).
  - L2: market orders only (limit orders hidden).
- **Jump detection**: Lee-Mykland with bipower-variation local volatility
  (window 30, threshold 3.5) - robust to jump contamination in the window.
- **Estimator**: Poisson MLE `y ~ Poisson(lambda0 * exp(kappa * OFI) * dt)`
  with profile-likelihood CI. Fit three times per path:
  - `k_true`: true `exc` + true jump indicator (baseline, no noise)
  - `k_oracle`: true `exc` + detected jumps (isolates detection noise)
  - `k_ofi`: OFI + detected jumps (the actual estimator)
- **Estimand**: `kappa`. **Null**: `kappa = 0`.
- **Inference**: 24 paired seeds per cell, paired percentile bootstrap on
  bias, sign-flip tests, Holm across cells.

## Core findings (see results/summary.md)

1. **Baseline**: `k_true` recovers `kappa` with coverage near nominal - the
   MLE is well-calibrated on clean data.
2. **Detection attenuation**: `att_det = k_oracle / k_true` - how much the
   jump detector loses. Depends on jump magnitude vs diffusion volatility
   and on jump clustering (near-critical Hawkes makes detection harder).
3. **Proxy attenuation**: `att_proxy = k_ofi / k_oracle` - how much the OFI
   proxy loses. Under errors-in-variables, `att_proxy ~ rho^2` where
   `rho = corr(exc, OFI)`. For L3, `rho ~ 0.99` -> `att_proxy ~ 1`. For L2,
   `rho ~ 0.55-0.64` -> `att_proxy ~ 0.3-0.4`.
4. **Total attenuation** `att_total = k_ofi / k_true = att_det * att_proxy`:
   the fraction of the true signal recovered by the practical estimator.

The paper's design guidance: to use OFI-based jump inference, you must
either (a) obtain L3 data (recovers `rho ~ 1`), or (b) calibrate the L2
attenuation factor for the given granularity and excitation regime.

## Run

    pip install -r requirements.txt
    python -m src.run_grid

Outputs: `results/seeds.json`, `results/identifiability_map.json`,
`results/summary.md`.

## Limitations

- Synthetic; scenario family is designed not estimated.
- L2/L3 dynamics are simplified proxies (event-type visibility + weight).
- Detection recall is fundamentally limited by jump magnitude vs local
  volatility: at sigma_J = 0.15 and diffusion ~0.0072, F1 is well below 1.
  This is reported as `att_det` and discussed as part of the identifiability
  story, not hidden.
- `kappa_hat` is identifiable up to the total attenuation factor, not
  absolutely; the design guidance is about the calibration of that factor.
- No claim of market predictability.