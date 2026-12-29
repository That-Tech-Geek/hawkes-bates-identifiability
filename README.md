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
- **Estimator**: Poisson MLE `y ~ Poisson(lambda0 * exp(kappa * OFI) * dt)`
  with profile-likelihood CI. Fit three times per path:
  - `k_true`: true `exc` + true jump indicator (baseline, no noise)
  - `k_oracle`: true `exc` + detected jumps (isolates detection noise)
  - `k_ofi`: OFI + detected jumps (the actual estimator)
- **Estimand**: `kappa`. **Null**: `kappa = 0`.
- **Inference**: 16 paired seeds per cell (seed = replication unit),
  paired percentile bootstrap on bias, sign-flip tests, Holm across cells.

## Core finding (see results/summary.md)

- At `kappa = 0`: `k_true ~ k_oracle ~ k_ofi ~ 0`, coverage near 0.95.
- For `kappa > 0`: `k_true` and `k_oracle` recover `kappa`, while `k_ofi`
  recovers `attenuation * kappa`.
- `attenuation` tracks `corr(exc, OFI)` - the identifiability gap is
  fully explained by the OFI proxy quality.
- L3 has higher `corr(exc, OFI)` (and hence higher attenuation) than L2,
  because L3 retains limit-order information that L2 hides.
- Near-critical excitation (`alpha/beta -> 0.95`) shifts both correlation
  and attenuation relative to the subcritical regime.

The paper's design guidance: to use OFI-based jump inference, either
(a) obtain L3 data, or (b) calibrate `kappa_hat / attenuation` for the
known granularity and excitation regime.

## Run

    pip install -r requirements.txt
    python -m src.run_grid

Outputs: `results/seeds.json`, `results/identifiability_map.json`,
`results/summary.md`.

## Limitations

- Synthetic; scenario family is designed not estimated.
- L2/L3 dynamics are simplified proxies (event-type visibility + weight).
- `kappa_hat` is identifiable up to the attenuation factor, not absolutely;
  the design guidance is about the calibration of that factor.
- `jump_detect` uses Lee-Mykland style MAD detection; recall degrades under
  strong jump clustering at high `kappa` (see recall column in summary.md).
- No claim of market predictability.