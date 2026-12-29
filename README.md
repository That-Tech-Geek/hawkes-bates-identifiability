# When Can Order Flow Identify Jump Risk?
### A Hawkes-Bates L2/L3 Scenario-Family Stress Test

A simulation-based identifiability / design study. We build a Hawkes-Bates
hybrid limit-order-book simulator and ask: under what structural conditions
does an OFI-conditioned jump-intensity estimator recover the true jump
coupling parameter kappa - and where does it fail?

**Not evidence about NIFTY.** The yfinance OHLCV seeding step calibrates
stylized facts; the estimand is the identifiability region of OFI-driven
jump risk, not market predictability.

## Design

- **Simulator**: Hawkes event layer (limit-dominant, so L2 loses signal) ->
  Bates price layer with jump intensity `lambda_J = lambda0 * exp(kappa * exc)`
  where `exc` is the standardized, causal Hawkes excitation.
- **Regressor**: exponentially-weighted cumulative OFI.
  - **L3**: market orders (weight 1) + limit orders (weight 0.75).
  - **L2**: market orders only (limit orders hidden).
- **Estimator**: Poisson MLE `y ~ Poisson(lambda0 * exp(kappa * OFI) * dt)`
  with profile-likelihood CI, fit twice per path:
  - `khat_oracle` using true `exc` (sanity check).
  - `khat_ofi` using observed `OFI` (the actual estimator).
- **Estimand**: `kappa`. **Null**: `kappa = 0`.
- **Inference**: 8 paired seeds per cell (seed = replication unit), paired
  percentile bootstrap on bias, sign-flip tests, Holm across cells.

## Core finding (see results/summary.md)

- At the null (`kappa = 0`): `khat_oracle` and `khat_ofi` near 0, coverage
  near nominal, FP rate small.
- For `kappa > 0`: `khat_oracle` recovers `kappa`, while `khat_ofi` recovers
  `attenuation * kappa` where attenuation < 1.
- **Attenuation factor** is the identifiability gap: it depends on
  (granularity, excitation strength).
  - L3: attenuation closer to 1 (limit orders visible).
  - L2: attenuation lower (limit orders hidden).
  - `alpha_ratio = 0.95` (near critical): lower than `alpha_ratio = 0.5`.

The paper's design guidance: to use OFI-based jump inference, calibrate
`kappa_hat / attenuation` for the given granularity and excitation regime.

## Run

    pip install -r requirements.txt
    python -m src.run_grid

Outputs: `results/seeds.json`, `results/identifiability_map.json`,
`results/summary.md`.

## Limitations

- Synthetic; scenario family is designed not estimated.
- L2/L3 dynamics are simplified proxies (event-type visibility + weight).
- `kappa_hat` is identifiable up to the attenuation factor, not absolutely;
  the design guidance is about the *calibration* of that factor.
- No claim of market predictability.