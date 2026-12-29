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
  (window 30, threshold 3.5).
- **Estimator**: Poisson MLE `y ~ Poisson(lambda0 * exp(kappa * OFI) * dt)`
  with profile-likelihood CI. Fit three times per path:
  - `k_true`: true `exc` + true jump indicator (baseline)
  - `k_oracle`: true `exc` + detected jumps (detection stage)
  - `k_ofi`: OFI + detected jumps (practical estimator)
- **Estimand**: `kappa`. **Null**: `kappa = 0`.
- **Inference**: 32 paired seeds per cell, paired percentile bootstrap on
  bias, sign-flip tests, Holm across cells.

## Core findings (see results/summary.md)

1. **Baseline**: `k_true` recovers `kappa` with `cov_true ~ 0.95` - the MLE
   is calibrated on clean data.

2. **Detection-stage recovery** `rec_det = k_oracle / kappa`:
   - Near 1 at `kappa = 0` (few jumps, detection ~100% accurate)
   - Drops to 0.72-0.92 at `kappa = 1.0` (more jumps, more clustering,
     lower detection F1). BPV-based detection degrades with jump density.

3. **Proxy-stage recovery** `rec_proxy = k_ofi / k_oracle`:
   - L3: ~0.98-1.00 (limit-order information retained, `corr(exc, OFI) ~ 0.99`)
   - L2: ~0.30-0.73 (`corr(exc, OFI) ~ 0.55-0.64`, limit orders hidden)
   - For L3, `rec_proxy ~ rho^2` holds (errors-in-variables prediction).
   - For L2, `rec_proxy` is significantly HIGHER than `rho^2` - the OFI
     noise is structured (correlated with the excitation, since both are
     driven by the same event stream), not independent. Standard
     errors-in-variables over-predicts the attenuation.

4. **Total recovery** `rec_total = k_ofi / kappa`:
   - L3: 0.65-0.81 at `kappa = 0.5-1.0` (practical estimator recovers
     2/3 to 4/5 of the true signal)
   - L2: 0.39-0.51 (practical estimator recovers ~half)

5. **Coverage drops at high kappa**: `cov_oracle` is 1.00 at `kappa = 0`,
   0.88-0.92 at `kappa = 0.5`, and 0.54-0.75 at `kappa = 1.0`. This is
   because the profile-likelihood CI assumes `y_detected` is truth. When
   detection has recall ~70%, the CI is ~25% too tight. Nominal coverage
   requires bootstrapping over detection, not just over seed - left as
   future work.

## Design guidance

To use OFI-based jump inference in practice:

- **Granularity**: L3 (full order-level) recovers `~0.8 × kappa`; L2
  (price-level depth) recovers `~0.45 × kappa`. If L2 is all you have,
  calibrate the attenuation factor for your regime.
- **Regime dependence**: attenuation depends on excitation strength
  (`alpha/beta`). Near-critical (`alpha/beta -> 1`) changes both the
  proxy correlation and the detection quality.
- **Detection**: BPV-based jump detection has F1 ~ 0.7-0.85 in this setup;
  F1 degrades with jump density. Truncated bipower variation would help.
- **Inference**: profile-likelihood CIs are valid only when the jump
  indicator is exact. With detected jumps, use bootstrap over detection.

## Run

    pip install -r requirements.txt
    python -m src.run_grid

Outputs: `results/seeds.json`, `results/identifiability_map.json`,
`results/summary.md`.

## Limitations

- Synthetic; scenario family is designed not estimated.
- L2/L3 dynamics are simplified proxies (event-type visibility + weight).
- Detection F1 is limited by BPV robustness to high jump density; future
  work would use truncated bipower variation.
- Coverage of the practical estimator under-covers at high kappa
  (`cov_ofi ~ 0.71-0.75` at `kappa = 1.0`); a bootstrap over detection is
  needed for nominal coverage.
- `att_total` is reported relative to `kappa`. Residual oracle bias
  (`k_true / kappa ~ 1 ± 0.2`) is finite-sample MLE noise with 32 seeds;
  larger `n_seeds` would tighten this.
- No claim of market predictability.