# When Can Order Flow Identify Jump Risk?
### A Hawkes-Bates L2/L3 Scenario-Family Stress Test

A simulation-based identifiability / design study. We build a Hawkes-Bates
hybrid limit-order-book simulator with three core factorial axes
(coupling kappa, Hawkes excitation alpha/beta, book granularity L2 vs L3)
and ask: under what structural conditions does an OFI-conditioned jump-intensity
estimator recover the true jump process -- and where does it fail?

Not evidence about NIFTY. This is a design/identifiability paper. The
OHLCV seeding step calibrates stylized facts from yfinance but the estimand
is the identifiability region of OFI-driven jump risk, not market
predictability.

## Structure

- src/seeding.py -- OHLCV seeding via yfinance (calibrates daily vol, jump
  frequency proxy, tick size).
- src/hawkes.py -- multivariate Hawkes event layer (buy/sell x market/limit).
- src/book.py -- L2 (price-level depth) vs L3 (order-level) book, OFI series.
- src/bates.py -- stochastic-vol + jump-diffusion with intensity
  lambda_J(t) = lambda_0 + kappa * lambda_tilde_t, where lambda_tilde_t is
  the standardized, causal Hawkes excitation.
- src/jump_detect.py -- Lee-Mykland style jump detection.
- src/inference.py -- paired percentile bootstrap, sign-flip, Holm
  (machinery from 7741558).
- src/simulator.py -- one scenario cell: event layer -> book -> price layer
  -> jump detect -> kappa_hat.
- src/run_grid.py -- core factorial grid (3 x 2 x 2 = 12 cells) + inference.

## Run

    pip install -r requirements.txt
    python -m src.run_grid

Outputs land in results/ (seeds.json, identifiability_map.json).

## Estimand & inference

- Estimand: recovery of kappa (and jump frequency / OFI->jump predictive
  content) by an OFI-conditioned jump-intensity estimator.
- Null: kappa = 0 (order flow carries no jump information).
- Inference: paired seeds (seed = replication unit), paired percentile
  bootstrap, sign-flip test, Holm across the primary family. Pre-registration
  is planned via dated commit before production runs.
- Circularity discipline: the simulator jump channel and the estimator jump
  test are built independently; the true jump indicator is never shown to
  the estimator.

## Framing

This paper characterizes the conditions under which an empirical OFI->jump
approach (as in 6897760 and 6898963) is valid. It is a design study, not a
market-prediction claim. See results/identifiability_map.json for the bias,
coverage, and false-positive rate per cell.

## Limitations

Synthetic, scenario family is designed not estimated, L2/L3 dynamics are
simplified. No claim of market predictability. The 12-cell core grid is a
first-pass; production would add sensitivity bands (sampling frequency, jump
tail heaviness) and more seeds per cell. kappa_hat is a proportional proxy
(regression slope x arbitrary scale), not a calibrated MLE -- the identifiability
map reports relative bias/coverage across cells, not absolute accuracy.