# Identifiability Map Summary

n_seeds=24, T=1.0, dt=0.0026, lambda0=20, sigma_J=0.15, threshold=3.5, window=30 (BPV)

## Estimand

`kappa` in `lambda_J(t) = lambda0 * exp(kappa * exc(t))`.

## Three estimators per path

- `k_true`: true `exc` + true jump indicator (baseline)
- `k_oracle`: true `exc` + detected jumps (isolates detection noise)
- `k_ofi`: observed OFI + detected jumps (the real estimator)

Attenuation decomposes: `att_total = att_det * att_proxy` where
`att_det = k_oracle / k_true` (detection) and `att_proxy = k_ofi / k_oracle` (proxy).
Under errors-in-variables, `att_proxy ~ rho^2` where `rho = corr(exc, OFI)`.

## Results

| kappa | alpha | gran | k_true | k_or | k_ofi | att_tot | att_det | att_px | rho | rho^2 | cov_or | F1 | n_det/n_true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.50 | L2 | +0.071 | +0.028 | +0.046 | - | - | - | 0.52 | 0.31 | 1.00 | 0.83 | 15.4/19.8 |
| 0.0 | 0.50 | L3 | +0.044 | +0.054 | +0.049 | - | - | - | 0.99 | 0.99 | 1.00 | 0.83 | 14.6/18.9 |
| 0.0 | 0.95 | L2 | +0.035 | +0.028 | +0.008 | - | - | - | 0.67 | 0.47 | 1.00 | 0.80 | 14.5/20.0 |
| 0.0 | 0.95 | L3 | +0.056 | +0.019 | +0.016 | - | - | - | 0.99 | 0.99 | 1.00 | 0.82 | 14.2/19.1 |
| 0.5 | 0.50 | L2 | +0.452 | +0.400 | +0.211 | 0.47 | 0.88 | 0.53 | 0.53 | 0.31 | 0.88 | 0.82 | 16.0/22.1 |
| 0.5 | 0.50 | L3 | +0.402 | +0.313 | +0.306 | 0.76 | 0.78 | 0.98 | 0.99 | 0.99 | 0.88 | 0.80 | 14.2/19.8 |
| 0.5 | 0.95 | L2 | +0.514 | +0.408 | +0.221 | 0.43 | 0.80 | 0.54 | 0.62 | 0.43 | 0.92 | 0.80 | 15.7/22.2 |
| 0.5 | 0.95 | L3 | +0.469 | +0.364 | +0.356 | 0.76 | 0.78 | 0.98 | 0.99 | 0.99 | 0.92 | 0.82 | 15.9/21.5 |
| 1.0 | 0.50 | L2 | +1.210 | +0.918 | +0.508 | 0.42 | 0.76 | 0.55 | 0.48 | 0.29 | 0.71 | 0.72 | 16.7/29.0 |
| 1.0 | 0.50 | L3 | +0.954 | +0.820 | +0.809 | 0.85 | 0.86 | 0.99 | 0.99 | 0.99 | 0.75 | 0.73 | 17.6/29.9 |
| 1.0 | 0.95 | L2 | +0.943 | +0.532 | +0.389 | 0.41 | 0.56 | 0.73 | 0.69 | 0.50 | 0.54 | 0.73 | 18.0/29.0 |
| 1.0 | 0.95 | L3 | +0.905 | +0.649 | +0.649 | 0.72 | 0.72 | 1.00 | 0.99 | 0.99 | 0.71 | 0.70 | 16.5/28.8 |
