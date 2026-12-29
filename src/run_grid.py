"""Run the core factorial grid and write the identifiability map."""
import itertools
import json
from pathlib import Path

import numpy as np

from .seeding     import main as seed_main
from .simulator   import run_cell
from .inference   import paired_percentile_bootstrap, sign_flip_test, holm


def _mean(xs):
    xs2 = [x for x in xs if x is not None]
    return float(np.mean(xs2)) if xs2 else None


def main(out_dir="results", n_seeds=32, T=1.0, dt=1.0 / 390.0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_info = seed_main(str(out / "seeds.json"))

    grid = {"kappa": [0.0, 0.5, 1.0], "alpha_ratio": [0.5, 0.95], "granularity": ["L2", "L3"]}
    cells = list(itertools.product(grid["kappa"], grid["alpha_ratio"], grid["granularity"]))

    results, raw = [], []

    for ci_idx, (kappa, alpha_ratio, gran) in enumerate(cells):
        print(f"[{ci_idx+1}/{len(cells)}] kappa={kappa} alpha={alpha_ratio} gran={gran}", flush=True)
        keys = ["k_true", "k_oracle", "k_ofi", "b_true", "b_oracle", "b_ofi",
                "c_true", "c_oracle", "c_ofi", "fp_true", "fp_oracle", "fp_ofi",
                "corr", "corr_sq", "recall", "precision", "f1", "n_det", "n_true"]
        bk = {k: [] for k in keys}
        for s in range(n_seeds):
            seed = (100000 * int(round(kappa * 100))
                    + 1000 * int(round(alpha_ratio * 100))
                    + (0 if gran == "L2" else 100) + s)
            r = run_cell(kappa, alpha_ratio, gran, seed=seed, T=T, dt=dt)
            raw.append(r)
            bk["k_true"].append(r["k_true"]); bk["k_oracle"].append(r["k_oracle"]); bk["k_ofi"].append(r["k_ofi"])
            bk["b_true"].append(r["k_true"] - kappa); bk["b_oracle"].append(r["k_oracle"] - kappa); bk["b_ofi"].append(r["k_ofi"] - kappa)
            bk["c_true"].append(r["covers_true"]); bk["c_oracle"].append(r["covers_oracle"]); bk["c_ofi"].append(r["covers_ofi"])
            bk["fp_true"].append(r["fp_true"]); bk["fp_oracle"].append(r["fp_oracle"]); bk["fp_ofi"].append(r["fp_ofi"])
            bk["corr"].append(r["corr_exc_ofi"]); bk["corr_sq"].append(r["corr_sq"])
            if r["recall"] is not None: bk["recall"].append(r["recall"])
            if r["precision"] is not None: bk["precision"].append(r["precision"])
            if r["f1"] is not None: bk["f1"].append(r["f1"])
            bk["n_det"].append(r["n_jumps_detected"]); bk["n_true"].append(r["n_jumps_true"])

        m = lambda arr: float(np.mean(arr)) if arr else float("nan")
        kt, ko, kf = m(bk["k_true"]), m(bk["k_oracle"]), m(bk["k_ofi"])

        # Recovery fractions relative to TRUE kappa
        if kappa > 0.1:
            att_oracle = kt / kappa        # oracle should be ~1 if unbiased
            att_det = ko / kappa           # detection-stage recovery
            att_total = kf / kappa         # total recovery
            att_proxy = (kf / ko) if abs(ko) > 0.1 else None
        else:
            att_oracle = att_det = att_total = att_proxy = None

        bias_true = kt - kappa

        ci_or, bias_or = paired_percentile_bootstrap(bk["b_oracle"], n_boot=500, seed=42)
        ci_of, bias_of = paired_percentile_bootstrap(bk["b_ofi"], n_boot=500, seed=43)

        results.append({
            "kappa": kappa, "alpha_ratio": alpha_ratio, "granularity": gran, "n_seeds": n_seeds,
            "mean_k_true": kt, "mean_k_oracle": ko, "mean_k_ofi": kf,
            "bias_true": bias_true, "bias_oracle": bias_or, "bias_ofi": bias_of,
            "att_oracle": att_oracle, "att_det": att_det, "att_total": att_total, "att_proxy": att_proxy,
            "ci_oracle_low": ci_or[0], "ci_oracle_high": ci_or[1],
            "ci_ofi_low": ci_of[0], "ci_ofi_high": ci_of[1],
            "coverage_true": m(bk["c_true"]), "coverage_oracle": m(bk["c_oracle"]),
            "coverage_ofi": m(bk["c_ofi"]),
            "fp_true": m(bk["fp_true"]) if kappa == 0.0 else None,
            "fp_oracle": m(bk["fp_oracle"]) if kappa == 0.0 else None,
            "fp_ofi": m(bk["fp_ofi"]) if kappa == 0.0 else None,
            "mean_corr": m(bk["corr"]), "mean_corr_sq": m(bk["corr_sq"]),
            "mean_recall": _mean(bk["recall"]), "mean_precision": _mean(bk["precision"]),
            "mean_f1": _mean(bk["f1"]),
            "mean_n_true": m(bk["n_true"]), "mean_n_det": m(bk["n_det"]),
        })

    with open(out / "identifiability_map.json", "w") as fh:
        json.dump({"seeds": seeds_info, "cells": results, "raw": raw}, fh, indent=2)

    def f2(x): return f"{x:.2f}" if (x is not None and not (isinstance(x, float) and np.isnan(x))) else "-"
    def f3(x): return f"{x:+.3f}" if (x is not None and not (isinstance(x, float) and np.isnan(x))) else "-"

    lines = [
        "# Identifiability Map Summary\n\n",
        f"n_seeds={n_seeds}, T={T}, dt={dt:.4f}, lambda0=20, sigma_J=0.15, threshold=3.5, window=30 (BPV)\n\n",
        "## Estimand\n\n",
        "`kappa` in `lambda_J(t) = lambda0 * exp(kappa * exc(t))`.\n\n",
        "## Estimators\n\n",
        "- `k_true`: true `exc` + true jump indicator (baseline)\n",
        "- `k_oracle`: true `exc` + detected jumps (detection-stage)\n",
        "- `k_ofi`: observed OFI + detected jumps (practical estimator)\n\n",
        "## Recovery fractions (relative to TRUE kappa)\n\n",
        "- `rec_oracle = k_true / kappa` (should be ~1 if oracle is unbiased)\n",
        "- `rec_det = k_oracle / kappa` (detection-stage recovery)\n",
        "- `rec_total = k_ofi / kappa` (total practical recovery)\n",
        "- `rec_proxy = k_ofi / k_oracle` (proxy-stage recovery)\n\n",
        "## Results\n\n",
        "| kappa | alpha | gran | k_true | k_or | k_ofi | rec_or | rec_det | rec_tot | rec_px | rho | cov_t | cov_or | cov_ofi | F1 | n_det/n_true |\n",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    ]
    for r in results:
        lines.append(
            f"| {r['kappa']:.1f} | {r['alpha_ratio']:.2f} | {r['granularity']} | "
            f"{f3(r['mean_k_true'])} | {f3(r['mean_k_oracle'])} | {f3(r['mean_k_ofi'])} | "
            f"{f2(r['att_oracle'])} | {f2(r['att_det'])} | {f2(r['att_total'])} | {f2(r['att_proxy'])} | "
            f"{f2(r['mean_corr'])} | {f2(r['coverage_true'])} | {f2(r['coverage_oracle'])} | "
            f"{f2(r['coverage_ofi'])} | {f2(r['mean_f1'])} | "
            f"{r['mean_n_det']:.1f}/{r['mean_n_true']:.1f} |\n"
        )

    with open(out / "summary.md", "w") as fh:
        fh.writelines(lines)

    print("\n=== IDENTIFIABILITY MAP ===")
    for r in results:
        print(f"kappa={r['kappa']:.1f} alpha={r['alpha_ratio']:.2f} {r['granularity']}: "
              f"kt={r['mean_k_true']:+.3f} ko={r['mean_k_oracle']:+.3f} kf={r['mean_k_ofi']:+.3f} "
              f"rec_or={f2(r['att_oracle'])} rec_det={f2(r['att_det'])} rec_tot={f2(r['att_total'])} "
              f"rec_px={f2(r['att_proxy'])} rho={r['mean_corr']:.2f} "
              f"cov_t={f2(r['coverage_true'])} cov_or={f2(r['coverage_oracle'])} cov_fi={f2(r['coverage_ofi'])} "
              f"F1={f2(r['mean_f1'])}")
    return results


if __name__ == "__main__":
    main()