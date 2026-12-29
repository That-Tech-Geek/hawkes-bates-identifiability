"""Run the core factorial grid and write the identifiability map."""
import itertools
import json
from pathlib import Path

import numpy as np

from .seeding     import main as seed_main
from .simulator   import run_cell
from .inference   import paired_percentile_bootstrap, sign_flip_test, holm


def _safe_mean(xs):
    xs2 = [x for x in xs if x is not None]
    return float(np.mean(xs2)) if xs2 else None


def main(out_dir="results", n_seeds=16, T=1.0, dt=1.0 / 390.0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_info = seed_main(str(out / "seeds.json"))

    grid = {"kappa": [0.0, 0.5, 1.0], "alpha_ratio": [0.5, 0.95], "granularity": ["L2", "L3"]}
    cells = list(itertools.product(grid["kappa"], grid["alpha_ratio"], grid["granularity"]))

    results, raw = [], []

    for ci_idx, (kappa, alpha_ratio, gran) in enumerate(cells):
        print(f"[{ci_idx+1}/{len(cells)}] kappa={kappa} alpha={alpha_ratio} gran={gran}", flush=True)
        buckets = {k: [] for k in ["k_true", "k_oracle", "k_ofi",
                                    "b_true", "b_oracle", "b_ofi",
                                    "c_true", "c_oracle", "c_ofi",
                                    "fp_true", "fp_oracle", "fp_ofi",
                                    "corr", "recall", "precision",
                                    "n_det", "n_true"]}
        for s in range(n_seeds):
            seed = (100000 * int(round(kappa * 100))
                    + 1000 * int(round(alpha_ratio * 100))
                    + (0 if gran == "L2" else 100) + s)
            r = run_cell(kappa, alpha_ratio, gran, seed=seed, T=T, dt=dt)
            raw.append(r)
            buckets["k_true"].append(r["k_true"])
            buckets["k_oracle"].append(r["k_oracle"])
            buckets["k_ofi"].append(r["k_ofi"])
            buckets["b_true"].append(r["k_true"] - kappa)
            buckets["b_oracle"].append(r["k_oracle"] - kappa)
            buckets["b_ofi"].append(r["k_ofi"] - kappa)
            buckets["c_true"].append(r["covers_true"])
            buckets["c_oracle"].append(r["covers_oracle"])
            buckets["c_ofi"].append(r["covers_ofi"])
            buckets["fp_true"].append(r["fp_true"])
            buckets["fp_oracle"].append(r["fp_oracle"])
            buckets["fp_ofi"].append(r["fp_ofi"])
            buckets["corr"].append(r["corr_exc_ofi"])
            if r["recall"] is not None:
                buckets["recall"].append(r["recall"])
            if r["precision"] is not None:
                buckets["precision"].append(r["precision"])
            buckets["n_det"].append(r["n_jumps_detected"])
            buckets["n_true"].append(r["n_jumps_true"])

        m = lambda arr: float(np.mean(arr)) if arr else float("nan")

        ci_or, bias_or = paired_percentile_bootstrap(buckets["b_oracle"], n_boot=500, seed=42)
        ci_of, bias_of = paired_percentile_bootstrap(buckets["b_ofi"], n_boot=500, seed=43)

        mo = m(buckets["k_oracle"]); mf = m(buckets["k_ofi"]); mt = m(buckets["k_true"])
        att = (mf / mo) if abs(mo) > 0.1 else None
        mean_corr = m(buckets["corr"])

        results.append({
            "kappa": kappa, "alpha_ratio": alpha_ratio, "granularity": gran, "n_seeds": n_seeds,
            "mean_k_true": mt, "mean_k_oracle": mo, "mean_k_ofi": mf,
            "bias_oracle": bias_or, "bias_ofi": bias_of,
            "ci_oracle_low": ci_or[0], "ci_oracle_high": ci_or[1],
            "ci_ofi_low": ci_of[0], "ci_ofi_high": ci_of[1],
            "coverage_true": m(buckets["c_true"]),
            "coverage_oracle": m(buckets["c_oracle"]),
            "coverage_ofi": m(buckets["c_ofi"]),
            "fp_true": m(buckets["fp_true"]) if kappa == 0.0 else None,
            "fp_oracle": m(buckets["fp_oracle"]) if kappa == 0.0 else None,
            "fp_ofi": m(buckets["fp_ofi"]) if kappa == 0.0 else None,
            "attenuation": att, "mean_corr_exc_ofi": mean_corr,
            "mean_recall": _safe_mean(buckets["recall"]),
            "mean_precision": _safe_mean(buckets["precision"]),
            "mean_n_true": m(buckets["n_true"]), "mean_n_detected": m(buckets["n_det"]),
        })

    with open(out / "identifiability_map.json", "w") as fh:
        json.dump({"seeds": seeds_info, "cells": results, "raw": raw}, fh, indent=2)

    def fmt(x, f="{:.3f}"):
        return f.format(x) if (x is not None and not (isinstance(x, float) and np.isnan(x))) else "-"

    lines = [
        "# Identifiability Map Summary\n\n",
        f"n_seeds={n_seeds}, T={T}, dt={dt:.4f}, lambda0=5.0, sigma_J=0.06\n\n",
        "## Estimand\n\n",
        "`kappa` in `lambda_J(t) = lambda0 * exp(kappa * exc(t))`.\n\n",
        "## Three estimators per path\n\n",
        "- `k_true`: MLE using **true `exc`** and **true jump indicator** (sanity baseline)\n",
        "- `k_oracle`: MLE using **true `exc`** and **detected jumps** (isolates detection noise)\n",
        "- `k_ofi`: MLE using **observed OFI** and **detected jumps** (the real estimator)\n\n",
        "Attenuation = `k_ofi / k_oracle`. Predicted attenuation = `corr(exc, OFI)`.\n\n",
        "## Results\n\n",
        "| kappa | alpha | gran | k_true | k_oracle | k_ofi | cov_oracle | cov_ofi | att | corr | FP@0 | recall | n_det/n_true |\n",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    ]
    for r in results:
        att = fmt(r["attenuation"], "{:.2f}") if r["attenuation"] is not None else "-"
        fp = fmt(r["fp_ofi"], "{:.2f}") if r["fp_ofi"] is not None else "-"
        lines.append(
            f"| {r['kappa']:.1f} | {r['alpha_ratio']:.2f} | {r['granularity']} | "
            f"{r['mean_k_true']:+.3f} | {r['mean_k_oracle']:+.3f} | {r['mean_k_ofi']:+.3f} | "
            f"{r['coverage_oracle']:.2f} | {r['coverage_ofi']:.2f} | {att} | "
            f"{r['mean_corr_exc_ofi']:.2f} | {fp} | {fmt(r['mean_recall'], '{:.2f}')} | "
            f"{r['mean_n_detected']:.1f}/{r['mean_n_true']:.1f} |\n"
        )

    with open(out / "summary.md", "w") as fh:
        fh.writelines(lines)

    print("\n=== IDENTIFIABILITY MAP ===")
    for r in results:
        att = fmt(r["attenuation"], "{:.2f}") if r["attenuation"] is not None else "-"
        print(f"kappa={r['kappa']:.1f} alpha={r['alpha_ratio']:.2f} {r['granularity']}: "
              f"k_true={r['mean_k_true']:+.3f} k_or={r['mean_k_oracle']:+.3f} k_ofi={r['mean_k_ofi']:+.3f} "
              f"att={att} corr={r['mean_corr_exc_ofi']:.2f} "
              f"cov_or={r['coverage_oracle']:.2f} cov_ofi={r['coverage_ofi']:.2f} "
              f"rec={fmt(r['mean_recall'], '{:.2f}')} n_det={r['mean_n_detected']:.1f}/{r['mean_n_true']:.1f}")
    return results


if __name__ == "__main__":
    main()