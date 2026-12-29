"""Run the core factorial grid and write the identifiability map."""
import itertools
import json
from pathlib import Path

import numpy as np

from .seeding     import main as seed_main
from .simulator   import run_cell
from .inference   import paired_percentile_bootstrap, sign_flip_test, holm


def main(out_dir="results", n_seeds=8, T=1.0, dt=1.0 / 390.0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_info = seed_main(str(out / "seeds.json"))

    grid = {"kappa": [0.0, 0.5, 1.0], "alpha_ratio": [0.5, 0.95], "granularity": ["L2", "L3"]}
    cells = list(itertools.product(grid["kappa"], grid["alpha_ratio"], grid["granularity"]))

    results, raw = [], []

    for ci_idx, (kappa, alpha_ratio, gran) in enumerate(cells):
        print(f"[{ci_idx+1}/{len(cells)}] kappa={kappa} alpha={alpha_ratio} gran={gran}", flush=True)
        k_or, k_of, b_or, b_of = [], [], [], []
        c_or, c_of, fp_or, fp_of = [], [], [], []
        nd, nt = [], []

        for s in range(n_seeds):
            seed = (100000 * int(round(kappa * 100))
                    + 1000 * int(round(alpha_ratio * 100))
                    + (0 if gran == "L2" else 100) + s)
            r = run_cell(kappa, alpha_ratio, gran, seed=seed, T=T, dt=dt)
            raw.append(r)
            k_or.append(r["khat_oracle"]); k_of.append(r["khat_ofi"])
            b_or.append(r["khat_oracle"] - r["kappa"]); b_of.append(r["khat_ofi"] - r["kappa"])
            c_or.append(r["covers_oracle"]); c_of.append(r["covers_ofi"])
            fp_or.append(r["fp_oracle"]); fp_of.append(r["fp_ofi"])
            nd.append(r["n_jumps_detected"]); nt.append(r["n_jumps_true"])

        mo = float(np.mean(k_or)); mf = float(np.mean(k_of))
        ci_o, bias_o = paired_percentile_bootstrap(b_or, n_boot=500, seed=42)
        ci_f, bias_f = paired_percentile_bootstrap(b_of, n_boot=500, seed=43)
        att = (mf / mo) if abs(mo) > 0.05 else None

        results.append({
            "kappa": kappa, "alpha_ratio": alpha_ratio, "granularity": gran,
            "n_seeds": n_seeds,
            "mean_khat_oracle": mo, "mean_khat_ofi": mf,
            "bias_oracle": bias_o, "bias_ofi": bias_f,
            "ci_oracle_low": ci_o[0], "ci_oracle_high": ci_o[1],
            "ci_ofi_low": ci_f[0], "ci_ofi_high": ci_f[1],
            "coverage_oracle": float(np.mean(c_or)), "coverage_ofi": float(np.mean(c_of)),
            "fp_oracle": float(np.mean(fp_or)) if kappa == 0.0 else None,
            "fp_ofi": float(np.mean(fp_of)) if kappa == 0.0 else None,
            "attenuation": att,
            "mean_n_true": float(np.mean(nt)), "mean_n_detected": float(np.mean(nd)),
        })

    with open(out / "identifiability_map.json", "w") as fh:
        json.dump({"seeds": seeds_info, "cells": results, "raw": raw}, fh, indent=2)

    lines = ["# Identifiability Map Summary\n\n",
             f"n_seeds={n_seeds}, T={T}, dt={dt:.4f}\n\n",
             "## Estimand\n\n",
             "kappa in `lambda_J(t) = lambda0 * exp(kappa * exc(t))`\n\n",
             "## Results\n\n",
             "| kappa | alpha | gran | khat_oracle | khat_OFI | attenuation | cov_or | cov_OFI | FP@0 | n_det/n_true |\n",
             "|---|---|---|---|---|---|---|---|---|---|\n"]
    for r in results:
        att = f"{r['attenuation']:.2f}" if r['attenuation'] is not None else "-"
        fp = f"{r['fp_ofi']:.2f}" if r['fp_ofi'] is not None else "-"
        lines.append(
            f"| {r['kappa']:.1f} | {r['alpha_ratio']:.2f} | {r['granularity']} | "
            f"{r['mean_khat_oracle']:+.3f} | {r['mean_khat_ofi']:+.3f} | {att} | "
            f"{r['coverage_oracle']:.2f} | {r['coverage_ofi']:.2f} | {fp} | "
            f"{r['mean_n_detected']:.1f}/{r['mean_n_true']:.1f} |\n"
        )
    with open(out / "summary.md", "w") as fh:
        fh.writelines(lines)

    print("\n=== IDENTIFIABILITY MAP ===")
    for r in results:
        att = f"{r['attenuation']:.2f}" if r['attenuation'] is not None else "-"
        print(f"kappa={r['kappa']:.1f} alpha={r['alpha_ratio']:.2f} {r['granularity']}: "
              f"k_or={r['mean_khat_oracle']:+.3f} k_ofi={r['mean_khat_ofi']:+.3f} "
              f"att={att} cov_or={r['coverage_oracle']:.2f} cov_ofi={r['coverage_ofi']:.2f} "
              f"n_det={r['mean_n_detected']:.1f}/{r['mean_n_true']:.1f}")
    return results


if __name__ == "__main__":
    main()