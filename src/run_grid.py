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

    grid = {
        "kappa":       [0.0, 1.0, 2.0],
        "alpha_ratio": [0.5, 0.95],
        "granularity": ["L2", "L3"],
    }

    cells = list(itertools.product(
        grid["kappa"],
        grid["alpha_ratio"],
        grid["granularity"],
    ))

    results = []
    raw     = []

    for (kappa, alpha_ratio, gran) in cells:
        kappas_hat = []
        biases = []
        coverages = []
        fps = []
        n_detected_list = []
        n_true_list = []

        for s in range(n_seeds):
            seed = (
                100000 * int(round(kappa * 100))
                + 1000 * int(round(alpha_ratio * 100))
                + (0 if gran == "L2" else 100)
                + s
            )
            r = run_cell(kappa, alpha_ratio, gran, seed=seed, T=T, dt=dt)
            raw.append(r)
            kappas_hat.append(r["kappa_hat"])
            biases.append(r["kappa_hat"] - r["kappa"])
            coverages.append(r["covers"])
            fps.append(r["fp_at_zero"])
            n_detected_list.append(r["n_jumps_detected"])
            n_true_list.append(r["n_jumps_true"])

        ci, mean_bias = paired_percentile_bootstrap(biases, n_boot=500, seed=42)
        pval = sign_flip_test(biases, n_boot=500, seed=43)

        results.append({
            "kappa":             kappa,
            "alpha_ratio":       alpha_ratio,
            "granularity":       gran,
            "n_seeds":           n_seeds,
            "mean_kappa_hat":    float(np.mean(kappas_hat)),
            "mean_bias":         mean_bias,
            "ci95_low":          ci[0],
            "ci95_high":         ci[1],
            "sign_flip_p":       pval,
            "coverage_rate":     float(np.mean(coverages)),
            "fp_rate_at_zero":   float(np.mean(fps)) if kappa == 0.0 else None,
            "mean_n_true":       float(np.mean(n_true_list)),
            "mean_n_detected":   float(np.mean(n_detected_list)),
        })

    adj = holm([r["sign_flip_p"] for r in results])
    for r, a in zip(results, adj):
        r["holm_p"] = float(a)

    with open(out / "identifiability_map.json", "w") as fh:
        json.dump({"seeds": seeds_info, "cells": results, "raw": raw}, fh, indent=2)

    # Write summary markdown
    lines = []
    lines.append("# Identifiability Map Summary\n\n")
    lines.append(f"n_seeds={n_seeds}, T={T}, dt={dt:.4f}\n\n")
    lines.append("| kappa | alpha | gran | khat | bias | CI (bias) | cov | FP@0 | n_det/n_true |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|\n")
    for r in results:
        fp = f"{r['fp_rate_at_zero']:.2f}" if r['fp_rate_at_zero'] is not None else "-"
        lines.append(
            f"| {r['kappa']:.2f} | {r['alpha_ratio']:.2f} | {r['granularity']} | "
            f"{r['mean_kappa_hat']:+.3f} | {r['mean_bias']:+.3f} | "
            f"[{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] | "
            f"{r['coverage_rate']:.2f} | {fp} | "
            f"{r['mean_n_detected']:.1f}/{r['mean_n_true']:.1f} |\n"
        )

    with open(out / "summary.md", "w") as fh:
        fh.writelines(lines)

    print("\n=== IDENTIFIABILITY MAP ===")
    for r in results:
        print(
            f"kappa={r['kappa']:.2f} alpha={r['alpha_ratio']:.2f} "
            f"{r['granularity']}: "
            f"khat={r['mean_kappa_hat']:+.3f} "
            f"bias={r['mean_bias']:+.3f} "
            f"CI=[{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] "
            f"cov={r['coverage_rate']:.2f} "
            f"n_det={r['mean_n_detected']:.1f}/{r['mean_n_true']:.1f}"
        )

    return results


if __name__ == "__main__":
    main()