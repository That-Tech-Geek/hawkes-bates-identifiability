"""Run the core factorial grid and write the identifiability map."""
import itertools
import json
from pathlib import Path

from .seeding     import main as seed_main
from .simulator   import run_cell
from .inference   import paired_percentile_bootstrap, sign_flip_test, holm


def main(out_dir="results", n_seeds=3, T=0.5, dt=1.0 / 390.0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    seeds_info = seed_main(str(out / "seeds.json"))

    grid = {
        "kappa":       [0.0, 0.5, 1.0],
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
        diffs = []
        for s in range(n_seeds):
            seed = (
                100000 * int(round(kappa * 100))
                + 1000 * int(round(alpha_ratio * 100))
                + (0 if gran == "L2" else 100)
                + s
            )
            r = run_cell(kappa, alpha_ratio, gran, seed=seed, T=T, dt=dt)
            raw.append(r)
            diffs.append(r["kappa_hat"] - r["kappa"])

        ci, mean_bias = paired_percentile_bootstrap(diffs, n_boot=500, seed=42)
        pval          = sign_flip_test(diffs, n_boot=500, seed=43)

        results.append({
            "kappa":       kappa,
            "alpha_ratio": alpha_ratio,
            "granularity": gran,
            "n_seeds":     n_seeds,
            "mean_bias":   mean_bias,
            "ci95_low":    ci[0],
            "ci95_high":   ci[1],
            "sign_flip_p": pval,
        })

    adj = holm([r["sign_flip_p"] for r in results])
    for r, a in zip(results, adj):
        r["holm_p"] = float(a)

    with open(out / "identifiability_map.json", "w") as fh:
        json.dump({"seeds": seeds_info, "cells": results, "raw": raw}, fh, indent=2)

    print("\n=== IDENTIFIABILITY MAP ===")
    for r in results:
        print(
            f"kappa={r['kappa']:.2f} alpha={r['alpha_ratio']:.2f} "
            f"{r['granularity']}: bias={r['mean_bias']:+.4f} "
            f"CI=[{r['ci95_low']:+.4f},{r['ci95_high']:+.4f}] "
            f"p={r['sign_flip_p']:.3f} holm={r['holm_p']:.3f}"
        )

    return results


if __name__ == "__main__":
    main()