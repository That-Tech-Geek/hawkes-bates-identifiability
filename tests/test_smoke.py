"""Smoke test: import everything and run one tiny cell."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulator import run_cell


def test_smoke():
    r = run_cell(
        kappa=0.0,
        alpha_ratio=0.5,
        granularity="L2",
        seed=1,
        T=0.1,
        dt=1.0 / 390.0,
    )
    assert "kappa_hat" in r
    assert r["n_events"] >= 0
    print("smoke ok:", r)


if __name__ == "__main__":
    test_smoke()