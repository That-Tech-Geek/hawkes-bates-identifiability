"""OHLCV seeding via yfinance. Calibrates stylized facts from NIFTY."""
import json
import math
from pathlib import Path


def fetch_ohlcv(symbol="^NSEI", period="1y", interval="1d"):
    try:
        import yfinance as yf
        df = yf.download(
            symbol,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if df is None or df.empty:
            return None
        return df
    except Exception as exc:
        print(f"yfinance unavailable: {exc}")
        return None


def calibrate_seeds(df):
    import numpy as np

    fallback = {
        "source": "fallback",
        "symbol": "NIFTY",
        "n_obs": 0,
        "daily_vol": 0.012,
        "jump_intensity_per_day": 0.02,
        "tick_size": 0.05,
        "mean_level": 22000.0,
        "note": "yfinance unavailable; using defaults",
    }

    if df is None or getattr(df, "empty", True):
        return fallback

    close = df["Close"]
    if hasattr(close, "ndim") and close.ndim > 1:
        close = close.iloc[:, 0]
    close = close.dropna().values

    if len(close) < 5:
        return fallback

    ret    = np.diff(np.log(close))
    abs_r  = np.abs(ret)
    bv     = (math.pi / 2.0) * np.mean(abs_r[:-1] * abs_r[1:]) if len(abs_r) > 2 else np.var(ret)
    rv     = np.mean(ret ** 2)
    jump_frac = max(0.0, 1.0 - bv / rv) if rv > 0 else 0.0

    thresh      = 4.0 * np.std(ret)
    jump_count  = int(np.sum(abs_r > thresh))
    n_days      = max(1, len(ret))

    return {
        "source": "yfinance",
        "symbol": "NIFTY",
        "n_obs": int(len(close)),
        "daily_vol": float(np.std(ret)),
        "mean_daily_logret": float(np.mean(ret)),
        "jump_intensity_per_day": float(jump_count / n_days),
        "jump_fraction_proxy": float(jump_frac),
        "tick_size": 0.05,
        "mean_level": float(np.mean(close)),
        "note": "seeded from yfinance OHLCV",
    }


def main(out_path):
    df    = fetch_ohlcv()
    seeds = calibrate_seeds(df)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(seeds, fh, indent=2)
    print(json.dumps(seeds, indent=2))
    return seeds


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "results/seeds.json")