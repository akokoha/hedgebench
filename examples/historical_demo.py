"""Hedge one short call along the February 2025 BTCUSDT price path.

Run from the repository root::

    uv run python examples/historical_demo.py

The script reads the 5-minute klines stored in ``data/raw``. Volatility is
estimated from January only and held fixed over February. The strike is the
first February open, and expiry is the last February open in the file, not
the next price after the month ends. The option premium comes from the model,
so the result is a hedging simulation on a historical path, not a tradable
profit. A summary table is printed and a comparison figure is saved to
``results/historical_demo.png``.
"""

from functools import partial
from pathlib import Path

import pandas as pd

from hedgebench.data import estimate_volatility, load_binance_klines
from hedgebench.engine import run_backtest
from hedgebench.metrics import plot_comparison, summarize_results
from hedgebench.strategies import band_delta_target, no_hedge_target, periodic_delta_target
from hedgebench.types import HedgingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
JANUARY = REPO_ROOT / "data" / "raw" / "BTCUSDT-5m-2025-01.zip"
FEBRUARY = REPO_ROOT / "data" / "raw" / "BTCUSDT-5m-2025-02.zip"
OUTPUT = REPO_ROOT / "results" / "historical_demo.png"

FEE_RATE = 0.0005  # 5 bps, an example value rather than a real exchange fee


def main() -> None:
    sigma = estimate_volatility(load_binance_klines(JANUARY))
    path = load_binance_klines(FEBRUARY)
    strike = float(path["spot"].iloc[0])
    config = HedgingConfig(strike=strike, sigma=sigma, fee_rate=FEE_RATE)

    strategies = {
        "no hedge": no_hedge_target,
        "hourly delta": partial(periodic_delta_target, every=12),
        "band 0.05": partial(band_delta_target, threshold=0.05),
    }
    results = {
        name: run_backtest(path, config, strategy, strategy_name=name)
        for name, strategy in strategies.items()
    }

    first, last = path["timestamp"].iloc[[0, -1]]
    print(f"Sigma from January: {sigma:.4f}")
    print(f"February path: {len(path)} prices from {first} to {last}")
    print(f"Strike: {strike:.2f}, expiry spot: {path['spot'].iloc[-1]:.2f}")
    summary = pd.DataFrame([summarize_results(result) for result in results.values()])
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"Saved {plot_comparison(results, OUTPUT).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
