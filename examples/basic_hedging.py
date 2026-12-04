"""Hedge one short call on a simulated price path with three strategies.

Run from the repository root::

    uv run python examples/basic_hedging.py

No market data is needed. The script simulates one seven-day GBM path on a
five-minute grid, replays it with no hedge, an hourly delta hedge and a
0.05 band hedge, prints a summary table and saves a comparison figure to
``results/basic_hedging.png``.
"""

from functools import partial
from pathlib import Path

import pandas as pd

from hedgebench.engine import run_backtest
from hedgebench.metrics import plot_comparison, summarize_results
from hedgebench.models import simulate_gbm
from hedgebench.strategies import band_delta_target, no_hedge_target, periodic_delta_target
from hedgebench.types import HedgingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "results" / "basic_hedging.png"

S0 = 100.0
STRIKE = 100.0
SIGMA = 0.6
FEE_RATE = 0.0005  # 5 bps
STEP_MINUTES = 5
N_STEPS = 7 * 24 * 60 // STEP_MINUTES
DT_YEARS = STEP_MINUTES / (365 * 24 * 60)
SEED = 524


def simulated_path() -> pd.DataFrame:
    """Return one GBM path with UTC timestamps five minutes apart."""
    prices = simulate_gbm(
        s0=S0, mu=0.0, sigma=SIGMA, n_steps=N_STEPS, dt_years=DT_YEARS,
        n_paths=1, seed=SEED,
    )[0]
    timestamps = pd.date_range(
        "2025-01-01", periods=prices.size, freq=f"{STEP_MINUTES}min", tz="UTC"
    )
    return pd.DataFrame({"timestamp": timestamps, "spot": prices})


def main() -> None:
    path = simulated_path()
    config = HedgingConfig(strike=STRIKE, sigma=SIGMA, fee_rate=FEE_RATE)
    strategies = {
        "no hedge": no_hedge_target,
        "hourly delta": partial(periodic_delta_target, every=12),
        "band 0.05": partial(band_delta_target, threshold=0.05),
    }
    results = {
        name: run_backtest(path, config, strategy, strategy_name=name)
        for name, strategy in strategies.items()
    }

    summary = pd.DataFrame([summarize_results(result) for result in results.values()])
    print(f"Simulated path: {len(path)} prices, final spot {path['spot'].iloc[-1]:.2f}")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"Saved {plot_comparison(results, OUTPUT).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
