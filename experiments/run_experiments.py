"""Run the three required HedgeBench experiments.

Run from the repository root::

    uv run python experiments/run_experiments.py \
        --n-paths 500 --seed 524 --output results

Experiments
-----------
frequency
    The same batch of GBM paths with zero fees. Only the periodic strategy's
    decision interval ``every`` changes.
cost
    The same batch of paths. Fee rate, rebalancing interval and band
    threshold change over a small fixed grid.
historical
    Sigma is estimated from the January 2025 BTCUSDT 5-minute opens and held
    fixed over February. The three strategies are compared on that path.

Every run writes ``config.json`` with all parameters, the seed and the number
of paths, plus one folder per experiment with per-path results, a summary
table and figures. Full histories are saved only for a few showcase paths.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Allow plotting without a display, including in CI.
import matplotlib.pyplot as plt

from hedgebench.data import estimate_volatility, load_binance_klines
from hedgebench.engine import run_backtest
from hedgebench.metrics import hedging_rmse, plot_comparison, summarize_results
from hedgebench.models import simulate_gbm
from hedgebench.strategies import (
    band_delta_target,
    no_hedge_target,
    periodic_delta_target,
)
from hedgebench.types import HedgingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw"
JANUARY_FILE = DATA_DIR / "BTCUSDT-5m-2025-01.zip"
FEBRUARY_FILE = DATA_DIR / "BTCUSDT-5m-2025-02.zip"

# Simulation defaults from spec v1.3, Section 8.
S0 = 100.0
STRIKE = 100.0
MU = 0.0
SIGMA = 0.6
MATURITY_DAYS = 7
STEP_MINUTES = 5
N_STEPS = MATURITY_DAYS * 24 * 60 // STEP_MINUTES  # 2016
DT_YEARS = STEP_MINUTES / (365 * 24 * 60)
PATH_START = pd.Timestamp("2025-01-01T00:00:00Z")

# Strategy and cost grids. The cost grid is deliberately small, not a search.
FREQUENCY_EVERY = (1, 6, 12, 48)  # 5 min, 30 min, 1 h, 4 h
FEE_RATES = (0.0, 0.0001, 0.0005, 0.001)  # 0, 1, 5, 10 bps
COST_EVERY = (1, 12, 48)
COST_THRESHOLDS = (0.0, 0.05, 0.10)  # in underlying units

# Historical demo.
HISTORICAL_FEE_RATE = 0.0005  # 5 bps, an experiment parameter
HISTORICAL_EVERY = 12
HISTORICAL_THRESHOLD = 0.05

DEFAULT_N_PATHS = 500
DEFAULT_SEED = 524
DEFAULT_SHOWCASE_PATHS = 1
EXPERIMENTS = ("frequency", "cost", "historical")


def periodic_spec(every: int) -> dict:
    """Return a named periodic strategy bound to ``every``."""
    return {
        "strategy": f"periodic_every_{every}",
        "kind": "periodic",
        "every": every,
        "threshold": np.nan,
        "func": partial(periodic_delta_target, every=every),
    }


def band_spec(threshold: float) -> dict:
    """Return a named band strategy bound to ``threshold``."""
    return {
        "strategy": f"band_{threshold:.2f}",
        "kind": "band",
        "every": np.nan,
        "threshold": threshold,
        "func": partial(band_delta_target, threshold=threshold),
    }


def no_hedge_spec() -> dict:
    """Return the unhedged baseline strategy."""
    return {
        "strategy": "no_hedge",
        "kind": "no_hedge",
        "every": np.nan,
        "threshold": np.nan,
        "func": no_hedge_target,
    }


def frequency_strategies() -> list[dict]:
    """Strategies compared in the frequency experiment."""
    return [periodic_spec(every) for every in FREQUENCY_EVERY]


def cost_strategies() -> list[dict]:
    """Strategies compared at every fee rate in the cost experiment."""
    return [periodic_spec(every) for every in COST_EVERY] + [
        band_spec(threshold) for threshold in COST_THRESHOLDS
    ]


def historical_strategies() -> list[dict]:
    """Strategies compared on the February 2025 BTC path."""
    return [
        no_hedge_spec(),
        periodic_spec(HISTORICAL_EVERY),
        band_spec(HISTORICAL_THRESHOLD),
    ]


def path_frame(prices: np.ndarray, start: pd.Timestamp = PATH_START) -> pd.DataFrame:
    """Turn one simulated price row into the engine's path format.

    Timestamps start at ``start`` and are ``STEP_MINUTES`` apart, matching
    ``DT_YEARS`` under the 365-day year used by the engine.
    """
    timestamps = pd.date_range(start, periods=len(prices), freq=f"{STEP_MINUTES}min")
    return pd.DataFrame(
        {"timestamp": timestamps, "spot": np.asarray(prices, dtype=float)}
    )


def run_batch(
    paths: np.ndarray,
    strategies: list[dict],
    fee_rates: tuple[float, ...],
    n_showcase: int,
    output_dir: Path,
) -> pd.DataFrame:
    """Run every strategy and fee rate on every path.

    Returns one row per (path, fee rate, strategy) with the
    ``summarize_results`` fields. Full histories are written only for the
    first ``n_showcase`` paths.
    """
    rows = []
    for path_index, prices in enumerate(paths):
        frame = path_frame(prices)
        for fee_rate in fee_rates:
            config = HedgingConfig(strike=STRIKE, sigma=SIGMA, fee_rate=fee_rate)
            showcase = {}
            for spec in strategies:
                result = run_backtest(
                    frame, config, spec["func"], strategy_name=spec["strategy"]
                )
                rows.append(
                    {
                        "path": path_index,
                        "fee_rate": fee_rate,
                        "kind": spec["kind"],
                        "every": spec["every"],
                        "threshold": spec["threshold"],
                        **summarize_results(result),
                    }
                )
                if path_index < n_showcase:
                    showcase[spec["strategy"]] = result
            if showcase:
                save_showcase(showcase, output_dir, path_index, fee_rate)
    return pd.DataFrame(rows)


def save_showcase(
    results: dict, output_dir: Path, path_index: int, fee_rate: float
) -> None:
    """Write full histories and a comparison plot for one showcase path."""
    tag = f"path{path_index}_fee{fee_rate * 1e4:g}bps"
    for name, result in results.items():
        result.history.to_csv(output_dir / f"history_{tag}_{name}.csv", index=False)
    plot_comparison(results, output_dir / f"showcase_{tag}.png")


def summarize_batch(per_path: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-path rows into one row per (fee rate, strategy)."""
    rows = []
    for (fee_rate, strategy), group in per_path.groupby(
        ["fee_rate", "strategy_name"], sort=False
    ):
        errors = group["hedging_error"].to_numpy(dtype=float)
        first = group.iloc[0]
        rows.append(
            {
                "fee_rate": fee_rate,
                "fee_bps": fee_rate * 1e4,
                "strategy": strategy,
                "kind": first["kind"],
                "every": first["every"],
                "threshold": first["threshold"],
                "n_paths": len(group),
                "rmse": hedging_rmse(errors),
                "mean_error": float(errors.mean()),
                "std_error": float(errors.std(ddof=1)) if len(errors) > 1 else np.nan,
                "mean_total_fees": float(group["total_fees"].mean()),
                "mean_trade_count": float(group["trade_count"].mean()),
                "mean_turnover": float(group["turnover"].mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_frequency(summary: pd.DataFrame, output_path: Path) -> Path:
    """Plot terminal-error RMSE against the rebalancing interval."""
    minutes = summary["every"].to_numpy(dtype=float) * STEP_MINUTES
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(minutes, summary["rmse"], marker="o")
    ax.set_xscale("log")
    ax.set_xticks(minutes, [f"{m:g}" for m in minutes])
    ax.set_xlabel("Rebalancing interval (minutes)")
    ax.set_ylabel("RMSE of terminal hedging error")
    ax.set_title(f"Zero fees, {int(summary['n_paths'].iloc[0])} GBM paths")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_cost(summary: pd.DataFrame, output_path: Path) -> Path:
    """Plot RMSE and mean total fees against the fee rate, per strategy."""
    fig, (ax_rmse, ax_fees) = plt.subplots(1, 2, figsize=(10, 4))
    for strategy, group in summary.groupby("strategy", sort=False):
        ax_rmse.plot(group["fee_bps"], group["rmse"], marker="o", label=strategy)
        ax_fees.plot(
            group["fee_bps"], group["mean_total_fees"], marker="o", label=strategy
        )
    ax_rmse.set_ylabel("RMSE of terminal hedging error")
    ax_fees.set_ylabel("Mean total fees")
    for ax in (ax_rmse, ax_fees):
        ax.set_xlabel("Fee rate (bps)")
        ax.grid(True, alpha=0.3)
    ax_fees.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_prices(path: pd.DataFrame, strike: float, output_path: Path) -> Path:
    """Plot the historical price path with the strike."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(path["timestamp"], path["spot"], linewidth=0.8, label="BTCUSDT open")
    ax.axhline(strike, color="gray", linestyle="--", linewidth=0.8, label="strike")
    ax.set_ylabel("Price (USDT)")
    ax.legend(fontsize="small")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_frequency(paths: np.ndarray, n_showcase: int, output_dir: Path) -> pd.DataFrame:
    """Frequency experiment: zero fees, vary ``every`` only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_path = run_batch(paths, frequency_strategies(), (0.0,), n_showcase, output_dir)
    summary = summarize_batch(per_path)
    per_path.to_csv(output_dir / "per_path.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    plot_frequency(summary, output_dir / "rmse_vs_interval.png")
    return summary


def run_cost(paths: np.ndarray, n_showcase: int, output_dir: Path) -> pd.DataFrame:
    """Cost experiment: vary fee rate, interval and threshold on fixed paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_path = run_batch(paths, cost_strategies(), FEE_RATES, n_showcase, output_dir)
    summary = summarize_batch(per_path)
    per_path.to_csv(output_dir / "per_path.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    plot_cost(summary, output_dir / "rmse_and_fees_vs_fee_rate.png")
    return summary


def run_historical(output_dir: Path) -> dict:
    """Historical demo: sigma from January, strategies replayed on February."""
    output_dir.mkdir(parents=True, exist_ok=True)
    january = load_binance_klines(JANUARY_FILE)
    february = load_binance_klines(FEBRUARY_FILE)
    sigma = estimate_volatility(january)
    strike = float(february["spot"].iloc[0])
    config = HedgingConfig(strike=strike, sigma=sigma, fee_rate=HISTORICAL_FEE_RATE)

    results = {}
    for spec in historical_strategies():
        result = run_backtest(
            february, config, spec["func"], strategy_name=spec["strategy"]
        )
        results[spec["strategy"]] = result
        result.history.to_csv(
            output_dir / f"history_{spec['strategy']}.csv", index=False
        )

    summary = pd.DataFrame([summarize_results(r) for r in results.values()])
    summary.to_csv(output_dir / "summary.csv", index=False)
    plot_comparison(results, output_dir / "comparison.png")
    plot_prices(february, strike, output_dir / "price.png")
    return {
        "sigma_from_january": sigma,
        "strike": strike,
        "fee_rate": HISTORICAL_FEE_RATE,
        "first_timestamp": str(february["timestamp"].iloc[0]),
        "expiry_timestamp": str(february["timestamp"].iloc[-1]),
        "n_prices": len(february),
    }


def build_config(args: argparse.Namespace) -> dict:
    """Collect every parameter of this run for ``config.json``."""
    return {
        "experiments": list(args.experiments),
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_showcase_paths": args.showcase_paths,
        "simulation": {
            "s0": S0,
            "strike": STRIKE,
            "mu": MU,
            "sigma": SIGMA,
            "maturity_days": MATURITY_DAYS,
            "step_minutes": STEP_MINUTES,
            "n_steps": N_STEPS,
            "dt_years": DT_YEARS,
            "path_start": str(PATH_START),
        },
        "frequency": {"every": list(FREQUENCY_EVERY), "fee_rate": 0.0},
        "cost": {
            "fee_rates": list(FEE_RATES),
            "every": list(COST_EVERY),
            "thresholds": list(COST_THRESHOLDS),
        },
        "historical": {
            "january_file": JANUARY_FILE.name,
            "february_file": FEBRUARY_FILE.name,
            "every": HISTORICAL_EVERY,
            "threshold": HISTORICAL_THRESHOLD,
            "fee_rate": HISTORICAL_FEE_RATE,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-paths", type=int, default=DEFAULT_N_PATHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--showcase-paths",
        type=int,
        default=DEFAULT_SHOWCASE_PATHS,
        help="number of paths whose full history is saved",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=EXPERIMENTS,
        default=list(EXPERIMENTS),
    )
    args = parser.parse_args(argv)
    if args.n_paths < 1:
        parser.error("--n-paths must be positive")
    if args.showcase_paths < 0:
        parser.error("--showcase-paths must be nonnegative")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the selected experiments and write all outputs."""
    args = parse_args(argv)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    config = build_config(args)

    if {"frequency", "cost"} & set(args.experiments):
        paths = simulate_gbm(
            s0=S0,
            mu=MU,
            sigma=SIGMA,
            n_steps=N_STEPS,
            dt_years=DT_YEARS,
            n_paths=args.n_paths,
            seed=args.seed,
        )
        n_showcase = min(args.showcase_paths, args.n_paths)
        if "frequency" in args.experiments:
            run_frequency(paths, n_showcase, output / "frequency")
        if "cost" in args.experiments:
            run_cost(paths, n_showcase, output / "cost")
    if "historical" in args.experiments:
        config["historical"].update(run_historical(output / "historical"))

    with open(output / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"Wrote results to {output.resolve()}")


if __name__ == "__main__":
    main()
