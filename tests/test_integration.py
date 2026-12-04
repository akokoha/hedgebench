"""End-to-end checks of the real models, data, strategies and metrics in the engine."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hedgebench.data import estimate_volatility, load_binance_klines
from hedgebench.engine import SECONDS_PER_YEAR, run_backtest
from hedgebench.metrics import hedging_rmse, summarize_results
from hedgebench.models import bs_delta, bs_price, simulate_gbm
from hedgebench.strategies import band_delta_target, no_hedge_target, periodic_delta_target
from hedgebench.types import HedgingConfig

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
DT_YEARS = 5 / (365 * 24 * 60)


def gbm_path(prices):
    timestamps = pd.date_range("2025-01-01", periods=len(prices), freq="5min", tz="UTC")
    return pd.DataFrame({"timestamp": timestamps, "spot": prices})


@pytest.fixture
def path():
    prices = simulate_gbm(
        s0=100.0, mu=0.0, sigma=0.6, n_steps=288, dt_years=DT_YEARS, n_paths=1, seed=524
    )[0]
    return gbm_path(prices)


def test_premium_and_delta_come_from_models(path):
    result = run_backtest(path, HedgingConfig(100.0, 0.6), no_hedge_target)
    h = result.history
    tau = (h["timestamp"].iloc[-1] - h["timestamp"]).dt.total_seconds() / SECONDS_PER_YEAR
    assert result.initial_premium == pytest.approx(bs_price(100.0, 100.0, tau.iloc[0], 0.6))
    for i in (0, 100, len(h) - 2):
        assert h["delta"].iloc[i] == pytest.approx(bs_delta(h["spot"].iloc[i], 100.0, tau.iloc[i], 0.6))
        assert h["option_value"].iloc[i] == pytest.approx(bs_price(h["spot"].iloc[i], 100.0, tau.iloc[i], 0.6))


def test_no_hedge_only_pays_payoff(path):
    config = HedgingConfig(strike=100.0, sigma=0.6, fee_rate=0.001)
    result = run_backtest(path, config, no_hedge_target, strategy_name="no hedge")
    payoff = max(path["spot"].iloc[-1] - 100.0, 0.0)
    assert result.hedging_error == pytest.approx(result.initial_premium - payoff)
    assert summarize_results(result)["trade_count"] == 0


def test_periodic_rebalances_on_schedule(path):
    config = HedgingConfig(strike=100.0, sigma=0.6)
    strategy = partial(periodic_delta_target, every=12)
    h = run_backtest(path, config, strategy).history
    n = len(path) - 1
    decided = h.index[h["target_position"].notna()]
    assert list(decided) == list(range(0, n - 1, 12))
    # Trades before expiry happen only on the step after a decision.
    traded = h.index[(h["trade_qty"] != 0) & (h.index < n)]
    assert set(traded) <= {step + 1 for step in decided}
    assert len(traded) > 0


def test_summary_matches_history(path):
    config = HedgingConfig(strike=100.0, sigma=0.6, fee_rate=0.0005)
    result = run_backtest(path, config, partial(band_delta_target, threshold=0.05))
    summary = summarize_results(result)
    h = result.history
    assert summary["hedging_error"] == h["equity"].iloc[-1]
    assert summary["total_fees"] == pytest.approx(h["cumulative_fees"].iloc[-1])
    assert summary["trade_count"] == int((h["trade_qty"] != 0).sum())
    assert summary["turnover"] * 0.0005 == pytest.approx(summary["total_fees"])


def test_fees_reduce_error_for_same_trades(path):
    strategy = partial(periodic_delta_target, every=6)
    free = run_backtest(path, HedgingConfig(100.0, 0.6, 0.0), strategy)
    costly = run_backtest(path, HedgingConfig(100.0, 0.6, 0.001), strategy)
    fees = costly.history["fee"].sum()
    assert fees > 0
    assert costly.hedging_error == pytest.approx(free.hedging_error - fees)


def test_frequent_hedging_beats_no_hedge():
    prices = simulate_gbm(
        s0=100.0, mu=0.0, sigma=0.6, n_steps=288, dt_years=DT_YEARS, n_paths=40, seed=524
    )
    config = HedgingConfig(100.0, 0.6)
    errors = {"none": [], "every step": []}
    for row in prices:
        path = gbm_path(row)
        errors["none"].append(run_backtest(path, config, no_hedge_target).hedging_error)
        errors["every step"].append(
            run_backtest(path, config, partial(periodic_delta_target, every=1)).hedging_error
        )
    rmse = {name: hedging_rmse(np.array(values)) for name, values in errors.items()}
    assert rmse["every step"] < 0.25 * rmse["none"]


def test_historical_february_replay():
    sigma = estimate_volatility(load_binance_klines(DATA / "BTCUSDT-5m-2025-01.zip"))
    february = load_binance_klines(DATA / "BTCUSDT-5m-2025-02.zip")
    strike = float(february["spot"].iloc[0])
    config = HedgingConfig(strike, sigma, fee_rate=0.0005)
    result = run_backtest(february, config, partial(periodic_delta_target, every=12))
    h = result.history
    assert len(h) == len(february)
    assert h["equity"].iloc[0] == 0.0
    assert h["position"].iloc[-1] == 0.0
    assert np.isfinite(h.drop(columns=["timestamp", "delta", "target_position"]).to_numpy()).all()
    assert result.hedging_error == h["cash"].iloc[-1]
