"""End-to-end checks of real strategies and metrics running through the engine."""

import sys
from functools import partial
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from hedgebench.engine import run_backtest
from hedgebench.metrics import summarize_results
from hedgebench.strategies import band_delta_target, no_hedge_target, periodic_delta_target
from hedgebench.types import HedgingConfig


@pytest.fixture(autouse=True)
def pricing(monkeypatch):
    # Until models.py is merged, price with a clipped linear delta and a
    # constant time value. Remove this fixture once the real module exists.
    try:
        import hedgebench.models  # noqa: F401
    except ModuleNotFoundError:
        models = ModuleType("hedgebench.models")
        models.bs_price = lambda spot, strike, tau, sigma, **kw: max(spot - strike, 0.0) + 1.0
        models.bs_delta = lambda spot, strike, tau, sigma, **kw: min(
            max(0.5 + (spot - strike) / 100.0, 0.0), 1.0
        )
        monkeypatch.setitem(sys.modules, "hedgebench.models", models)


@pytest.fixture
def path():
    rng = np.random.default_rng(524)
    steps = rng.normal(0.0, 0.01, size=288)
    spot = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))
    timestamps = pd.date_range("2025-02-01", periods=spot.size, freq="5min", tz="UTC")
    return pd.DataFrame({"timestamp": timestamps, "spot": spot})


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
