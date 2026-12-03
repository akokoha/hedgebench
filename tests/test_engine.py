"""Accounting and replay-timing tests for the engine."""

import sys
from functools import partial
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from hedgebench.engine import execute_trade, run_backtest, settle_option
from hedgebench.types import HedgingConfig


def stub_price(spot, strike, tau, sigma, rate=0.0, option_type="call"):
    return max(spot - strike, 0.0) + 1.0


def stub_delta(spot, strike, tau, sigma, rate=0.0, option_type="call"):
    return min(max(0.5 + (spot - strike) / 100.0, 0.0), 1.0)


@pytest.fixture(autouse=True)
def stub_models(monkeypatch):
    # Simple stand-in for A's pricing so accounting can be checked by hand.
    # Integration tests use the real hedgebench.models.
    models = ModuleType("hedgebench.models")
    models.bs_price = stub_price
    models.bs_delta = stub_delta
    monkeypatch.setitem(sys.modules, "hedgebench.models", models)


def make_path(spots):
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-02-01", periods=len(spots), freq="5min", tz="UTC"),
        "spot": spots,
    })


def always(target, step, delta, position):
    return target


def follow_delta(step, delta, position):
    return delta


class Recorder:
    def __init__(self, targets):
        self.targets = targets
        self.calls = []

    def __call__(self, step, delta, position):
        self.calls.append((step, delta, position))
        return self.targets[step]


def test_trade_hand_example():
    cash, position, fee = execute_trade(10.0, 0.0, 0.5, 100.0, 0.01)
    assert cash == pytest.approx(-40.5)
    assert position == 0.5
    assert fee == pytest.approx(0.5)


def test_settle_hand_example():
    final_cash, fee = settle_option(-40.5, 0.5, 110.0, 100.0, 0.01)
    assert fee == pytest.approx(0.55)
    assert final_cash == pytest.approx(3.95)


def test_trade_signs():
    cash, position, fee = execute_trade(0.0, 0.0, 0.25, 100.0, 0.0)
    assert (cash, position, fee) == pytest.approx((-25.0, 0.25, 0.0))
    cash, position, fee = execute_trade(0.0, 0.75, 0.25, 100.0, 0.01)
    assert (cash, position, fee) == pytest.approx((49.5, 0.25, 0.5))


def test_trade_zero_fee():
    cash, position, fee = execute_trade(5.0, 0.2, 0.7, 40.0, 0.0)
    assert fee == 0.0
    assert cash == pytest.approx(5.0 - 0.5 * 40.0)


def test_trade_unchanged_target():
    assert execute_trade(7.0, 0.3, 0.3, 120.0, 0.01) == (7.0, 0.3, 0.0)


def test_settle_out_of_the_money():
    final_cash, fee = settle_option(-80.0, 1.0, 90.0, 100.0, 0.0)
    assert fee == 0.0
    assert final_cash == pytest.approx(10.0)


def test_settle_without_position():
    final_cash, fee = settle_option(12.0, 0.0, 130.0, 100.0, 0.01)
    assert fee == 0.0
    assert final_cash == pytest.approx(-18.0)


@pytest.mark.parametrize(
    "args",
    [
        (np.nan, 0.0, 0.5, 100.0, 0.0),
        (0.0, np.inf, 0.5, 100.0, 0.0),
        (0.0, 0.0, np.nan, 100.0, 0.0),
        (0.0, 0.0, 0.5, 0.0, 0.0),
        (0.0, 0.0, 0.5, -1.0, 0.0),
        (0.0, 0.0, 0.5, 100.0, 1.0),
        (0.0, 0.0, 0.5, 100.0, -0.01),
    ],
)
def test_trade_invalid_input(args):
    with pytest.raises(ValueError):
        execute_trade(*args)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 0.5, 100.0, 0.0, 0.0),
        (0.0, 0.5, 100.0, np.nan, 0.0),
        (0.0, 0.5, 0.0, 100.0, 0.0),
        (0.0, 0.5, 100.0, 100.0, 1.0),
    ],
)
def test_settle_invalid_input(args):
    with pytest.raises(ValueError):
        settle_option(*args)


def test_backtest_hand_example():
    # Premium 1 at 100. The 0.5 target from step 0 fills at 100 on step 1,
    # the repeated 0.5 target from step 1 trades nothing on step 2, and the
    # hedge is closed at 110 with a payoff of 10.
    path = make_path([100.0, 100.0, 105.0, 110.0])
    config = HedgingConfig(strike=100.0, sigma=0.2, fee_rate=0.01)
    result = run_backtest(path, config, follow_delta, strategy_name="delta")
    h = result.history

    assert result.initial_premium == pytest.approx(1.0)
    assert result.strategy_name == "delta"
    assert list(h["delta"].iloc[:3]) == pytest.approx([0.5, 0.5, 0.55])
    assert np.isnan(h["delta"].iloc[3])
    assert list(h["target_position"].iloc[:2]) == pytest.approx([0.5, 0.5])
    assert h["target_position"].iloc[2:].isna().all()
    assert list(h["position"]) == pytest.approx([0.0, 0.5, 0.5, 0.0])
    assert list(h["trade_qty"]) == pytest.approx([0.0, 0.5, 0.0, -0.5])
    assert list(h["fee"]) == pytest.approx([0.0, 0.5, 0.0, 0.55])
    assert list(h["cumulative_fees"]) == pytest.approx([0.0, 0.5, 0.5, 1.05])
    assert list(h["cash"]) == pytest.approx([1.0, -49.5, -49.5, -49.5 + 55.0 - 0.55 - 10.0])
    assert list(h["option_value"]) == pytest.approx([1.0, 1.0, 6.0, 0.0])
    assert list(h["equity"]) == pytest.approx([0.0, -0.5, -3.0, -5.05])
    assert result.hedging_error == pytest.approx(-5.05)


def test_history_columns_and_length():
    path = make_path([100.0, 101.0, 99.0, 102.0, 98.0])
    result = run_backtest(path, HedgingConfig(100.0, 0.2), follow_delta)
    assert list(result.history.columns) == [
        "timestamp", "spot", "delta", "target_position", "position", "cash",
        "option_value", "equity", "trade_qty", "fee", "cumulative_fees",
    ]
    assert len(result.history) == len(path)
    pd.testing.assert_series_equal(result.history["timestamp"], path["timestamp"])


def test_initial_and_terminal_rows():
    path = make_path([100.0, 103.0, 97.0, 104.0, 108.0])
    result = run_backtest(path, HedgingConfig(100.0, 0.2, 0.001), follow_delta)
    first, last = result.history.iloc[0], result.history.iloc[-1]
    assert first["position"] == 0.0
    assert first["cash"] == result.initial_premium
    assert first["equity"] == 0.0
    assert last["position"] == 0.0
    assert last["option_value"] == 0.0
    assert last["cash"] == result.hedging_error
    assert last["equity"] == result.hedging_error
    assert last["cumulative_fees"] == pytest.approx(result.history["fee"].sum())


def test_one_step_execution_delay():
    strategy = Recorder({0: 0.4, 1: None, 2: 0.9, 3: None})
    path = make_path([100.0, 110.0, 120.0, 130.0, 140.0, 150.0])
    h = run_backtest(path, HedgingConfig(100.0, 0.2), strategy).history

    # Orders fill one step later, at that step's price.
    assert list(h["trade_qty"]) == pytest.approx([0.0, 0.4, 0.0, 0.5, 0.0, -0.9])
    assert h["cash"].iloc[1] == pytest.approx(1.0 - 0.4 * 110.0)
    assert h["cash"].iloc[3] == pytest.approx(1.0 - 0.4 * 110.0 - 0.5 * 130.0)
    # The strategy sees the position after this step's execution.
    assert [call[2] for call in strategy.calls] == pytest.approx([0.0, 0.4, 0.4, 0.9])


def test_strategy_not_called_near_expiry():
    strategy = Recorder({0: 1.0, 1: 1.0, 2: 1.0})
    path = make_path([100.0, 100.0, 100.0, 100.0, 100.0])
    h = run_backtest(path, HedgingConfig(100.0, 0.2), strategy).history
    assert [call[0] for call in strategy.calls] == [0, 1, 2]
    assert h["target_position"].iloc[3:].isna().all()
    assert h["trade_qty"].iloc[4] == pytest.approx(-1.0)


def test_unchanged_target_trades_nothing():
    path = make_path([100.0, 102.0, 98.0, 101.0])
    h = run_backtest(path, HedgingConfig(100.0, 0.2, 0.01), partial(always, 0.0)).history
    assert (h["trade_qty"] == 0.0).all()
    assert (h["fee"] == 0.0).all()


def test_settlement_charged_once():
    path = make_path([100.0, 100.0, 120.0])
    config = HedgingConfig(100.0, 0.2, fee_rate=0.01)
    result = run_backtest(path, config, partial(always, 1.0))
    # Buy 1 at 100 with fee 1, sell 1 at 120 with fee 1.2, pay payoff 20.
    expected = 1.0 - 100.0 - 1.0 + 120.0 - 1.2 - 20.0
    assert result.hedging_error == pytest.approx(expected)
    assert result.history["fee"].sum() == pytest.approx(2.2)


def test_no_lookahead():
    config = HedgingConfig(100.0, 0.2, fee_rate=0.001)
    base = make_path([100.0, 104.0, 98.0, 103.0, 96.0, 101.0])
    changed = base.copy()
    changed.loc[3:, "spot"] = [140.0, 60.0, 130.0]
    a = run_backtest(base, config, follow_delta).history
    b = run_backtest(changed, config, follow_delta).history
    pd.testing.assert_frame_equal(a.iloc[:3], b.iloc[:3])


def test_path_not_modified():
    path = make_path([100.0, 101.0, 99.0, 102.0])
    original = path.copy()
    run_backtest(path, HedgingConfig(100.0, 0.2, 0.01), follow_delta)
    pd.testing.assert_frame_equal(path, original)


@pytest.mark.parametrize("target", [-0.1, 1.5, np.nan, np.inf, "0.5", True])
def test_invalid_target(target):
    path = make_path([100.0, 101.0, 102.0])
    with pytest.raises(ValueError):
        run_backtest(path, HedgingConfig(100.0, 0.2), partial(always, target))


def test_invalid_path():
    good = make_path([100.0, 101.0, 102.0])
    config = HedgingConfig(100.0, 0.2)
    bad_paths = [
        good.iloc[:2],
        good.drop(columns="spot"),
        good.assign(spot=[100.0, np.nan, 102.0]),
        good.assign(spot=[100.0, 0.0, 102.0]),
        good.assign(timestamp=good["timestamp"].iloc[[0, 0, 2]].reset_index(drop=True)),
        good.assign(timestamp=good["timestamp"].iloc[[0, 2, 1]].reset_index(drop=True)),
        good.assign(timestamp=good["timestamp"].dt.tz_localize(None)),
    ]
    for path in bad_paths:
        with pytest.raises(ValueError):
            run_backtest(path, config, follow_delta)
