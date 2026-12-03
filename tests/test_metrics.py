"""Hand-calculated metrics and a plotting check."""

import numpy as np
import pandas as pd
import pytest

from hedgebench.metrics import hedging_rmse, plot_comparison, summarize_results
from hedgebench.types import BacktestResult
import matplotlib.pyplot as plt


@pytest.fixture
def result():
    # Buy 0.5 at 100, then liquidate at 110, paying 1% fees and a payoff of 10.
    history = pd.DataFrame({
        "timestamp": pd.date_range("2025-02-01", periods=3, freq="5min", tz="UTC"),
        "spot": [100.0, 100.0, 110.0],
        "equity": [0.0, -0.5, 3.95],
        "position": [0.0, 0.5, 0.0],
        "trade_qty": [0.0, 0.5, -0.5],
        "fee": [0.0, 0.5, 0.55],
        "cumulative_fees": [0.0, 0.5, 1.05],
    })
    return BacktestResult(history, 10.0, 3.95, "manual")


@pytest.mark.parametrize(
    ("errors", "expected"),
    [([-3.0, 4.0], np.sqrt(12.5)), ([0.0, 0.0], 0.0), ([-2.5], 2.5)],
)
def test_rmse(errors, expected):
    assert hedging_rmse(np.array(errors)) == pytest.approx(expected)


@pytest.mark.parametrize("errors", [[], 1.0, [[1.0, 2.0]], [np.nan], [np.inf], [-np.inf]])
def test_rmse_invalid_input(errors):
    with pytest.raises(ValueError):
        hedging_rmse(np.asarray(errors))


def test_summary(result):
    assert summarize_results(result) == {
        "strategy_name": "manual",
        "initial_premium": 10.0,
        "hedging_error": 3.95,
        "total_fees": pytest.approx(1.05),
        "trade_count": 2,
        "turnover": pytest.approx(105.0),
    }


def test_summary_no_trades(result):
    result.history[["trade_qty", "fee"]] = 0.0
    summary = summarize_results(result)
    assert summary["trade_count"] == 0
    assert summary["total_fees"] == 0.0
    assert summary["turnover"] == 0.0


def test_plot_comparison(result, tmp_path):
    other_history = result.history.copy()
    other_history[["equity", "position", "cumulative_fees"]] = 0.0
    other = BacktestResult(other_history, 10.0, 0.0, "unhedged")
    before = plt.get_fignums()
    output = tmp_path / "plots" / "comparison.png"
    assert plot_comparison({"hedged": result, "unhedged": other}, output) == output
    assert output.stat().st_size > 0
    assert plt.get_fignums() == before
