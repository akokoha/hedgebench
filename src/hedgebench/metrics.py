"""Metrics and plots for hedging results."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Allow plotting without a display, including in CI.
import matplotlib.pyplot as plt

from hedgebench.types import BacktestResult


def hedging_rmse(errors: np.ndarray) -> float:
    """Calculate RMSE from terminal errors across multiple price paths.

    Parameters
    ----------
    errors : numpy.ndarray
        One-dimensional array of terminal hedging errors in quote currency.
        Do not use the equity time series from a single path.

    Returns
    -------
    float
        Root mean squared error, in quote currency.

    Raises
    ------
    ValueError
        If errors is empty, not one-dimensional, or contains NaN or infinity.

    Examples
    --------
    >>> import numpy as np
    >>> from hedgebench.metrics import hedging_rmse
    >>> hedging_rmse(np.array([-3.0, 4.0]))
    3.5355339059327378
    """
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or errors.size == 0:
        raise ValueError("errors must be a nonempty one-dimensional array")
    if not np.isfinite(errors).all():
        raise ValueError("errors must contain only finite values")
    return float(np.sqrt(np.mean(errors ** 2)))


def summarize_results(result: BacktestResult) -> dict[str, float | int | str]:
    """Summarize a replay, including its final liquidation trade.

    Parameters
    ----------
    result : BacktestResult
        Engine output whose history contains spot, trade_qty and fee columns.

    Returns
    -------
    dict[str, float | int | str]
        strategy_name, initial_premium, hedging_error, total_fees, trade_count
        and turnover. Trade count is the number of rows with nonzero trade_qty;
        turnover is sum(abs(trade_qty) * spot). All monetary values use quote
        currency. Fees, trade count and turnover include final liquidation.

    Raises
    ------
    KeyError
        If a required history column is missing.

    Examples
    --------
    Summarize a purchase and final liquidation of 0.5 units:

    >>> import pandas as pd
    >>> from hedgebench.metrics import summarize_results
    >>> from hedgebench.types import BacktestResult
    >>> history = pd.DataFrame({
    ...     "spot": [100.0, 110.0], "trade_qty": [0.5, -0.5],
    ...     "fee": [0.5, 0.55],
    ... })
    >>> result = BacktestResult(history, 10.0, 3.95, "manual")
    >>> summary = summarize_results(result)
    >>> summary["trade_count"], summary["turnover"], summary["total_fees"]
    (2, 105.0, 1.05)
    """
    history = result.history
    return {
        "strategy_name": result.strategy_name,
        "initial_premium": result.initial_premium,
        "hedging_error": result.hedging_error,
        "total_fees": float(history["fee"].sum()),
        "trade_count": int((history["trade_qty"] != 0).sum()),
        "turnover": float((history["trade_qty"].abs() * history["spot"]).sum()),
    }


def plot_comparison(
    results: dict[str, BacktestResult], output_path: str | Path
) -> Path:
    """Plot equity, positions and cumulative fees for several strategies.

    Parameters
    ----------
    results : dict[str, BacktestResult]
        Mapping from legend labels to results on the same price path.
        Histories must contain timestamp, equity, position and cumulative_fees.
        Timestamps are UTC, as supplied by the engine.
    output_path : str or pathlib.Path
        Image filename, such as results/comparison.png. Missing parent
        directories are created.

    Returns
    -------
    pathlib.Path
        Path to the saved image. The figure is closed after saving.

    Raises
    ------
    KeyError
        If a required history column is missing.
    OSError
        If the image or its parent directory cannot be written.
    ValueError
        If the requested output format is unsupported.

    Examples
    --------
    Save a small comparison plot in a temporary directory:

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import pandas as pd
    >>> from hedgebench.metrics import plot_comparison
    >>> from hedgebench.types import BacktestResult
    >>> history = pd.DataFrame({
    ...     "timestamp": pd.date_range("2025-02-01", periods=3,
    ...                                freq="5min", tz="UTC"),
    ...     "equity": [0.0, -0.5, 3.95], "position": [0.0, 0.5, 0.0],
    ...     "cumulative_fees": [0.0, 0.5, 1.05],
    ... })
    >>> result = BacktestResult(history, 10.0, 3.95, "manual")
    >>> with TemporaryDirectory() as directory:
    ...     output = plot_comparison({"manual": result},
    ...                              Path(directory) / "comparison.png")
    ...     print(output.is_file() and output.stat().st_size > 0)
    True
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for label, result in results.items():
        history = result.history
        times = history["timestamp"]
        axes[0].plot(times, history["equity"], label=label)
        axes[1].step(times, history["position"], where="post", label=label)
        axes[2].plot(times, history["cumulative_fees"], label=label)

    for axis, label in zip(axes, ["Equity", "Position", "Cumulative fees"]):
        axis.set_ylabel(label)
        axis.legend()
        axis.grid(alpha=0.3)
    axes[2].set_xlabel("Time (UTC)")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
