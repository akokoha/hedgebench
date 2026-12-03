"""Replay engine and cash accounting for hedging one short European call."""

from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from hedgebench.types import BacktestResult, HedgingConfig, Strategy

SECONDS_PER_YEAR = 365 * 24 * 60 * 60

HISTORY_COLUMNS = [
    "timestamp",
    "spot",
    "delta",
    "target_position",
    "position",
    "cash",
    "option_value",
    "equity",
    "trade_qty",
    "fee",
    "cumulative_fees",
]


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")


def _check_spot_and_fee(spot: float, fee_rate: float) -> None:
    if spot <= 0:
        raise ValueError("spot must be positive")
    if not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must be in [0, 1)")


def execute_trade(
    cash: float, position: float, target: float, spot: float, fee_rate: float
) -> tuple[float, float, float]:
    """Trade the underlying from the current position to a target position.

    The traded quantity is ``dq = target - position``. The fee is
    ``fee_rate * abs(dq) * spot`` and cash becomes ``cash - dq * spot - fee``.
    If the target equals the current position, nothing is traded and the fee
    is zero.

    Parameters
    ----------
    cash : float
        Cash before the trade, in quote currency. May be negative.
    position : float
        Underlying units held before the trade.
    target : float
        Underlying units to hold after the trade.
    spot : float
        Positive execution price of the underlying, in quote currency.
    fee_rate : float
        Proportional fee in [0, 1), charged on traded notional.

    Returns
    -------
    new_cash : float
        Cash after paying for the trade and the fee.
    new_position : float
        Underlying units after the trade; equal to ``target``.
    fee : float
        Fee charged for this trade, in quote currency.

    Raises
    ------
    ValueError
        If an input is not finite, spot is not positive, or fee_rate is
        outside [0, 1).

    Examples
    --------
    Buy 0.5 units at 100 with a 1% fee, starting from 10 in cash:

    >>> from hedgebench.engine import execute_trade
    >>> execute_trade(10.0, 0.0, 0.5, 100.0, 0.01)
    (-40.5, 0.5, 0.5)
    """
    _check_finite(
        cash=cash, position=position, target=target, spot=spot, fee_rate=fee_rate
    )
    _check_spot_and_fee(spot, fee_rate)
    dq = target - position
    fee = fee_rate * abs(dq) * spot
    return cash - dq * spot - fee, target, fee


def settle_option(
    cash: float, position: float, spot: float, strike: float, fee_rate: float
) -> tuple[float, float]:
    """Close the hedge and pay the short call's payoff at expiry.

    The remaining underlying position is sold (or bought back) at ``spot``
    and the closing fee is charged first. The call payoff
    ``max(spot - strike, 0)`` is then paid out of cash. The caller records
    the final position as zero.

    Parameters
    ----------
    cash : float
        Cash before settlement, in quote currency. May be negative.
    position : float
        Underlying units held before settlement.
    spot : float
        Positive underlying price at expiry, in quote currency.
    strike : float
        Positive strike of the short call, in quote currency.
    fee_rate : float
        Proportional fee in [0, 1), charged on the closing trade.

    Returns
    -------
    final_cash : float
        Cash after closing the hedge, paying the fee and paying the payoff.
        For a replay this is the hedging error.
    liquidation_fee : float
        Fee charged for the closing trade, in quote currency.

    Raises
    ------
    ValueError
        If an input is not finite, spot or strike is not positive, or
        fee_rate is outside [0, 1).

    Examples
    --------
    Close 0.5 units at 110 with a 1% fee, then pay a payoff of 10:

    >>> from hedgebench.engine import settle_option
    >>> final_cash, fee = settle_option(-40.5, 0.5, 110.0, 100.0, 0.01)
    >>> round(final_cash, 10), round(fee, 10)
    (3.95, 0.55)
    """
    _check_finite(
        cash=cash, position=position, spot=spot, strike=strike, fee_rate=fee_rate
    )
    _check_spot_and_fee(spot, fee_rate)
    if strike <= 0:
        raise ValueError("strike must be positive")
    cash, _, fee = execute_trade(cash, position, 0.0, spot, fee_rate)
    return cash - max(spot - strike, 0.0), fee


def _check_path(path: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    missing = {"timestamp", "spot"} - set(path.columns)
    if missing:
        raise ValueError(f"path is missing columns: {sorted(missing)}")
    if len(path) < 3:
        raise ValueError("path needs at least three price points")

    timestamps = path["timestamp"]
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype) or str(
        timestamps.dt.tz
    ) != "UTC":
        raise ValueError("timestamp must be a UTC-aware datetime column")
    if not (timestamps.diff().iloc[1:] > pd.Timedelta(0)).all():
        raise ValueError("timestamps must be strictly increasing")

    spot = path["spot"].to_numpy(dtype=float)
    if not np.isfinite(spot).all() or (spot <= 0).any():
        raise ValueError("spot must contain only finite positive prices")
    return timestamps.reset_index(drop=True), spot


def _check_target(target: object, step: int) -> float | None:
    if target is None:
        return None
    if isinstance(target, bool) or not isinstance(target, Real):
        raise ValueError(f"strategy returned a non-numeric target at step {step}")
    target = float(target)
    if not isfinite(target) or not 0 <= target <= 1:
        raise ValueError(f"target position at step {step} must be finite and in [0, 1]")
    return target


def run_backtest(
    path: pd.DataFrame,
    config: HedgingConfig,
    strategy: Strategy,
    *,
    strategy_name: str = "strategy",
) -> BacktestResult:
    """Replay a price path while hedging one short European call.

    Let the path have price points ``0, ..., N``; point ``N`` is expiry and
    time to expiry is measured from the timestamps in years of
    ``365 * 24 * 3600`` seconds. At point 0 the call is sold at its model
    price, which becomes the opening cash. Orders run with a one-step delay:
    a target chosen at point ``i`` is executed at the price of point
    ``i + 1``. The strategy is called at points ``0, ..., N - 2`` with the
    step, the model delta and the position after any execution at that
    point; it never sees later prices. At point ``N`` the remaining hedge is
    closed and the payoff is paid, and the final cash is the hedging error.

    Parameters
    ----------
    path : pandas.DataFrame
        At least three rows with a UTC-aware ``timestamp`` column, strictly
        increasing, and a ``spot`` column of finite positive prices in quote
        currency. The frame is not modified.
    config : HedgingConfig
        Strike, volatility and fee rate for the replay. The rate is zero.
    strategy : Strategy
        Callable ``strategy(step, delta, position)`` returning a target
        position in [0, 1], or None to send no new order.
    strategy_name : str, optional
        Label stored on the result.

    Returns
    -------
    BacktestResult
        ``history`` has one row per price point with columns timestamp,
        spot, delta, target_position, position, cash, option_value, equity,
        trade_qty, fee and cumulative_fees. ``delta`` is NaN on the expiry
        row, and ``target_position`` is NaN where no new order was sent.
        The first row has zero position and equity; the last row has zero
        position and its cash and equity equal ``hedging_error``.

    Raises
    ------
    ValueError
        If the path is missing a column, has fewer than three points, has
        timestamps that are not UTC-aware and strictly increasing, or has
        non-finite or non-positive prices; or if the strategy returns a
        target that is not None and not a finite number in [0, 1].
    """
    # Imported here so the engine and its docs load before models.py is merged.
    from hedgebench.models import bs_delta, bs_price

    timestamps, spot = _check_path(path)
    n = len(spot) - 1
    seconds_left = (timestamps.iloc[-1] - timestamps).dt.total_seconds()
    tau = seconds_left.to_numpy() / SECONDS_PER_YEAR

    delta = np.full(n + 1, np.nan)
    target_position = np.full(n + 1, np.nan)
    position = np.zeros(n + 1)
    cash = np.zeros(n + 1)
    option_value = np.zeros(n + 1)
    trade_qty = np.zeros(n + 1)
    fee = np.zeros(n + 1)

    premium = bs_price(float(spot[0]), config.strike, float(tau[0]), config.sigma)
    current_cash, current_position, pending = premium, 0.0, None

    for i in range(n):
        if pending is not None:
            current_cash, new_position, fee[i] = execute_trade(
                current_cash, current_position, pending, spot[i], config.fee_rate
            )
            trade_qty[i] = new_position - current_position
            current_position, pending = new_position, None

        option_value[i] = bs_price(float(spot[i]), config.strike, float(tau[i]), config.sigma)
        delta[i] = bs_delta(float(spot[i]), config.strike, float(tau[i]), config.sigma)
        position[i], cash[i] = current_position, current_cash

        if i + 1 < n:
            pending = _check_target(strategy(i, float(delta[i]), current_position), i)
            if pending is not None:
                target_position[i] = pending

    final_cash, fee[n] = settle_option(
        current_cash, current_position, spot[n], config.strike, config.fee_rate
    )
    trade_qty[n] = -current_position
    cash[n] = final_cash

    equity = cash + position * spot - option_value
    history = pd.DataFrame({
        "timestamp": timestamps,
        "spot": spot,
        "delta": delta,
        "target_position": target_position,
        "position": position,
        "cash": cash,
        "option_value": option_value,
        "equity": equity,
        "trade_qty": trade_qty,
        "fee": fee,
        "cumulative_fees": np.cumsum(fee),
    })[HISTORY_COLUMNS]
    return BacktestResult(history, premium, final_cash, strategy_name)
