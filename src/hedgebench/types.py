"""Shared configuration, strategy signature and backtest result."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

import pandas as pd

Strategy = Callable[[int, float, float], float | None]


@dataclass(frozen=True)
class HedgingConfig:
    """Parameters for hedging one short European call.

    Parameters
    ----------
    strike : float
        Positive strike price in quote currency.
    sigma : float
        Nonnegative annualized volatility, fixed during the replay.
    fee_rate : float
        Proportional fee in [0, 1), defaulting to zero.

    Raises
    ------
    ValueError
        If a value is non-finite or outside its allowed range.
    """

    strike: float
    sigma: float
    fee_rate: float = 0.0

    def __post_init__(self) -> None:
        if not isfinite(self.strike) or self.strike <= 0:
            raise ValueError("strike must be finite and positive")
        if not isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        if not isfinite(self.fee_rate) or not 0 <= self.fee_rate < 1:
            raise ValueError("fee_rate must be finite and in [0, 1)")


@dataclass
class BacktestResult:
    """Output of a single replay.

    Parameters
    ----------
    history : pandas.DataFrame
        One row per price point, containing timestamp, spot, delta,
        target_position, position, cash, option_value, equity, trade_qty,
        fee and cumulative_fees.
    initial_premium : float
        Model premium received at inception, in quote currency.
    hedging_error : float
        Final cash after liquidation, fees and payoff, in quote currency.
    strategy_name : str
        Name of the strategy used.
    """

    history: pd.DataFrame
    initial_premium: float
    hedging_error: float
    strategy_name: str
