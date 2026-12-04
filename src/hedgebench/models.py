"""Scalar Black–Scholes models and simulated geometric Brownian motion."""

from math import erfc, exp, isfinite, log, sqrt
from numbers import Integral

import numpy as np

_SQRT_2 = sqrt(2.0)


def _validate_option(
    spot: float, strike: float, tau: float, sigma: float, rate: float, option_type: str
) -> None:
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if not (
        isfinite(spot) and isfinite(strike) and isfinite(tau)
        and isfinite(sigma) and isfinite(rate)
    ):
        raise ValueError("spot, strike, tau, sigma, and rate must be finite")
    if spot <= 0 or strike <= 0 or tau < 0 or sigma < 0:
        raise ValueError("spot and strike must be positive; tau and sigma must be nonnegative")


def _cdf(x: float) -> float:
    # erfc preserves accuracy for negative arguments in the tail.
    return 0.5 * erfc(-x / _SQRT_2)


def _discounted_strike(strike: float, rate_tau: float) -> float:
    if -700.0 <= rate_tau <= 700.0:
        return strike * exp(-rate_tau)
    exponent = log(strike) - rate_tau
    try:
        return exp(exponent)
    except OverflowError:
        return float("inf")


def _standardized_moneyness(
    spot: float, strike: float, rate_tau: float, total_vol: float
) -> float:
    ratio = spot / strike
    log_moneyness = log(ratio) if 0.0 < ratio < float("inf") else log(spot) - log(strike)
    return (log_moneyness + rate_tau) / total_vol


def bs_price(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    rate: float = 0.0,
    option_type: str = "call",
) -> float:
    """Price a European call or put under Black–Scholes without dividends.

    Parameters
    ----------
    spot, strike : float
        Positive underlying price and strike, in the same currency.
    tau : float
        Remaining time to expiry in years.
    sigma : float
        Annualized volatility as a decimal (0.6 means 60%).
    rate : float, optional
        Continuously compounded annual risk-free rate as a decimal.
    option_type : {"call", "put"}, optional
        Option payoff type. The default is "call".

    Returns
    -------
    float
        Price per unit of underlying, in the same currency as spot. At
        expiry this is the payoff. With zero volatility it is the
        discounted deterministic payoff.

    Raises
    ------
    ValueError
        If any input is nonfinite, spot or strike is not positive, tau or
        sigma is negative, or option_type is invalid.

    Examples
    --------
    >>> from hedgebench.models import bs_price
    >>> bs_price(110.0, 100.0, 0.0, 0.6)
    10.0
    """
    _validate_option(spot, strike, tau, sigma, rate, option_type)
    call = option_type == "call"
    rate_tau = rate * tau
    total_vol = sigma * sqrt(tau)
    discounted_strike = _discounted_strike(strike, rate_tau)
    if total_vol == 0.0 or not isfinite(discounted_strike):
        intrinsic = spot - discounted_strike
        return float(max(intrinsic if call else -intrinsic, 0.0))

    moneyness = _standardized_moneyness(spot, strike, rate_tau, total_vol)
    d1 = moneyness + 0.5 * total_vol
    d2 = moneyness - 0.5 * total_vol
    if call:
        return max(spot * _cdf(d1) - discounted_strike * _cdf(d2), 0.0)
    return max(discounted_strike * _cdf(-d2) - spot * _cdf(-d1), 0.0)


def bs_delta(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    rate: float = 0.0,
    option_type: str = "call",
) -> float:
    """Return the spot sensitivity of a European call or put.

    Parameters
    ----------
    spot, strike : float
        Positive underlying price and strike, in the same currency.
    tau : float
        Remaining time to expiry in years.
    sigma : float
        Annualized volatility as a decimal.
    rate : float, optional
        Continuously compounded annual risk-free rate as a decimal.
    option_type : {"call", "put"}, optional
        Option payoff type. The default is "call".

    Returns
    -------
    float
        Delta in units of underlying per option. At expiry or with zero
        volatility the payoff has a kink: delta there is defined to be
        0.5 for calls and -0.5 for puts. The kink is at the strike at
        expiry and at the discounted strike before expiry.

    Raises
    ------
    ValueError
        If any input is nonfinite, spot or strike is not positive, tau or
        sigma is negative, or option_type is invalid.

    Examples
    --------
    >>> from hedgebench.models import bs_delta
    >>> bs_delta(100.0, 100.0, 0.0, 0.6, option_type="put")
    -0.5
    """
    _validate_option(spot, strike, tau, sigma, rate, option_type)
    call = option_type == "call"
    rate_tau = rate * tau
    total_vol = sigma * sqrt(tau)
    if total_vol == 0.0:
        boundary = _discounted_strike(strike, rate_tau)
        if spot == boundary:
            return 0.5 if call else -0.5
        if call:
            return float(spot > boundary)
        return -1.0 if spot < boundary else 0.0

    d1 = _standardized_moneyness(spot, strike, rate_tau, total_vol) + 0.5 * total_vol
    return _cdf(d1) if call else -_cdf(-d1)


def simulate_gbm(
    *,
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    dt_years: float,
    n_paths: int,
    seed: int,
) -> np.ndarray:
    """Simulate exact geometric Brownian motion steps on a regular grid.

    Parameters
    ----------
    s0 : float
        Positive initial spot price.
    mu, sigma : float
        Annual drift and nonnegative annual volatility, both as decimals.
    n_steps : int
        Positive number of price steps after t=0.
    dt_years : float
        Positive length of each step in years.
    n_paths : int
        Positive number of independent paths.
    seed : int
        Nonnegative seed for a local NumPy random generator.

    Returns
    -------
    numpy.ndarray
        Price array of shape (n_paths, n_steps + 1). Every row starts
        at s0, and columns advance in increments of dt_years.

    Raises
    ------
    ValueError
        If a parameter does not meet the requirements above, or the
        simulation produces prices outside the positive finite range.

    Examples
    --------
    >>> from hedgebench.models import simulate_gbm
    >>> simulate_gbm(s0=100, mu=0, sigma=0, n_steps=2,
    ...              dt_years=1/365, n_paths=1, seed=524).tolist()
    [[100.0, 100.0, 100.0]]
    """
    if not (isfinite(s0) and isfinite(mu) and isfinite(sigma) and isfinite(dt_years)):
        raise ValueError("s0, mu, sigma, and dt_years must be finite")
    if s0 <= 0 or sigma < 0 or dt_years <= 0:
        raise ValueError("s0 and dt_years must be positive; sigma must be nonnegative")
    for value, minimum, name in ((n_steps, 1, "n_steps"), (n_paths, 1, "n_paths"), (seed, 0, "seed")):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    rng = np.random.default_rng(int(seed))
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = s0
    future = paths[:, 1:]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if sigma == 0.0:
            future[:] = (mu * dt_years) * np.arange(1, n_steps + 1)
        else:
            step_vol = sigma * sqrt(dt_years)
            step_drift = mu * dt_years - 0.5 * step_vol * step_vol
            future[:] = rng.standard_normal(size=future.shape)
            future *= step_vol
            future += step_drift
            np.cumsum(future, axis=1, out=future)
        np.exp(future, out=future)
        future *= s0
    if not np.isfinite(future).all() or (future <= 0.0).any():
        raise ValueError("simulated prices must be positive and finite")
    return paths
