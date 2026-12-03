"""Hedging strategies that choose a target position from the current state.

Each strategy takes the step index, the model delta and the position held
after execution, and returns a new target position or ``None`` to send no
new order. Strategies never handle cash or fees, and never read prices or
data files. Use :func:`functools.partial` to bind ``every`` or
``threshold``; the bound function then matches the ``Strategy`` signature
``(step, delta, position) -> float | None``.
"""

from math import isfinite
from numbers import Integral, Real

__all__ = ["band_delta_target", "no_hedge_target", "periodic_delta_target"]


def _check_integer(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_real(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _check_state(step: int, delta: float, position: float) -> None:
    _check_integer("step", step, 0)
    for name, value in (("delta", delta), ("position", position)):
        _check_real(name, value)
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")


def no_hedge_target(step: int, delta: float, position: float) -> float | None:
    """Keep the hedge at zero, leaving the short call unhedged.

    Parameters
    ----------
    step : int
        Nonnegative index of the current price point.
    delta : float
        Model delta of the call, i.e. the full hedge in underlying units, in [0, 1].
    position : float
        Underlying position held after execution at this step, in [0, 1].

    Returns
    -------
    float
        Always ``0.0``. The engine trades only if the position is not zero.

    Raises
    ------
    ValueError
        If step is not a nonnegative integer, or delta or position is not a
        finite real number in [0, 1].

    Examples
    --------
    >>> from hedgebench.strategies import no_hedge_target
    >>> no_hedge_target(0, 0.5, 0.0)
    0.0
    """
    _check_state(step, delta, position)
    return 0.0


def periodic_delta_target(
    step: int, delta: float, position: float, *, every: int = 12
) -> float | None:
    """Rebalance to the model delta on a fixed schedule of steps.

    A new order is sent when ``step % every == 0``, so step 0 always
    rebalances. Between those steps the position is left unchanged.

    Parameters
    ----------
    step : int
        Nonnegative index of the current price point.
    delta : float
        Model delta of the call, i.e. the full hedge in underlying units, in [0, 1].
    position : float
        Underlying position held after execution at this step, in [0, 1].
    every : int, default 12
        Positive number of price steps between decisions. On a 5-minute grid,
        12 means hourly.

    Returns
    -------
    float or None
        ``delta`` on a decision step, otherwise ``None`` (no new order).

    Raises
    ------
    ValueError
        If step is not a nonnegative integer, every is not a positive integer,
        or delta or position is not a finite real number in [0, 1].

    Examples
    --------
    Bind the interval with :func:`functools.partial` to get a strategy with
    the ``(step, delta, position)`` signature the engine expects.

    >>> from functools import partial
    >>> from hedgebench.strategies import periodic_delta_target
    >>> hourly = partial(periodic_delta_target, every=12)
    >>> hourly(24, 0.6, 0.5)
    0.6
    >>> hourly(25, 0.6, 0.5) is None
    True
    """
    _check_state(step, delta, position)
    _check_integer("every", every, 1)
    if step % every == 0:
        return float(delta)
    return None


def band_delta_target(
    step: int, delta: float, position: float, *, threshold: float = 0.05
) -> float | None:
    """Rebalance to the model delta when the position drifts outside a band.

    A new order is sent only when ``abs(delta - position) > threshold``. A gap
    exactly equal to the threshold does not trade. With ``threshold=0`` any
    nonzero gap trades.

    Parameters
    ----------
    step : int
        Nonnegative index of the current price point.
    delta : float
        Model delta of the call, i.e. the full hedge in underlying units, in [0, 1].
    position : float
        Underlying position held after execution at this step, in [0, 1].
    threshold : float, default 0.05
        Nonnegative band half-width, in underlying units.

    Returns
    -------
    float or None
        ``delta`` if the gap exceeds the threshold, otherwise ``None``
        (no new order).

    Raises
    ------
    ValueError
        If step is not a nonnegative integer, threshold is not a finite
        nonnegative real number, or delta or position is not a finite real
        number in [0, 1].

    Examples
    --------
    >>> from functools import partial
    >>> from hedgebench.strategies import band_delta_target
    >>> band = partial(band_delta_target, threshold=0.1)
    >>> band(3, 0.75, 0.5)
    0.75
    >>> band(3, 0.55, 0.5) is None
    True
    """
    _check_state(step, delta, position)
    _check_real("threshold", threshold)
    if threshold < 0:
        raise ValueError("threshold must be nonnegative")
    if abs(delta - position) > threshold:
        return float(delta)
    return None
