"""Tests for the three hedging strategies."""

from functools import partial

import numpy as np
import pytest

from hedgebench.strategies import (
    band_delta_target,
    no_hedge_target,
    periodic_delta_target,
)

STRATEGIES = [no_hedge_target, periodic_delta_target, band_delta_target]


@pytest.mark.parametrize("step", [0, 1, 7, 2016])
@pytest.mark.parametrize(("delta", "position"), [(0.0, 0.0), (0.6, 0.2), (1.0, 1.0)])
def test_no_hedge_always_zero(step, delta, position):
    target = no_hedge_target(step, delta, position)
    assert target == 0.0
    assert isinstance(target, float)


def test_periodic_rebalances_at_step_zero():
    assert periodic_delta_target(0, 0.6, 0.0, every=48) == 0.6


@pytest.mark.parametrize("every", [1, 6, 12, 48])
def test_periodic_interval_boundaries(every):
    assert periodic_delta_target(every, 0.6, 0.5, every=every) == 0.6
    assert periodic_delta_target(2 * every, 0.6, 0.5, every=every) == 0.6
    if every > 1:
        assert periodic_delta_target(every - 1, 0.6, 0.5, every=every) is None
        assert periodic_delta_target(every + 1, 0.6, 0.5, every=every) is None


def test_periodic_every_one_trades_each_step():
    assert all(
        periodic_delta_target(step, 0.6, 0.5, every=1) == 0.6 for step in range(10)
    )


def test_periodic_default_is_hourly_on_five_minute_grid():
    assert periodic_delta_target(12, 0.6, 0.5) == 0.6
    assert periodic_delta_target(6, 0.6, 0.5) is None


def test_periodic_returns_delta_even_when_already_hedged():
    # The engine turns an unchanged target into a zero-size trade.
    assert periodic_delta_target(0, 0.5, 0.5, every=6) == 0.5


def test_band_gap_equal_to_threshold_does_not_trade():
    # 0.75 - 0.5 == 0.25 exactly in binary floating point.
    assert band_delta_target(0, 0.75, 0.5, threshold=0.25) is None
    assert band_delta_target(0, 0.25, 0.5, threshold=0.25) is None


@pytest.mark.parametrize(("delta", "position"), [(0.8, 0.5), (0.2, 0.5)])
def test_band_outside_threshold_trades(delta, position):
    assert band_delta_target(3, delta, position, threshold=0.25) == delta


@pytest.mark.parametrize(("delta", "position"), [(0.6, 0.5), (0.4, 0.5), (0.5, 0.5)])
def test_band_inside_threshold_holds(delta, position):
    assert band_delta_target(3, delta, position, threshold=0.25) is None


def test_band_zero_threshold_trades_any_nonzero_gap():
    assert band_delta_target(0, 0.5000001, 0.5, threshold=0.0) == 0.5000001
    assert band_delta_target(0, 0.5, 0.5, threshold=0.0) is None


def test_band_default_threshold():
    assert band_delta_target(0, 0.75, 0.5) == 0.75
    assert band_delta_target(0, 0.53, 0.5) is None


def test_partial_binding_matches_strategy_signature():
    hourly = partial(periodic_delta_target, every=12)
    band = partial(band_delta_target, threshold=0.1)
    assert hourly(24, 0.6, 0.5) == 0.6
    assert hourly(25, 0.6, 0.5) is None
    assert band(1, 0.75, 0.5) == 0.75
    assert band(1, 0.55, 0.5) is None


def test_numpy_scalars_are_accepted():
    target = periodic_delta_target(np.int64(12), np.float64(0.6), np.float64(0.5))
    assert target == 0.6
    assert isinstance(target, float)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("step", [-1, 1.0, 2.5, True, "3", None])
def test_invalid_step(strategy, step):
    with pytest.raises(ValueError, match="step"):
        strategy(step, 0.5, 0.5)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("field", ["delta", "position"])
@pytest.mark.parametrize(
    "invalid", [np.nan, np.inf, -np.inf, -0.01, 1.01, True, "0.5", None]
)
def test_invalid_delta_or_position(strategy, field, invalid):
    values = {"delta": 0.5, "position": 0.5}
    values[field] = invalid
    with pytest.raises(ValueError, match=field):
        strategy(0, values["delta"], values["position"])


@pytest.mark.parametrize("every", [0, -1, 1.0, 12.5, True, "12", None])
def test_invalid_every(every):
    with pytest.raises(ValueError, match="every"):
        periodic_delta_target(0, 0.5, 0.5, every=every)


@pytest.mark.parametrize("threshold", [-0.01, np.nan, np.inf, True, "0.05", None])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        band_delta_target(0, 0.5, 0.5, threshold=threshold)


def test_partial_with_invalid_parameter_fails_on_call():
    strategy = partial(periodic_delta_target, every=0)
    with pytest.raises(ValueError, match="every"):
        strategy(0, 0.5, 0.5)
