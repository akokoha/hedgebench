"""Checks for pricing, sensitivity and simulated spot paths."""

from math import exp

import numpy as np
import pytest

from hedgebench.models import bs_delta, bs_price, simulate_gbm


@pytest.mark.parametrize(
    ("spot", "call_price", "put_price", "call_delta", "put_delta"),
    [(90.0, 0.0, 10.0, 0.0, -1.0), (100.0, 0.0, 0.0, 0.5, -0.5),
     (110.0, 10.0, 0.0, 1.0, 0.0)],
)
def test_at_expiry(spot, call_price, put_price, call_delta, put_delta):
    assert bs_price(spot, 100, 0, 0.6, 0.05) == call_price
    assert bs_price(spot, 100, 0, 0.6, 0.05, "put") == put_price
    assert bs_delta(spot, 100, 0, 0.6, 0.05) == call_delta
    assert bs_delta(spot, 100, 0, 0.6, 0.05, "put") == put_delta


@pytest.mark.parametrize("rate", [-0.04, 0.0, 0.05])
def test_put_call_parity(rate):
    spot, strike, tau, sigma = 112.0, 100.0, 0.4, 0.3
    call = bs_price(spot, strike, tau, sigma, rate)
    put = bs_price(spot, strike, tau, sigma, rate, "put")
    assert call - put == pytest.approx(spot - strike * exp(-rate * tau))


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("spot", [85.0, 100.0, 115.0])
def test_delta_matches_price_finite_difference(option_type, spot):
    bump = 1e-4
    args = (100.0, 0.25, 0.3, 0.05, option_type)
    expected = (bs_price(spot + bump, *args) - bs_price(spot - bump, *args)) / (2 * bump)
    assert bs_delta(spot, *args) == pytest.approx(expected, abs=1e-8)


def test_known_black_scholes_values():
    assert bs_price(100, 100, 1, 0.2, 0.05) == pytest.approx(10.450583572185565)
    assert bs_price(100, 100, 1, 0.2, 0.05, "put") == pytest.approx(5.573526022256971)


@pytest.mark.parametrize(
    ("gap", "call_delta", "put_delta"),
    [(-5.0, 0.0, -1.0), (0.0, 0.5, -0.5), (5.0, 1.0, 0.0)],
)
def test_zero_volatility_uses_discounted_strike(gap, call_delta, put_delta):
    tau, rate, strike = 0.5, 0.04, 100.0
    spot = strike * exp(-rate * tau) + gap
    assert bs_price(spot, strike, tau, 0.0, rate) == pytest.approx(max(gap, 0.0))
    assert bs_price(spot, strike, tau, 0.0, rate, "put") == pytest.approx(max(-gap, 0.0))
    assert bs_delta(spot, strike, tau, 0.0, rate) == call_delta
    assert bs_delta(spot, strike, tau, 0.0, rate, "put") == put_delta


@pytest.mark.parametrize("model", [bs_price, bs_delta])
@pytest.mark.parametrize(
    ("parameter", "value"),
    [("spot", 0), ("spot", np.nan), ("strike", -1), ("strike", np.inf),
     ("tau", -0.1), ("tau", np.inf), ("sigma", -0.1), ("sigma", np.nan),
     ("rate", -np.inf), ("option_type", "straddle")],
)
def test_invalid_option_input(model, parameter, value):
    args = dict(spot=100.0, strike=100.0, tau=1.0, sigma=0.2)
    args[parameter] = value
    with pytest.raises(ValueError):
        model(**args)


_GBM_ARGS = dict(s0=100.0, mu=0.04, sigma=0.6, n_steps=8, dt_years=1/365, n_paths=3, seed=524)


def test_gbm_shape_and_seed():
    first = simulate_gbm(**_GBM_ARGS)
    assert first.shape == (3, 9)
    np.testing.assert_array_equal(first[:, 0], [100.0] * 3)
    np.testing.assert_array_equal(first, simulate_gbm(**_GBM_ARGS))
    assert not np.array_equal(first[:, 1:], simulate_gbm(**(_GBM_ARGS | {"seed": 525}))[:, 1:])
    assert not np.array_equal(first[0, 1:], first[1, 1:])


def test_gbm_leaves_global_random_state_unchanged():
    before = np.random.get_state()
    simulate_gbm(**_GBM_ARGS)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_zero_volatility_gbm_matches_deterministic_formula():
    args = _GBM_ARGS | {"sigma": 0.0}
    expected = args["s0"] * np.exp(args["mu"] * args["dt_years"] * np.arange(9))
    np.testing.assert_allclose(simulate_gbm(**args), np.tile(expected, (3, 1)), rtol=1e-13)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [("s0", 0), ("s0", np.nan), ("mu", np.inf), ("sigma", -0.1), ("sigma", np.inf),
     ("n_steps", 0), ("n_steps", 5.0), ("n_steps", True), ("n_paths", -1),
     ("n_paths", np.inf), ("dt_years", 0), ("dt_years", np.nan),
     ("seed", -1), ("seed", 2.0)],
)
def test_gbm_rejects_invalid_inputs(parameter, value):
    with pytest.raises(ValueError):
        simulate_gbm(**(_GBM_ARGS | {parameter: value}))
