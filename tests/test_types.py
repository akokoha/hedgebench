"""Tests for configuration validation."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from hedgebench.types import HedgingConfig


def test_config_defaults_and_immutability():
    config = HedgingConfig(strike=100.0, sigma=0.0)
    assert config.fee_rate == 0.0
    with pytest.raises(FrozenInstanceError):
        config.strike = 90.0


@pytest.mark.parametrize("field", ["strike", "sigma", "fee_rate"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_config(field, invalid):
    values = {"strike": 100.0, "sigma": 0.6, "fee_rate": 0.001}
    values[field] = invalid
    with pytest.raises(ValueError):
        HedgingConfig(**values)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [("strike", 0.0), ("strike", -1.0), ("sigma", -0.01),
     ("fee_rate", -0.01), ("fee_rate", 1.0)],
)
def test_out_of_range_config(field, invalid):
    values = {"strike": 100.0, "sigma": 0.6, "fee_rate": 0.001}
    values[field] = invalid
    with pytest.raises(ValueError):
        HedgingConfig(**values)


def test_valid_positive_config():
    config = HedgingConfig(strike=100.0, sigma=0.6, fee_rate=0.001)
    assert config.fee_rate == 0.001
