"""Validate data parsing and historical volatility estimation without network I/O."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from hedgebench.data import estimate_volatility, load_binance_klines

_RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
_START_US = 1_735_689_600_000_000
_STEP_US = 300_000_000


def _row(timestamp, spot="100"):
    # Deliberately use a different close so the test can distinguish it.
    return f"{timestamp},{spot},999,1,123,42,0,0,0,0,0,0"


def _archive(tmp_path, rows):
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("klines.csv", "\n".join(rows))
    return path


@pytest.mark.parametrize(
    ("month", "size", "last", "first_open"),
    [(1, 8928, "2025-01-31 23:55", 93576.0), (2, 8064, "2025-02-28 23:55", 102429.56)],
)
def test_bundled_months(month, size, last, first_open):
    path = load_binance_klines(_RAW / f"BTCUSDT-5m-2025-{month:02}.zip")
    assert list(path.columns) == ["timestamp", "spot"]
    assert len(path) == size
    assert str(path["timestamp"].dt.tz) == "UTC"
    assert path["timestamp"].iloc[0] == pd.Timestamp(f"2025-{month:02}-01", tz="UTC")
    assert path["timestamp"].iloc[-1] == pd.Timestamp(last, tz="UTC")
    assert path["spot"].iloc[0] == pytest.approx(first_open)
    assert (path["timestamp"].diff().iloc[1:] == np.timedelta64(_STEP_US, "us")).all()


def test_zip_uses_open_and_preserves_order(tmp_path):
    archive = _archive(tmp_path, [_row(_START_US + i * _STEP_US, str(price))
                                  for i, price in enumerate([100.0, 103.5, 101.2])])
    path = load_binance_klines(str(archive))
    assert path["spot"].dtype == np.dtype("float64")
    np.testing.assert_array_equal(path["spot"], [100.0, 103.5, 101.2])
    assert path["timestamp"].iloc[1] == pd.Timestamp("2025-01-01 00:05", tz="UTC")


@pytest.mark.parametrize(
    ("offsets", "message"),
    [([0, 1, 1], "strictly increasing"), ([0, 2, 1], "strictly increasing"),
     ([0, 1, 3], "five minutes")],
)
def test_zip_rejects_bad_time_grid(tmp_path, offsets, message):
    archive = _archive(tmp_path, [_row(_START_US + i * _STEP_US) for i in offsets])
    with pytest.raises(ValueError, match=message):
        load_binance_klines(archive)


@pytest.mark.parametrize(
    ("row", "message"),
    [("", "empty"), ("1,2", "12 kline columns"),
     (_row(_START_US) + ",extra", "12 kline columns"),
     (_row("not-a-time"), "invalid open time"),
     (_row(10**25), "supported datetime range"),
     (_row(_START_US, "NaN"), "positive and finite"),
     (_row(_START_US, "inf"), "positive and finite"),
     (_row(_START_US, "0"), "positive and finite")],
)
def test_zip_rejects_bad_rows(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        load_binance_klines(_archive(tmp_path, [row]))


def test_zip_requires_exactly_one_csv(tmp_path):
    archive = _archive(tmp_path, [_row(_START_US)])
    with ZipFile(archive, "a") as contents:
        contents.writestr("other.csv", _row(_START_US))
    with pytest.raises(ValueError, match="one CSV"):
        load_binance_klines(archive)


def _vol_path():
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=3, freq="6h", tz="UTC"),
        "spot": 100 * np.exp([0.0, 0.02, 0.01]),
    })


def test_volatility_uses_sample_std_and_actual_grid():
    # The two returns differ by 0.03; their sample std is 0.03/sqrt(2).
    expected = (0.03 / np.sqrt(2)) / np.sqrt(0.25 / 365)
    assert estimate_volatility(_vol_path()) == pytest.approx(expected)


@pytest.mark.parametrize(
    "edit",
    [
        lambda df: df.iloc[:2],
        lambda df: df.drop(columns="spot"),
        lambda df: df.assign(spot=[100, np.nan, 105]),
        lambda df: df.assign(spot=[100, np.inf, 105]),
        lambda df: df.assign(spot=[100, 0, 105]),
        lambda df: df.assign(timestamp=df["timestamp"].dt.tz_localize(None)),
        lambda df: df.assign(timestamp=df["timestamp"].mask(df.index == 0)),
        lambda df: df.assign(timestamp=df["timestamp"].mask(df.index == 1, df["timestamp"].iloc[0])),
        lambda df: df.assign(timestamp=df["timestamp"] + pd.to_timedelta([0, 0, 1], unit="s")),
        lambda df: df.iloc[::-1],
    ],
)
def test_volatility_rejects_invalid_paths(edit):
    with pytest.raises(ValueError):
        estimate_volatility(edit(_vol_path()))
