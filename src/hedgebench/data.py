"""Read local five-minute Binance spot data and estimate historical volatility."""

import csv
from io import TextIOWrapper
from math import isfinite, sqrt
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

_SECONDS_PER_YEAR = 365 * 24 * 60 * 60
_FIVE_MINUTES = np.timedelta64(5, "m")
_KLINE_COLUMNS = 12


def _intervals(timestamps: pd.Series) -> pd.Series:
    if (
        not isinstance(timestamps.dtype, pd.DatetimeTZDtype)
        or str(timestamps.dt.tz) != "UTC"
        or timestamps.isna().any()
    ):
        raise ValueError("timestamp must contain valid UTC-aware datetimes")
    intervals = timestamps.diff().iloc[1:]
    if not (intervals > np.timedelta64(0, "us")).all():
        raise ValueError("timestamps must be strictly increasing (no duplicates)")
    return intervals


def load_binance_klines(path: str | Path) -> pd.DataFrame:
    """Read a ZIP containing one headerless Binance spot kline CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a local five-minute Binance spot ZIP using microsecond
        open timestamps, such as either of the bundled 2025 archives.

    Returns
    -------
    pandas.DataFrame
        A UTC-aware datetime column named timestamp and a float column
        named spot, taken from each kline's open time and open price in
        file order.

    Raises
    ------
    OSError
        If the archive cannot be opened or read from the filesystem.
    ValueError
        If the archive/CSV is malformed or empty, has the wrong number
        of CSV columns, contains an invalid open time or price, or has
        duplicate, unordered, or non-five-minute timestamps.
    """
    open_times = []
    opens = []
    try:
        with ZipFile(path) as archive:
            members = [
                member for member in archive.infolist()
                if not member.is_dir() and member.filename.lower().endswith(".csv")
            ]
            if len(members) != 1:
                raise ValueError("expected exactly one CSV in the Binance ZIP")
            with archive.open(members[0]) as raw, TextIOWrapper(raw, encoding="utf-8") as source:
                for number, row in enumerate(csv.reader(source, strict=True), start=1):
                    if len(row) != _KLINE_COLUMNS:
                        raise ValueError(f"row {number}: expected {_KLINE_COLUMNS} kline columns")
                    try:
                        open_time = int(row[0])
                        price = float(row[1])
                    except ValueError as exc:
                        raise ValueError(f"row {number}: invalid open time or price") from exc
                    if not isfinite(price) or price <= 0.0:
                        raise ValueError(f"row {number}: open price must be positive and finite")
                    open_times.append(open_time)
                    opens.append(price)
    except (BadZipFile, csv.Error, UnicodeError) as exc:
        raise ValueError("invalid Binance ZIP or CSV") from exc

    if not open_times:
        raise ValueError("Binance CSV is empty")
    try:
        timestamps = pd.to_datetime(open_times, unit="us", utc=True)
    except (ValueError, OverflowError) as exc:
        raise ValueError("open timestamps are outside the supported datetime range") from exc
    result = pd.DataFrame({"timestamp": timestamps, "spot": opens})
    if not (_intervals(result["timestamp"]) == _FIVE_MINUTES).all():
        raise ValueError("expected timestamps spaced exactly five minutes apart")
    return result


def estimate_volatility(path: pd.DataFrame) -> float:
    """Estimate annualized volatility from equally spaced spot observations.

    Parameters
    ----------
    path : pandas.DataFrame
        At least three rows with strictly increasing, equally spaced
        UTC-aware datetimes in timestamp and positive finite prices in
        spot.

    Returns
    -------
    float
        Sample standard deviation of consecutive log returns (ddof=1),
        divided by the square root of the step length in 365-day years.

    Raises
    ------
    ValueError
        If required columns or rows are missing, timestamps are invalid
        or not equally spaced, or prices are not positive finite numbers.
    """
    if (
        not isinstance(path, pd.DataFrame) or not path.columns.is_unique
        or not {"timestamp", "spot"}.issubset(path.columns) or len(path) < 3
    ):
        raise ValueError("path must contain timestamp and spot columns and at least three rows")
    intervals = _intervals(path["timestamp"])
    interval = intervals.iloc[0]
    if not (intervals == interval).all():
        raise ValueError("volatility estimation requires equally spaced timestamps")
    if pd.api.types.is_complex_dtype(path["spot"]):
        raise ValueError("spot prices must be real numbers")
    try:
        spots = path["spot"].to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("spot prices must be numeric") from exc
    if not np.isfinite(spots).all() or (spots <= 0.0).any():
        raise ValueError("spot prices must be positive and finite")

    log_returns = np.diff(np.log(spots))
    dt_years = (interval / np.timedelta64(1, "s")) / _SECONDS_PER_YEAR
    return float(log_returns.std(ddof=1) / sqrt(dt_years))
