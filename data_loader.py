"""Price data for the regime detection pipeline.

The pipeline needs one series of daily closing prices. This module gets it from
one of three places, in order of preference:

1. a CSV file the caller names explicitly,
2. a CSV cache written by an earlier run,
3. a fresh download through ``yfinance``.

It also contains a synthetic regime-switching generator, so the whole pipeline
can be exercised offline without touching the network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class DataUnavailableError(RuntimeError):
    """Raised when no price series can be produced (offline and no cache)."""


# Column names accepted in a user supplied CSV, in order of preference.
PRICE_COLUMNS = ("close", "adj close", "adj_close", "price", "last")


def cache_file(data_dir: str, ticker: str, start: str, end: str) -> Path:
    """Return the cache path for one ticker and one date range."""
    safe_ticker = str(ticker).replace("/", "-").replace("\\", "-").upper()
    return Path(data_dir) / f"{safe_ticker}_{start}_{end}.csv"


def _slice(series: pd.Series, start: Optional[str], end: Optional[str]) -> pd.Series:
    """Keep only the rows inside [start, end] when bounds are given."""
    result = series.sort_index()
    if start:
        result = result[result.index >= pd.Timestamp(start)]
    if end:
        result = result[result.index <= pd.Timestamp(end)]
    if result.empty:
        raise DataUnavailableError(
            f"No rows between {start} and {end}; check the dates in config.yaml"
        )
    return result


def read_price_csv(path: Path) -> pd.Series:
    """Read a CSV with a date column and a close price column."""
    path = Path(path)
    if not path.exists():
        raise DataUnavailableError(f"CSV file not found: {path}")

    frame = pd.read_csv(path)
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    date_column = lowered.get("date") or lowered.get("datetime") or lowered.get("timestamp")
    price_column = next(
        (lowered[name] for name in PRICE_COLUMNS if name in lowered), None
    )
    if date_column is None or price_column is None:
        raise DataUnavailableError(
            f"{path} must have a date column and a close price column; "
            f"found {list(frame.columns)}"
        )

    series = pd.Series(
        pd.to_numeric(frame[price_column], errors="coerce").to_numpy(dtype=float),
        index=pd.to_datetime(frame[date_column], errors="coerce"),
        name="close",
    )
    series = series[series.index.notna()].dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if series.empty:
        raise DataUnavailableError(f"No usable price rows in {path}")
    return series


def download_prices(ticker: str, start: str, end: str) -> pd.Series:
    """Download daily closes for one ticker from Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DataUnavailableError(
            "yfinance is not installed, so prices cannot be downloaded. "
            "Run `pip install -r requirements.txt`, or pass --csv with a local file."
        ) from exc

    try:
        frame = yf.download(
            ticker, start=start, end=end, progress=False, auto_adjust=True
        )
    except Exception as exc:  # network errors surface in many shapes
        raise DataUnavailableError(
            f"Downloading {ticker} failed ({exc}). "
            "There may be no network access; pass --csv with a local price file, "
            "keep a cached CSV in the data directory, or run with --synthetic."
        ) from exc

    if frame is None or frame.empty:
        raise DataUnavailableError(
            f"Yahoo Finance returned no rows for {ticker} between {start} and {end}. "
            "Check the ticker and dates, or pass --csv with a local price file."
        )

    close = frame["Close"]
    if isinstance(close, pd.DataFrame):  # single ticker sometimes returns two levels
        close = close.iloc[:, 0]
    series = close.astype(float).dropna().rename("close")
    series.index = pd.to_datetime(series.index)
    if getattr(series.index, "tz", None) is not None:
        series.index = series.index.tz_localize(None)
    return series


def save_prices(prices: pd.Series, path: Path) -> None:
    """Write a price series to CSV, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.rename("close").to_frame().to_csv(path, index_label="date")


def load_prices(
    ticker: str,
    start: str,
    end: str,
    data_dir: str = "data",
    csv_path: Optional[str] = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.Series:
    """Return daily closes for a ticker, from CSV, cache or the network.

    Raises
    ------
    DataUnavailableError
        When there is no CSV, no cache and no working download.
    """
    if csv_path:
        return _slice(read_price_csv(Path(csv_path)), start, end)

    cache = cache_file(data_dir, ticker, start, end)
    if use_cache and not refresh and cache.exists():
        return _slice(read_price_csv(cache), start, end)

    series = _slice(download_prices(ticker, start, end), start, end)
    try:
        save_prices(series, cache)
    except OSError:
        # Caching is a convenience; a read-only data directory must not stop a run.
        pass
    return series


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns, with NaN, infinite and non-positive prices removed."""
    clean = pd.Series(prices, dtype=float)
    clean = clean[clean > 0]
    returns = np.log(clean).diff()
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    returns.name = "log_return"
    return returns


def generate_synthetic_prices(
    n_days: int = 2600,
    seed: int = 42,
    start: str = "2015-01-05",
    start_price: float = 100.0,
) -> pd.Series:
    """Simulate prices from a three-state regime-switching model.

    The states are calm, volatile and trending. Each has its own drift and
    volatility, and a Markov chain moves the series between them. This exists so
    the pipeline can be run and tested with no network access; it is not market
    data and nothing measured on it says anything about real markets.
    """
    rng = np.random.default_rng(seed)
    means = np.array([0.0006, -0.0005, 0.0003])
    vols = np.array([0.006, 0.022, 0.010])
    transition = np.array(
        [
            [0.980, 0.010, 0.010],
            [0.040, 0.940, 0.020],
            [0.020, 0.030, 0.950],
        ]
    )

    states = np.zeros(n_days, dtype=int)
    for day in range(1, n_days):
        states[day] = rng.choice(3, p=transition[states[day - 1]])

    returns = rng.normal(means[states], vols[states])
    prices = start_price * np.exp(np.cumsum(returns))
    index = pd.bdate_range(start=start, periods=n_days)
    return pd.Series(prices, index=index, name="close")
