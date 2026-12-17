"""
Quarterly market-data retrieval with UTC normalisation and chunk failure surfacing.
"""

from __future__ import annotations

import logging
import warnings

import pandas as pd
import yfinance as yf

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamp

logger = logging.getLogger(__name__)

_DOWNLOAD_ERRORS = (OSError, RuntimeError, ValueError, KeyError)


def _download_chunk(
    ticker: str,
    start: str,
    end: str,
    interval: str,
) -> pd.DataFrame:
    """Download a single date chunk from yfinance with multi_level_index fallback."""
    try:
        return yf.download(
            tickers=ticker,
            start=start,
            end=end,
            interval=interval,
            multi_level_index=False,
            auto_adjust=True,
            progress=False,
        )
    except TypeError:
        return yf.download(
            tickers=ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )


def fetch_quarterly_data(
    ticker,
    time_dict,
    period="quarterly",
    interval="1h",
    min_start: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """
    Fetch stock data from Yahoo Finance for specified quarters and years,
    bypassing API limitations by breaking requests into quarterly windows.

    Each non-empty chunk is normalised to UTC before concatenation so mixed
    DST offsets across quarters never degrade the index to ``object`` dtype.
    Transient download failures on individual chunks are logged, surfaced via
    a ``RuntimeWarning``, and recorded in ``result.attrs["failed_chunks"]``.

    Parameters
    ----------
    ticker : str
        The stock ticker symbol.
    time_dict : dict
        Mapping of year (int or ``'yyyy'`` string) to an iterable of quarter
        numbers in ``{1, 2, 3, 4}``.
    period : str, default="quarterly"
        Chunking period (currently only ``"quarterly"`` is supported).
    interval : str, default="1h"
        Bar interval forwarded to ``yfinance.download``.
    min_start : pd.Timestamp, str, or None, optional
        Optional inclusive lower-bound timestamp/date. Quarters whose exclusive
        end date is on or before ``min_start`` are skipped, and a straddling
        first quarter's ``start`` date is clamped to ``min_start``'s UTC date
        (``YYYY-MM-DD``).

    Returns
    -------
    pd.DataFrame
        A chronologically sorted, UTC-indexed DataFrame combining all
        retrieved quarters, with ``attrs["failed_chunks"]`` listing any
        ``(year, quarter, error_type)`` tuples that failed.
    """
    if period not in ["quarterly"]:
        raise ValueError("period must be 'quarterly'")

    all_period = {
        1: ("01-01", "04-01"),  # Q1 (end is exclusive in yfinance)
        2: ("04-01", "07-01"),  # Q2
        3: ("07-01", "10-01"),  # Q3
        4: ("10-01", "01-01"),  # Q4 (rolls into year + 1)
    }

    data_frames: list[pd.DataFrame] = []
    failed_chunks: list[tuple[int, int, str]] = []

    min_start_date: str | None = None
    if min_start is not None:
        min_start_ts = normalise_utc_timestamp(min_start)
        if not pd.isna(min_start_ts):
            min_start_date = min_start_ts.strftime("%Y-%m-%d")

    for year, timeframes in time_dict.items():
        year_int = int(year)
        for t in timeframes:
            if isinstance(t, bool) or t not in all_period:
                raise ValueError(
                    f"Invalid quarter {t!r} for year {year_int}; expected one of 1, 2, 3, 4."
                )
            start, end = all_period[t]
            end_year = year_int + 1 if t == 4 else year_int
            chunk_start = f"{year_int}-{start}"
            chunk_end = f"{end_year}-{end}"
            if min_start_date is not None:
                if chunk_end <= min_start_date:
                    continue
                if chunk_start < min_start_date:
                    chunk_start = min_start_date
            try:
                new = _download_chunk(
                    ticker=ticker,
                    start=chunk_start,
                    end=chunk_end,
                    interval=interval,
                )
            except _DOWNLOAD_ERRORS as exc:
                err_name = type(exc).__name__
                logger.error(f"Failed to fetch data for {year_int} Q{t}: {err_name}")
                failed_chunks.append((year_int, t, err_name))
                continue

            if new is not None and not new.empty:
                chunk = new.copy()
                if isinstance(chunk.columns, pd.MultiIndex):
                    chunk.columns = chunk.columns.get_level_values(0)
                chunk = normalise_utc_index(chunk)
                data_frames.append(chunk)

    if failed_chunks:
        warnings.warn(
            f"Partial chunk failure while fetching {ticker}: {len(failed_chunks)} "
            f"quarter(s) failed ({failed_chunks}).",
            RuntimeWarning,
            stacklevel=2,
        )

    if not data_frames:
        empty = pd.DataFrame()
        empty.attrs["failed_chunks"] = failed_chunks
        return empty

    data = pd.concat(data_frames)
    if data.empty:
        data.attrs["failed_chunks"] = failed_chunks
        return data

    data = data[~data.index.duplicated(keep="first")].sort_index()
    data.attrs["failed_chunks"] = failed_chunks
    return data
