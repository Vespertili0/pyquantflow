"""
SQLite market-data persistence manager with corporate-action split seam
reconciliation, canonical UTC ISO-8601 storage, and strict OHLCV sanitisation.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from itertools import repeat

import numpy as np
import pandas as pd
import yfinance as yf

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamp

from .quarterly_pull import fetch_quarterly_data

logger = logging.getLogger(__name__)

_FETCH_ERRORS = (OSError, RuntimeError, ValueError, KeyError)
_BATCH_ERRORS = _FETCH_ERRORS + (sqlite3.Error,)
_OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


class DatabaseManager:
    """
    SQLite manager for local-first OHLCV market data persistence.

    Stores ticker metadata in ``tickers`` and historical OHLCV bars with
    canonical UTC ISO-8601 timestamps in ``price_data``, reconciling
    corporate-action split seams atomically via SQLite savepoints.

    Parameters
    ----------
    db_path : str, default "stocks.db"
        Filesystem path, SQLite URI, or ``":memory:"`` for the market database.
    split_drift_tol : float, default 1e-4
        Maximum relative Close-price drift tolerated across overlapping refresh
        bars before triggering an atomic full-history re-fetch.

    Raises
    ------
    ValueError
        If ``split_drift_tol`` is non-finite or negative.
    """

    _DEFAULT_INTERVAL = "1h"
    _SPLIT_DRIFT_TOL = 1e-4
    _HOURLY_LOOKBACK_DAYS = 729
    _UPDATE_OVERLAP_DAYS = 5

    _SQL_INSERT_TICKER = (
        "INSERT INTO tickers (ticker, interval, last_updated) VALUES (?, ?, ?)"
    )
    _SQL_UPDATE_TICKER_TIME = "UPDATE tickers SET last_updated = ? WHERE id = ?"
    _SQL_SELECT_TICKER = (
        "SELECT id, last_updated, interval FROM tickers WHERE ticker = ?"
    )
    _SQL_SELECT_MAX_DATETIME = (
        "SELECT MAX(datetime) FROM price_data WHERE ticker_id = ?"
    )
    _SQL_SELECT_MIN_DATETIME = (
        "SELECT MIN(datetime) FROM price_data WHERE ticker_id = ?"
    )
    _SQL_INSERT_PRICE_DATA = """
        INSERT OR IGNORE INTO price_data (ticker_id, datetime, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    _SQL_SELECT_PRICE_DATA = """
        SELECT datetime, open, high, low, close, volume
        FROM price_data
        WHERE ticker_id = ?
        ORDER BY datetime
    """

    def __init__(self, db_path="stocks.db", split_drift_tol: float = _SPLIT_DRIFT_TOL):
        db_path_str = str(db_path)
        is_uri = db_path_str.startswith("file:")
        is_memory = (
            db_path_str == ":memory:"
            or db_path_str.startswith("file::memory:")
            or "mode=memory" in db_path_str
        )
        if not is_memory and not is_uri:
            db_dir = os.path.dirname(os.path.abspath(db_path))
            if db_dir and not os.path.exists(db_dir):
                os.makedirs(db_dir)
        self.split_drift_tol = float(split_drift_tol)
        if not np.isfinite(self.split_drift_tol) or self.split_drift_tol < 0.0:
            raise ValueError(
                f"split_drift_tol must be finite and non-negative, got {split_drift_tol!r}."
            )
        self._is_memory = is_memory
        self.conn = sqlite3.connect(db_path, uri=is_uri)
        self.create_tables()

    @staticmethod
    def _default_start_year() -> int:
        """Compute the default historical start year dynamically from today's date."""
        return datetime.now(UTC).year - 5

    @staticmethod
    def _format_utc_iso(ts: pd.Timestamp) -> str:
        """Format a UTC Timestamp as canonical ISO-8601 with explicit '+00:00' offset."""
        return ts.isoformat(sep=" ")

    def create_tables(self):
        """Create the ``tickers`` and ``price_data`` tables and supporting index."""
        self.conn.execute("PRAGMA foreign_keys = ON;")
        if not getattr(self, "_is_memory", False):
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA synchronous = NORMAL;")

        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tickers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT UNIQUE NOT NULL,
                interval TEXT DEFAULT '1h',
                first_added TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP
            )
        """)

        # Check if interval column exists (for migration)
        cursor.execute("PRAGMA table_info(tickers)")
        columns = [info[1] for info in cursor.fetchall()]
        if "interval" not in columns:
            try:
                cursor.execute(
                    "ALTER TABLE tickers ADD COLUMN interval TEXT DEFAULT '1h'"
                )
            except sqlite3.OperationalError:
                # Column might have been added concurrently
                pass

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS price_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker_id INTEGER,
                datetime TIMESTAMP,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                FOREIGN KEY(ticker_id) REFERENCES tickers(id),
                UNIQUE(ticker_id, datetime)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_data_ticker_datetime
            ON price_data (ticker_id, datetime)
        """)
        self.conn.commit()

    def close(self):
        """Close the database connection."""
        if self.conn:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _download_with_fallback(
        self,
        ticker: str,
        interval: str,
        start=None,
    ) -> pd.DataFrame:
        """Download market data via yfinance with multi_level_index=False fallback."""
        kwargs = {
            "interval": interval,
            "progress": False,
            "auto_adjust": True,
            "multi_level_index": False,
        }
        if start is not None:
            kwargs["start"] = start

        try:
            return yf.download(ticker, **kwargs)
        except TypeError:
            kwargs.pop("multi_level_index", None)
            return yf.download(ticker, **kwargs)

    @staticmethod
    def _build_quarterly_time_dict(start_ts: pd.Timestamp) -> dict[int, list[int]]:
        """Build a year -> quarters mapping honouring start_ts and capping at the current quarter."""
        now = datetime.now(UTC)
        current_year = now.year
        current_quarter = (now.month - 1) // 3 + 1
        start_year = start_ts.year
        start_quarter = (start_ts.month - 1) // 3 + 1
        time_dict: dict[int, list[int]] = {}
        for year in range(start_year, current_year + 1):
            first_q = start_quarter if year == start_year else 1
            last_q = current_quarter if year == current_year else 4
            if first_q <= last_q:
                time_dict[year] = list(range(first_q, last_q + 1))
        return time_dict

    def _fetch_history(
        self,
        ticker: str,
        interval: str,
        start_ts: pd.Timestamp,
        start_arg,
        *,
        clip_to_start: bool = False,
    ) -> pd.DataFrame:
        """
        Route historical fetches according to interval:
        - '1h': chunked via fetch_quarterly_data and optionally clipped to >= start_ts.
        - All other intervals ('1d', '15m', etc.): direct yf.download with exact interval.
        """
        if interval == "1h":
            time_dict = self._build_quarterly_time_dict(start_ts)
            df = fetch_quarterly_data(ticker, time_dict, min_start=start_ts)
            if clip_to_start and df is not None and not df.empty:
                failed_chunks = df.attrs.get("failed_chunks")
                df = normalise_utc_index(df)
                df = df[df.index >= start_ts]
                if failed_chunks is not None:
                    df.attrs["failed_chunks"] = failed_chunks
            return df

        return self._download_with_fallback(ticker, interval=interval, start=start_arg)

    def _sanitise_ohlcv(self, df: pd.DataFrame | None) -> pd.DataFrame:
        """
        Flatten MultiIndex columns, normalise timestamps to UTC, and drop any
        rows containing NaT timestamps or NaN / non-finite OHLCV values.
        """
        if df is None or df.empty:
            return pd.DataFrame()

        clean = df.copy()
        if isinstance(clean.columns, pd.MultiIndex):
            clean.columns = clean.columns.get_level_values(0)
            clean = clean.loc[:, ~clean.columns.duplicated(keep="first")]

        clean = normalise_utc_index(clean)

        # Drop NaT timestamps
        valid_time_mask = ~pd.isna(clean.index)
        if not valid_time_mask.all():
            clean = clean.loc[valid_time_mask]

        if clean.empty:
            return clean

        # Ensure all required OHLCV columns are finite numbers
        ohlcv_values = clean[list(_OHLCV_COLUMNS)].apply(pd.to_numeric, errors="coerce")
        finite_mask = np.isfinite(ohlcv_values.to_numpy(dtype=np.float64)).all(axis=1)
        dropped = int((~finite_mask).sum())
        if dropped > 0:
            logger.warning(
                f"Filtered out {dropped} row(s) with NaN or non-finite OHLCV values."
            )
            clean = clean.loc[finite_mask]

        return clean

    def add_ticker(
        self,
        ticker,
        start_date=None,
        start_year=None,
        interval=None,
        commit=True,
        skip_check=False,
    ):
        """
        Add a new ticker to the database.

        Fetches historical data using ``fetch_quarterly_data`` (for ``"1h"``) or
        direct ``yfinance.download`` (for ``"1d"`` and all other intervals).
        """
        interval = interval or self._DEFAULT_INTERVAL

        cursor = self.conn.cursor()

        if not skip_check:
            cursor.execute(self._SQL_SELECT_TICKER, (ticker,))
            row = cursor.fetchone()

            if row:
                logger.info(f"Ticker {ticker} already exists. Updating instead.")
                # Pass ticker_id and interval to avoid redundant queries
                self._update_ticker_internal(ticker, row[0], row[2], commit=commit)
                return

        # Determine start date
        if start_date is not None:
            try:
                start_ts = normalise_utc_timestamp(start_date)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid start_date: {start_date!r}") from exc
            if pd.isna(start_ts):
                raise ValueError(f"Invalid start_date: {start_date!r}")
            start_arg = start_date
        else:
            if start_year is None and interval == "1h":
                start_ts = normalise_utc_timestamp(
                    datetime.now(UTC) - timedelta(days=self._HOURLY_LOOKBACK_DAYS)
                )
                start_arg = start_ts.strftime("%Y-%m-%d")
            else:
                if start_year is None:
                    start_year = self._default_start_year()
                start_arg = f"{start_year}-01-01"
                start_ts = normalise_utc_timestamp(start_arg)

        logger.info(
            f"Fetching initial data for {ticker} from {start_arg} (interval={interval})..."
        )

        try:
            df = self._fetch_history(
                ticker,
                interval,
                start_ts,
                start_arg,
                clip_to_start=(start_date is not None),
            )
            failed_chunks = df.attrs.get("failed_chunks") if df is not None else None
            if failed_chunks:
                logger.warning(
                    f"Initial fetch for {ticker} had {len(failed_chunks)} failed "
                    f"chunk(s) ({failed_chunks}). Aborting ticker registration."
                )
                return
            df = self._sanitise_ohlcv(df)
        except _FETCH_ERRORS as exc:
            logger.error(f"Error fetching data for {ticker}: {type(exc).__name__}")
            return

        if df.empty:
            logger.warning(f"No valid data found for {ticker}")
            return

        cursor.execute(self._SQL_INSERT_TICKER, (ticker, interval, datetime.now(UTC)))
        ticker_id = cursor.lastrowid

        self._insert_price_data(ticker_id, df, already_sanitised=True)

        if commit:
            self.conn.commit()

        logger.info(f"Added {ticker} with {len(df)} records.")

    def update_ticker(self, ticker, commit=True):
        """
        Update an existing ticker with new data since the last entry,
        automatically reconciling corporate-action split seams.
        """
        cursor = self.conn.cursor()
        cursor.execute(self._SQL_SELECT_TICKER, (ticker,))
        row = cursor.fetchone()
        if not row:
            logger.warning(f"Ticker {ticker} not found. Adding instead.")
            self.add_ticker(ticker, commit=commit)
            return

        self._update_ticker_internal(ticker, row[0], row[2], commit=commit)

    def _has_corporate_action_drift(
        self,
        ticker: str,
        ticker_id: int,
        overlap_df: pd.DataFrame,
    ) -> bool:
        """
        Compare overlapping boundary bars against stored Close prices.

        Returns True when relative drift ``|fetched_close - stored_close| / stored_close``
        exceeds ``self.split_drift_tol``.
        """
        if overlap_df.empty:
            return False

        overlap_keys = [self._format_utc_iso(ts) for ts in overlap_df.index]
        cursor = self.conn.cursor()
        stored_closes: dict[str, float] = {}
        for i in range(0, len(overlap_keys), 900):
            chunk = overlap_keys[i : i + 900]
            placeholders = ",".join(["?"] * len(chunk))
            cursor.execute(
                f"SELECT datetime, close FROM price_data "
                f"WHERE ticker_id = ? AND datetime IN ({placeholders})",
                [ticker_id, *chunk],
            )
            for row in cursor.fetchall():
                stored_closes[row[0]] = row[1]

        for ts, fetched_close in zip(
            overlap_df.index, overlap_df["Close"], strict=True
        ):
            key = self._format_utc_iso(ts)
            stored_close = stored_closes.get(key)
            if (
                stored_close is None
                or not np.isfinite(stored_close)
                or stored_close <= 0
            ):
                continue
            rel_drift = abs(float(fetched_close) - float(stored_close)) / abs(
                float(stored_close)
            )
            if rel_drift > self.split_drift_tol:
                logger.warning(
                    f"Corporate-action price drift detected for {ticker} at {key}: "
                    f"stored={stored_close}, fetched={fetched_close} "
                    f"(rel_drift={rel_drift:.6f} > {self.split_drift_tol}). "
                    f"Triggering atomic full-history refresh."
                )
                return True
        return False

    def _refresh_full_history_atomic(
        self,
        ticker: str,
        ticker_id: int,
        interval: str,
        commit: bool = True,
    ) -> None:
        """
        Re-fetch the ticker's full adjusted history from its earliest stored bar
        and atomically swap ``price_data`` inside a SQLite SAVEPOINT.
        """
        cursor = self.conn.cursor()
        cursor.execute(self._SQL_SELECT_MIN_DATETIME, (ticker_id,))
        row = cursor.fetchone()
        first_date_str = row[0] if row else None
        if not first_date_str:
            return

        first_ts = normalise_utc_timestamp(first_date_str)
        try:
            full_df = self._fetch_history(
                ticker, interval, first_ts, first_ts, clip_to_start=True
            )
            failed_chunks = (
                full_df.attrs.get("failed_chunks") if full_df is not None else None
            )
            if failed_chunks:
                logger.warning(
                    f"Full-history refresh for {ticker} had {len(failed_chunks)} failed "
                    f"chunk(s) ({failed_chunks}). Preserving existing history."
                )
                return
            full_df = self._sanitise_ohlcv(full_df)
        except _FETCH_ERRORS as exc:
            logger.error(
                f"Full-history refresh failed for {ticker}: {type(exc).__name__}. "
                f"Preserving existing history."
            )
            return

        if full_df.empty:
            logger.warning(
                f"Full-history refresh returned no valid data for {ticker}. "
                f"Preserving existing history."
            )
            return

        full_df = full_df.sort_index()
        refresh_start_iso = self._format_utc_iso(full_df.index[0])

        cursor.execute(
            "SELECT COUNT(*) FROM price_data WHERE ticker_id = ? AND datetime < ?",
            (ticker_id, refresh_start_iso),
        )
        older_count = int(cursor.fetchone()[0])

        price_ratio: float | None = None
        seam_key: str | None = None
        if older_count > 0:
            cursor.execute(
                "SELECT datetime, close FROM price_data "
                "WHERE ticker_id = ? AND datetime >= ? ORDER BY datetime",
                (ticker_id, refresh_start_iso),
            )
            stored_closes = {row[0]: row[1] for row in cursor.fetchall()}
            for ts, fetched_close in zip(full_df.index, full_df["Close"], strict=True):
                key = self._format_utc_iso(ts)
                stored_close = stored_closes.get(key)
                if (
                    stored_close is None
                    or not np.isfinite(stored_close)
                    or stored_close <= 0.0
                    or not np.isfinite(fetched_close)
                    or float(fetched_close) <= 0.0
                ):
                    continue
                ratio = float(fetched_close) / float(stored_close)
                if np.isfinite(ratio) and ratio > 0.0:
                    price_ratio = ratio
                    seam_key = key
                    break

            if price_ratio is None:
                logger.warning(
                    f"Full-history refresh for {ticker} starts at {refresh_start_iso}, "
                    f"leaving {older_count} older bar(s) with no valid overlapping seam "
                    f"to rescale. Preserving existing history."
                )
                return

        if not commit and not self.conn.in_transaction:
            self.conn.execute("BEGIN")
        cursor.execute("SAVEPOINT split_refresh")
        try:
            if older_count > 0:
                cursor.execute(
                    """
                    UPDATE price_data
                    SET open = open * ?,
                        high = high * ?,
                        low = low * ?,
                        close = close * ?,
                        volume = volume / ?
                    WHERE ticker_id = ? AND datetime < ?
                    """,
                    (
                        price_ratio,
                        price_ratio,
                        price_ratio,
                        price_ratio,
                        price_ratio,
                        ticker_id,
                        refresh_start_iso,
                    ),
                )
                cursor.execute(
                    "DELETE FROM price_data WHERE ticker_id = ? AND datetime >= ?",
                    (ticker_id, refresh_start_iso),
                )
            else:
                cursor.execute(
                    "DELETE FROM price_data WHERE ticker_id = ?", (ticker_id,)
                )
            self._insert_price_data(ticker_id, full_df, already_sanitised=True)
            cursor.execute(self._SQL_UPDATE_TICKER_TIME, (datetime.now(UTC), ticker_id))
            cursor.execute("RELEASE SAVEPOINT split_refresh")
        except Exception:
            cursor.execute("ROLLBACK TO SAVEPOINT split_refresh")
            cursor.execute("RELEASE SAVEPOINT split_refresh")
            raise

        if commit:
            self.conn.commit()

        if older_count > 0:
            logger.info(
                f"Atomically refreshed {ticker} with {len(full_df)} adjusted records "
                f"and rescaled {older_count} older bar(s) prior to {refresh_start_iso} "
                f"by ratio {price_ratio:.6f} at seam {seam_key}."
            )
        else:
            logger.info(
                f"Atomically refreshed {ticker} with {len(full_df)} adjusted records."
            )

    def _update_ticker_internal(
        self,
        ticker,
        ticker_id,
        interval,
        commit=True,
        last_date_str=None,
        skip_max_date_lookup=False,
    ):
        """
        Internal method to update a ticker, avoiding redundant database queries
        and reconciling corporate-action price drift on overlapping boundary bars.
        """
        interval = interval or self._DEFAULT_INTERVAL
        cursor = self.conn.cursor()

        if not skip_max_date_lookup:
            cursor.execute(self._SQL_SELECT_MAX_DATETIME, (ticker_id,))
            last_date_str = cursor.fetchone()[0]

        if not last_date_str:
            logger.warning(
                f"No previous data found for {ticker}. Attempting fresh fetch."
            )
            try:
                df = self._download_with_fallback(ticker, interval=interval)
                df = self._sanitise_ohlcv(df)
            except _FETCH_ERRORS as exc:
                logger.error(
                    f"Error establishing baseline for {ticker}: {type(exc).__name__}"
                )
                return

            if not df.empty:
                self._insert_price_data(ticker_id, df, already_sanitised=True)
                cursor.execute(
                    self._SQL_UPDATE_TICKER_TIME, (datetime.now(UTC), ticker_id)
                )
                if commit:
                    self.conn.commit()
                logger.info(f"Updated {ticker} with {len(df)} new records.")
            return

        last_date = normalise_utc_timestamp(last_date_str)
        fetch_start = last_date - pd.Timedelta(days=self._UPDATE_OVERLAP_DAYS)

        logger.info(f"Updating {ticker} from {last_date} (interval={interval})...")

        try:
            new_data = self._download_with_fallback(
                ticker, interval=interval, start=fetch_start
            )
            new_data = self._sanitise_ohlcv(new_data)
        except _FETCH_ERRORS as exc:
            logger.error(f"Error updating data for {ticker}: {type(exc).__name__}")
            return

        if new_data.empty:
            logger.info(f"No new data for {ticker}.")
            return

        # Detect corporate-action split/dividend drift on overlapping boundary bars
        overlap_df = new_data[new_data.index <= last_date]
        if self._has_corporate_action_drift(ticker, ticker_id, overlap_df):
            self._refresh_full_history_atomic(
                ticker, ticker_id, interval, commit=commit
            )
            return

        new_data = new_data[new_data.index > last_date]

        if new_data.empty:
            logger.info(f"No new data after filtering for {ticker}.")
            return

        self._insert_price_data(ticker_id, new_data, already_sanitised=True)

        cursor.execute(self._SQL_UPDATE_TICKER_TIME, (datetime.now(UTC), ticker_id))

        if commit:
            self.conn.commit()

        logger.info(f"Updated {ticker} with {len(new_data)} new records.")

    def update_tickers_batch(self, tickers_list):
        """
        Update multiple tickers and commit once at the end.

        Duplicate ticker symbols are deduplicated in order so new tickers never
        collide on the ``UNIQUE(ticker)`` constraint.
        """
        unique_tickers = list(dict.fromkeys(tickers_list))
        cursor = self.conn.cursor()

        # 1. Fetch ticker_id and interval for all existing tickers in bulk
        ticker_info = {}
        for i in range(0, len(unique_tickers), 900):
            chunk = unique_tickers[i : i + 900]
            placeholders = ",".join(["?"] * len(chunk))
            query = f"SELECT ticker, id, interval FROM tickers WHERE ticker IN ({placeholders})"
            cursor.execute(query, chunk)
            for row in cursor.fetchall():
                ticker_info[row[0]] = (row[1], row[2])

        # 2. Fetch max datetimes for existing tickers in bulk
        max_datetimes = {}
        ticker_ids = [info[0] for info in ticker_info.values()]
        for i in range(0, len(ticker_ids), 900):
            chunk = ticker_ids[i : i + 900]
            placeholders = ",".join(["?"] * len(chunk))
            query = f"SELECT ticker_id, MAX(datetime) FROM price_data WHERE ticker_id IN ({placeholders}) GROUP BY ticker_id"
            cursor.execute(query, chunk)
            for row in cursor.fetchall():
                max_datetimes[row[0]] = row[1]

        # 3. Perform the updates inside per-ticker SQLite savepoints
        if unique_tickers and not self.conn.in_transaction:
            self.conn.execute("BEGIN")

        for ticker in unique_tickers:
            cursor.execute("SAVEPOINT batch_ticker")
            try:
                if ticker not in ticker_info:
                    logger.warning(
                        f"Ticker {ticker} not found in batch update. Adding instead."
                    )
                    self.add_ticker(ticker, commit=False, skip_check=True)
                else:
                    ticker_id, interval = ticker_info[ticker]
                    last_date_str = max_datetimes.get(ticker_id)
                    self._update_ticker_internal(
                        ticker,
                        ticker_id,
                        interval,
                        commit=False,
                        last_date_str=last_date_str,
                        skip_max_date_lookup=True,
                    )
            except _BATCH_ERRORS as exc:
                cursor.execute("ROLLBACK TO SAVEPOINT batch_ticker")
                cursor.execute("RELEASE SAVEPOINT batch_ticker")
                logger.error(f"Error updating {ticker} in batch: {type(exc).__name__}")
            except Exception:
                cursor.execute("ROLLBACK TO SAVEPOINT batch_ticker")
                cursor.execute("RELEASE SAVEPOINT batch_ticker")
                raise
            else:
                cursor.execute("RELEASE SAVEPOINT batch_ticker")

        self.conn.commit()
        logger.info(f"Batch update completed for {len(unique_tickers)} tickers.")

    def _insert_price_data(
        self, ticker_id, df, already_sanitised: bool = False
    ) -> None:
        if already_sanitised:
            if df is None or df.empty:
                return
            clean = df
        else:
            clean = self._sanitise_ohlcv(df)
            if clean.empty:
                return

        # Canonical UTC ISO-8601 serialisation guarantees lexicographical
        # ordering in SQLite MAX(datetime) and ORDER BY datetime queries.
        dt_strings = [self._format_utc_iso(ts) for ts in clean.index]

        data_to_insert = zip(
            repeat(ticker_id, len(clean)),
            dt_strings,
            clean["Open"].to_numpy(dtype=np.float64),
            clean["High"].to_numpy(dtype=np.float64),
            clean["Low"].to_numpy(dtype=np.float64),
            clean["Close"].to_numpy(dtype=np.float64),
            clean["Volume"].to_numpy(dtype=np.float64),
            strict=True,
        )
        self.conn.executemany(self._SQL_INSERT_PRICE_DATA, data_to_insert)

    def get_data(self, ticker):
        """
        Load stored OHLCV history for ``ticker`` as a UTC-indexed DataFrame.

        Parameters
        ----------
        ticker : str
            Ticker symbol registered in the ``tickers`` table.

        Returns
        -------
        pd.DataFrame
            Chronologically sorted OHLCV DataFrame indexed by UTC
            ``datetime`` with columns ``['Open', 'High', 'Low', 'Close', 'Volume']``,
            or an empty DataFrame if ``ticker`` is not found.
        """
        cursor = self.conn.cursor()
        cursor.execute(self._SQL_SELECT_TICKER, (ticker,))
        row = cursor.fetchone()
        if not row:
            logger.warning(f"Ticker {ticker} not found in database.")
            return pd.DataFrame()

        ticker_id = row[0]
        df = pd.read_sql_query(
            self._SQL_SELECT_PRICE_DATA,
            self.conn,
            params=(ticker_id,),
            parse_dates={"datetime": {"utc": True, "format": "mixed"}},
        )

        if not df.empty:
            df = df.set_index("datetime")
            df = df.rename(
                columns={
                    "open": "Open",
                    "high": "High",
                    "low": "Low",
                    "close": "Close",
                    "volume": "Volume",
                }
            )
        return df
