"""SQLite persistence manager for backtest metrics and execution metadata."""

import datetime as dt
import json
import logging
import os
import sqlite3
from types import TracebackType
from typing import Any, Self

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _serialise_value(value: Any) -> Any:
    """Convert Python, NumPy, and pandas scalar/container types for lossless JSON round-trip."""
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, np.timedelta64):
        if pd.isna(value):
            return None
        td = pd.Timedelta(value)
        return {"__type__": "timedelta", "total_seconds": float(td.total_seconds())}
    if isinstance(value, np.datetime64):
        if pd.isna(value):
            return None
        ts = pd.Timestamp(value)
        return {"__type__": "timestamp", "iso": ts.isoformat()}
    if isinstance(value, pd.Timedelta):
        if pd.isna(value):
            return None
        return {"__type__": "timedelta", "total_seconds": float(value.total_seconds())}
    if isinstance(value, dt.timedelta):
        return {"__type__": "timedelta", "total_seconds": float(value.total_seconds())}
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return {"__type__": "timestamp", "iso": value.isoformat()}
    if isinstance(value, dt.datetime):
        if pd.isna(value):
            return None
        return {"__type__": "timestamp", "iso": value.isoformat()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _serialise_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialise_value(item) for item in value]
    return value


def _deserialise_value(value: Any) -> Any:
    """Reconstruct typed pandas objects (Timedelta, Timestamp) from serialised JSON payloads."""
    if isinstance(value, dict):
        marker = value.get("__type__")
        if marker == "timedelta" and "total_seconds" in value:
            return pd.Timedelta(seconds=float(value["total_seconds"]))
        if marker == "timestamp" and "iso" in value:
            return pd.Timestamp(value["iso"])
        return {k: _deserialise_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialise_value(item) for item in value]
    return value


class BacktestDatabaseManager:
    """
    SQLite persistence manager for backtest metrics and execution metadata.

    Parameters
    ----------
    db_path : str, default "backtest_results.db"
        Filesystem path, SQLite URI, or ``":memory:"`` for the results database.
    """

    _DEFAULT_BUSY_TIMEOUT_MS = 5000

    def __init__(self, db_path: str = "backtest_results.db") -> None:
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
        self.conn = sqlite3.connect(
            db_path,
            timeout=self._DEFAULT_BUSY_TIMEOUT_MS / 1000.0,
            uri=is_uri,
        )
        if not is_memory:
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA synchronous = NORMAL;")
            self.conn.execute(f"PRAGMA busy_timeout = {self._DEFAULT_BUSY_TIMEOUT_MS};")
        self.create_tables()

    def create_tables(self) -> None:
        """Create the backtest_results table and migrate legacy schemas lacking metadata."""
        cursor = self.conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                batch_run_name TEXT NOT NULL,
                metrics JSON,
                metadata JSON,
                UNIQUE(batch_run_name, ticker)
            )
            """
        )

        # Seamless migration for legacy databases created before metadata was added
        cursor.execute("PRAGMA table_info(backtest_results)")
        existing_columns = {row[1] for row in cursor.fetchall()}
        if "metadata" not in existing_columns:
            cursor.execute("ALTER TABLE backtest_results ADD COLUMN metadata JSON")

        # Ensure legacy tables lacking UNIQUE(batch_run_name, ticker) enforce uniqueness
        cursor.execute("PRAGMA index_list(backtest_results)")
        has_unique_run_ticker = False
        for idx_row in cursor.fetchall():
            if idx_row[2] != 1:
                continue
            idx_name = str(idx_row[1])
            idx_quoted = idx_name.replace('"', '""')
            cursor.execute(f'PRAGMA index_info("{idx_quoted}")')
            idx_cols = {info_row[2] for info_row in cursor.fetchall()}
            if idx_cols == {"batch_run_name", "ticker"}:
                has_unique_run_ticker = True
                break

        if not has_unique_run_ticker:
            try:
                cursor.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_backtest_results_run_ticker
                    ON backtest_results (batch_run_name, ticker)
                    """
                )
            except sqlite3.IntegrityError:
                logger.warning(
                    "Could not create UNIQUE index on backtest_results(batch_run_name, ticker) "
                    "because duplicate legacy rows already exist."
                )

        self.conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite database connection."""
        if self.conn:
            self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def save_result(
        self,
        ticker: str,
        result_dict: dict[str, Any],
        batch_run_name: str,
        metadata: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> None:
        """
        Save a single backtest result and optional execution metadata to SQLite.

        Parameters
        ----------
        ticker : str
            Asset ticker symbol.
        result_dict : dict[str, Any]
            Dictionary containing backtest metrics. Keys prefixed with ``_``
            (internal objects such as ``_trades``) are stripped.
        batch_run_name : str
            Unique identifier for the batch run.
        metadata : dict[str, Any] or None, default None
            Optional dictionary of execution parameters (e.g. ``cash``,
            ``commission``, ``spread``, ``trade_on_close``).
        commit : bool, default True
            Whether to commit the SQLite transaction immediately. Pass ``False``
            when batching writes inside an explicit ``with self.conn:`` block.
        """
        cursor = self.conn.cursor()

        try:
            clean_dict = {
                k: _serialise_value(v)
                for k, v in result_dict.items()
                if not str(k).startswith("_")
            }
            clean_metadata = (
                _serialise_value(metadata) if metadata is not None else None
            )
            metrics_json = json.dumps(clean_dict, default=str, allow_nan=False)
            metadata_json = (
                json.dumps(clean_metadata, default=str, allow_nan=False)
                if clean_metadata is not None
                else None
            )
        except Exception as exc:
            logger.exception(
                f"Error serialising results for {ticker}: {type(exc).__name__}"
            )
            raise

        cursor.execute(
            """
            INSERT INTO backtest_results (ticker, batch_run_name, metrics, metadata)
            VALUES (?, ?, ?, ?)
            """,
            (ticker, batch_run_name, metrics_json, metadata_json),
        )
        if commit:
            self.conn.commit()

    def load_results(self, batch_run_name: str | None = None) -> list[dict[str, Any]]:
        """
        Load persisted backtest results with typed metric and metadata deserialisation.

        Parameters
        ----------
        batch_run_name : str or None, default None
            Optional batch run identifier to filter rows.

        Returns
        -------
        list[dict[str, Any]]
            List of dictionaries with keys ``id``, ``ticker``,
            ``batch_run_name``, ``metrics``, and ``metadata``.
        """
        cursor = self.conn.cursor()
        if batch_run_name is not None:
            cursor.execute(
                """
                SELECT id, ticker, batch_run_name, metrics, metadata
                FROM backtest_results
                WHERE batch_run_name = ?
                ORDER BY id
                """,
                (batch_run_name,),
            )
        else:
            cursor.execute(
                """
                SELECT id, ticker, batch_run_name, metrics, metadata
                FROM backtest_results
                ORDER BY id
                """
            )

        results: list[dict[str, Any]] = []
        for row_id, ticker, run_name, metrics_raw, metadata_raw in cursor.fetchall():
            metrics_parsed = (
                _deserialise_value(json.loads(metrics_raw))
                if isinstance(metrics_raw, str)
                else metrics_raw
            )
            metadata_parsed = (
                _deserialise_value(json.loads(metadata_raw))
                if isinstance(metadata_raw, str)
                else metadata_raw
            )
            results.append(
                {
                    "id": row_id,
                    "ticker": ticker,
                    "batch_run_name": run_name,
                    "metrics": metrics_parsed,
                    "metadata": metadata_parsed,
                }
            )
        return results
