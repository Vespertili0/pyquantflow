import sqlite3
import unittest
from datetime import UTC, timedelta, timezone
from datetime import datetime as real_datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from pyquantflow.data.database import DatabaseManager


@pytest.mark.offline
class TestDatabaseManager(unittest.TestCase):
    def setUp(self):
        # Use in-memory database for testing
        self.db = DatabaseManager(":memory:")

    def tearDown(self):
        self.db.conn.close()

    @patch("pyquantflow.data.database.fetch_quarterly_data")
    def test_add_ticker(self, mock_fetch):
        # Setup mock return data
        dates = pd.date_range(
            start="2023-01-01", periods=5, freq="D", tz="Australia/Sydney"
        )
        data = {
            "Open": [10.0, 11.0, 12.0, 13.0, 14.0],
            "High": [15.0, 16.0, 17.0, 18.0, 19.0],
            "Low": [9.0, 10.0, 11.0, 12.0, 13.0],
            "Close": [12.0, 13.0, 14.0, 15.0, 16.0],
            "Volume": [1000, 1100, 1200, 1300, 1400],
        }
        mock_df = pd.DataFrame(data, index=dates)
        mock_df.index.name = "Datetime"
        mock_fetch.return_value = mock_df

        ticker = "TEST.AX"
        self.db.add_ticker(ticker, start_year=2023)

        # Verify ticker was added
        cursor = self.db.conn.cursor()
        cursor.execute("SELECT id, ticker FROM tickers WHERE ticker = ?", (ticker,))
        row = cursor.fetchone()
        self.assertIsNotNone(row)
        ticker_id = row[0]
        self.assertEqual(row[1], ticker)

        # Verify data was inserted
        cursor.execute(
            "SELECT count(*) FROM price_data WHERE ticker_id = ?", (ticker_id,)
        )
        count = cursor.fetchone()[0]
        self.assertEqual(count, 5)

        # Verify get_data
        df = self.db.get_data(ticker)
        self.assertEqual(len(df), 5)
        self.assertEqual(df.iloc[0]["Open"], 10.0)

    @patch("pyquantflow.data.database.yf.download")
    @patch("pyquantflow.data.database.fetch_quarterly_data")
    def test_update_ticker(self, mock_fetch, mock_yf_download):
        # 1. Add ticker first
        dates_initial = pd.date_range(
            start="2023-01-01", periods=2, freq="D", tz="Australia/Sydney"
        )
        data_initial = {
            "Open": [10.0, 11.0],
            "High": [15.0, 16.0],
            "Low": [9.0, 10.0],
            "Close": [12.0, 13.0],
            "Volume": [1000, 1100],
        }
        mock_df_initial = pd.DataFrame(data_initial, index=dates_initial)
        mock_fetch.return_value = mock_df_initial

        ticker = "TEST.AX"
        self.db.add_ticker(ticker)

        # 2. Update ticker
        # Ensure dates_update is AFTER dates_initial
        dates_update = pd.date_range(
            start="2023-01-03", periods=2, freq="D", tz="Australia/Sydney"
        )
        data_update = {
            "Open": [20.0, 21.0],
            "High": [25.0, 26.0],
            "Low": [19.0, 20.0],
            "Close": [22.0, 23.0],
            "Volume": [2000, 2100],
        }
        mock_df_update = pd.DataFrame(data_update, index=dates_update)
        mock_yf_download.return_value = mock_df_update

        self.db.update_ticker(ticker)

        # Verify total data
        df = self.db.get_data(ticker)
        self.assertEqual(len(df), 4)

        # Verify timestamps are correct in DB
        cursor = self.db.conn.cursor()
        cursor.execute("SELECT last_updated FROM tickers WHERE ticker = ?", (ticker,))
        last_updated = cursor.fetchone()[0]
        self.assertIsNotNone(last_updated)

    @patch.object(DatabaseManager, "_update_ticker_internal")
    @patch.object(DatabaseManager, "add_ticker")
    def test_update_tickers_batch(self, mock_add_ticker, mock_update_ticker_internal):
        tickers = ["TEST1.AX", "TEST2.AX", "TEST3.AX"]

        # Insert some dummy records so they're found in ticker_info dict
        cursor = self.db.conn.cursor()
        for i, t in enumerate(tickers[:2]):
            cursor.execute(self.db._SQL_INSERT_TICKER, (t, "1h", "2023-01-01"))
            ticker_id = cursor.lastrowid
            self.db._insert_price_data(
                ticker_id,
                pd.DataFrame(
                    {"Open": [1], "High": [1], "Low": [1], "Close": [1], "Volume": [1]},
                    index=pd.date_range("2023-01-01", periods=1, tz="UTC"),
                ),
            )
        self.db.conn.commit()

        # Test that update_tickers_batch calls internal functions correctly
        self.db.update_tickers_batch(tickers)

        # Assert that _update_ticker_internal was called twice (for TEST1.AX and TEST2.AX)
        self.assertEqual(mock_update_ticker_internal.call_count, 2)

        # Assert that add_ticker was called once (for TEST3.AX)
        mock_add_ticker.assert_called_once_with(
            "TEST3.AX", commit=False, skip_check=True
        )

    @patch.object(DatabaseManager, "_update_ticker_internal")
    @patch.object(DatabaseManager, "add_ticker")
    def test_update_tickers_batch_handles_exceptions(
        self, mock_add_ticker, mock_update_ticker_internal
    ):
        tickers = ["TEST1.AX", "ERROR.AX", "TEST3.AX"]

        # Insert some dummy records so they're found in ticker_info dict
        cursor = self.db.conn.cursor()
        for i, t in enumerate(tickers):
            cursor.execute(self.db._SQL_INSERT_TICKER, (t, "1h", "2023-01-01"))
        self.db.conn.commit()

        # Make it throw an exception for ERROR.AX but not for others
        def side_effect(
            ticker,
            ticker_id,
            interval,
            commit=False,
            last_date_str=None,
            skip_max_date_lookup=False,
        ):
            if ticker == "ERROR.AX":
                raise RuntimeError("Mock error")

        mock_update_ticker_internal.side_effect = side_effect

        # Should not raise an exception overall
        self.db.update_tickers_batch(tickers)

        # Should still process all tickers
        self.assertEqual(mock_update_ticker_internal.call_count, len(tickers))

    def test_insert_price_data_utc_normalisation(self):
        """
        Req 1.2: Datetime strings written to price_data must carry the UTC offset (+00:00),
        regardless of the timezone of the DataFrame passed to _insert_price_data.
        """
        # Build a Sydney-localised DataFrame (UTC+10/+11) — what fetch_quarterly_data used to return
        dates_sydney = pd.date_range(
            start="2023-01-04", periods=3, freq="D", tz="Australia/Sydney"
        )
        mock_df = pd.DataFrame(
            {
                "Open": [1.0, 2.0, 3.0],
                "High": [1.5, 2.5, 3.5],
                "Low": [0.5, 1.5, 2.5],
                "Close": [1.2, 2.2, 3.2],
                "Volume": [100, 200, 300],
            },
            index=dates_sydney,
        )
        mock_df.index.name = "Datetime"

        # Insert directly via the private method (bypass yfinance)
        cursor = self.db.conn.cursor()
        cursor.execute(
            "INSERT INTO tickers (ticker, interval, last_updated) VALUES (?, ?, ?)",
            ("UTC_TEST.AX", "1d", "2023-01-01"),
        )
        ticker_id = cursor.lastrowid
        self.db._insert_price_data(ticker_id, mock_df)
        self.db.conn.commit()

        # Read back raw datetime strings from SQLite
        cursor.execute(
            "SELECT datetime FROM price_data WHERE ticker_id = ?", (ticker_id,)
        )
        rows = cursor.fetchall()
        self.assertEqual(len(rows), 3)

        for (dt_str,) in rows:
            # UTC offset is represented as +00:00 in the ISO-format string
            self.assertIn(
                "+00:00",
                dt_str,
                msg=f"Expected UTC offset in '{dt_str}' but found a different offset.",
            )

    def test_create_tables_migration(self):
        """Test that the interval column is added if it does not exist."""
        # Create table without interval
        self.db.conn.execute("DROP TABLE IF EXISTS tickers")
        self.db.conn.execute(
            """
            CREATE TABLE tickers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT UNIQUE NOT NULL,
                first_added TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP
            )
            """
        )
        self.db.conn.commit()

        # Call create_tables to trigger migration
        self.db.create_tables()

        cursor = self.db.conn.cursor()
        cursor.execute("PRAGMA table_info(tickers)")
        columns = [info[1] for info in cursor.fetchall()]
        self.assertIn("interval", columns)

    @patch("pyquantflow.data.database.fetch_quarterly_data")
    def test_add_ticker_empty_df(self, mock_fetch):
        """Test add_ticker when fetched data is empty."""
        mock_fetch.return_value = pd.DataFrame()
        self.db.add_ticker("EMPTY.AX")

        cursor = self.db.conn.cursor()
        cursor.execute("SELECT id FROM tickers WHERE ticker = ?", ("EMPTY.AX",))
        self.assertIsNone(cursor.fetchone())

    @patch.object(DatabaseManager, "add_ticker")
    def test_update_ticker_not_found(self, mock_add):
        """Test update_ticker falls back to add_ticker if not found."""
        self.db.update_ticker("NEW.AX")
        mock_add.assert_called_once_with("NEW.AX", commit=True)

    def test_insert_price_data_empty(self):
        """Test _insert_price_data with empty DataFrame."""
        # Should not raise any error
        self.db._insert_price_data(1, pd.DataFrame())

    def test_get_data_not_found(self):
        """Test get_data returns empty DataFrame for unknown ticker."""
        df = self.db.get_data("UNKNOWN.AX")
        self.assertTrue(df.empty)

    def test_context_manager(self):
        """Test context manager and close method."""
        with DatabaseManager(":memory:") as db:
            db.create_tables()
            # Verify we can execute something
            db.conn.execute("SELECT 1")

        # Verify connection is closed
        with self.assertRaises(sqlite3.ProgrammingError):
            db.conn.execute("SELECT 1")

    def test_insert_duplicate_row(self):
        """Test that UNIQUE constraint and INSERT OR IGNORE prevent duplicate data."""
        # Insert a ticker first
        cursor = self.db.conn.cursor()
        cursor.execute(
            "INSERT INTO tickers (ticker, interval, last_updated) VALUES (?, ?, ?)",
            ("DUPLICATE.AX", "1d", "2023-01-01"),
        )
        ticker_id = cursor.lastrowid
        self.db.conn.commit()

        dates = pd.date_range(
            start="2023-01-04", periods=1, freq="D", tz="Australia/Sydney"
        )
        mock_df = pd.DataFrame(
            {
                "Open": [1.0],
                "High": [1.5],
                "Low": [0.5],
                "Close": [1.2],
                "Volume": [100],
            },
            index=dates,
        )
        mock_df.index.name = "Datetime"

        # Insert first time
        self.db._insert_price_data(ticker_id, mock_df)
        self.db.conn.commit()

        # Insert second time (duplicate)
        self.db._insert_price_data(ticker_id, mock_df)
        self.db.conn.commit()

        # Check total records
        cursor.execute(
            "SELECT COUNT(*) FROM price_data WHERE ticker_id = ?", (ticker_id,)
        )
        count = cursor.fetchone()[0]
        self.assertEqual(count, 1)

    @patch("pyquantflow.data.database.yf.download")
    def test_update_ticker_internal_passes_raw_tz_to_insert(self, mock_yf):
        """BUG-06: _update_ticker_internal must not convert to Sydney before
        calling _insert_price_data. Rows in price_data must carry UTC offsets."""
        # Seed a ticker with one existing UTC row so update path is exercised
        cursor = self.db.conn.cursor()
        cursor.execute(
            "INSERT INTO tickers (ticker, interval, last_updated) VALUES (?, ?, ?)",
            ("TZ_UPDATE.AX", "1d", "2023-01-01"),
        )
        ticker_id = cursor.lastrowid
        seed = pd.DataFrame(
            {"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1]},
            index=pd.DatetimeIndex(["2023-01-03 00:00:00+00:00"]),
        )
        seed.index.name = "Datetime"
        self.db._insert_price_data(ticker_id, seed)
        self.db.conn.commit()

        # Simulate yf.download returning UTC-indexed new data (one day later)
        new_rows = pd.DataFrame(
            {
                "Open": [5.0],
                "High": [6.0],
                "Low": [4.0],
                "Close": [5.5],
                "Volume": [10],
            },
            index=pd.DatetimeIndex(["2023-01-04 00:00:00+00:00"]),
        )
        new_rows.index.name = "Datetime"
        mock_yf.return_value = new_rows

        self.db._update_ticker_internal("TZ_UPDATE.AX", ticker_id, "1d", commit=True)

        cursor.execute(
            "SELECT datetime FROM price_data WHERE ticker_id = ? ORDER BY datetime",
            (ticker_id,),
        )
        rows = [r[0] for r in cursor.fetchall()]
        self.assertEqual(len(rows), 2, f"Expected 2 rows, got: {rows}")
        for dt_str in rows:
            self.assertIn(
                "+00:00",
                dt_str,
                msg=f"Expected UTC offset in '{dt_str}'; intermediate Sydney "
                f"conversion may have been re-introduced.",
            )

    @patch("pyquantflow.data.database.yf.download")
    def test_update_ticker_internal_no_sydney_attribute(self, _mock_yf):
        """BUG-06: DatabaseManager must not expose _TZ_DEFAULT after the fix."""
        self.assertFalse(
            hasattr(self.db, "_TZ_DEFAULT"),
            "_TZ_DEFAULT attribute must be removed from DatabaseManager.",
        )


# =====================================================================
# AGY-86 Wave 1D Contracts (Offline :memory: + Oracle F)
# =====================================================================


@pytest.mark.offline
def test_oracle_f_split_seam_triggers_atomic_full_history_refresh(oracle_f_split_seam):
    """
    Oracle F: When an incremental auto-adjusted fetch overlaps on the boundary
    bar with a corporate-action price drift (2-for-1 split: 204 -> 102),
    update_ticker must detect the drift and atomically replace stored history
    with the fully adjusted series rather than appending a cliff.
    """
    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        # Initial ingestion: pre-split [200, 202, 204]
        mock_yf.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker("SPLIT.AX", start_date="2023-01-02", interval="1d")

        # Incremental update: first call returns post-split overlap [102, 103];
        # drift detection triggers full-history refresh returning [100, 101, 102, 103].
        mock_yf.reset_mock()
        mock_yf.side_effect = [
            oracle_f_split_seam.post_split_overlap.copy(),
            oracle_f_split_seam.expected_adjusted.copy(),
        ]
        db.update_ticker("SPLIT.AX")

        assert mock_yf.call_count == 2, (
            "Expected incremental fetch followed by full-history refresh on split drift."
        )

        stored = db.get_data("SPLIT.AX")
        assert len(stored) == 4
        np.testing.assert_allclose(
            stored["Close"].to_numpy(),
            oracle_f_split_seam.expected_adjusted["Close"].to_numpy(),
            rtol=1e-9,
        )
        np.testing.assert_allclose(
            stored["Volume"].to_numpy(),
            oracle_f_split_seam.expected_adjusted["Volume"].to_numpy(),
            rtol=1e-9,
        )
        post_split_ret = (stored["Close"].iloc[-1] / stored["Close"].iloc[-2]) - 1.0
        assert np.isclose(
            post_split_ret, oracle_f_split_seam.expected_post_split_return
        )
        assert not np.isclose(post_split_ret, oracle_f_split_seam.naive_cliff_return)


@pytest.mark.offline
def test_oracle_f_split_refresh_failure_preserves_existing_history(oracle_f_split_seam):
    """
    Atomicity guarantee: If a split-triggered full-history refresh returns empty
    or fails, existing stored history must remain intact (no partial deletion).
    """
    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_yf.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker("ATOMIC.AX", start_date="2023-01-02", interval="1d")

        mock_yf.reset_mock()
        mock_yf.side_effect = [
            oracle_f_split_seam.post_split_overlap.copy(),
            pd.DataFrame(),  # Failed/empty full-history refresh
        ]
        db.update_ticker("ATOMIC.AX")

        stored = db.get_data("ATOMIC.AX")
        assert len(stored) == 3
        np.testing.assert_allclose(
            stored["Close"].to_numpy(),
            oracle_f_split_seam.pre_split["Close"].to_numpy(),
        )


@pytest.mark.offline
def test_overlap_without_drift_does_not_trigger_full_refresh(oracle_f_split_seam):
    """
    When the overlapping boundary bar matches the stored Close within tolerance,
    update_ticker must append only strictly newer bars without re-fetching history.
    """
    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_yf.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker("CLEAN.AX", start_date="2023-01-02", interval="1d")

        # Boundary bar Jan 4 matches 204.0; Jan 5 is 206.0
        dates = pd.date_range("2023-01-04", periods=2, freq="1D", tz="UTC")
        unsplit_update = pd.DataFrame(
            {
                "Open": [204.0, 206.0],
                "High": [206.04, 208.06],
                "Low": [201.96, 203.94],
                "Close": [204.0, 206.0],
                "Volume": [1000.0, 1000.0],
            },
            index=dates,
        )
        mock_yf.reset_mock()
        mock_yf.return_value = unsplit_update
        db.update_ticker("CLEAN.AX")

        assert mock_yf.call_count == 1
        stored = db.get_data("CLEAN.AX")
        assert len(stored) == 4
        np.testing.assert_allclose(
            stored["Close"].to_numpy(), [200.0, 202.0, 204.0, 206.0]
        )


@pytest.mark.offline
def test_interval_routing_non_1d_non_1h_uses_yf_download():
    """
    Non-'1d' intervals other than '1h' (e.g. '15m') must be routed to
    yf.download(interval='15m'), never silently fetched as '1h' via
    fetch_quarterly_data.
    """
    dates = pd.date_range("2023-06-01 09:30", periods=2, freq="15min", tz="UTC")
    df_15m = pd.DataFrame(
        {
            "Open": [10.0, 10.5],
            "High": [11.0, 11.5],
            "Low": [9.5, 10.0],
            "Close": [10.5, 11.0],
            "Volume": [500.0, 600.0],
        },
        index=dates,
    )
    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.yf.download", return_value=df_15m) as mock_yf,
        patch("pyquantflow.data.database.fetch_quarterly_data") as mock_q,
    ):
        db.add_ticker("INTRA.AX", start_date="2023-06-01", interval="15m")

        mock_q.assert_not_called()
        mock_yf.assert_called_once()
        assert mock_yf.call_args.kwargs["interval"] == "15m"

        cursor = db.conn.cursor()
        cursor.execute("SELECT interval FROM tickers WHERE ticker = ?", ("INTRA.AX",))
        assert cursor.fetchone()[0] == "15m"
        assert len(db.get_data("INTRA.AX")) == 2


@pytest.mark.offline
def test_add_ticker_1h_respects_start_date_month_and_day():
    """
    For interval='1h', start_date='2023-08-15' must omit earlier quarters (Q1/Q2)
    from time_dict and filter out bars prior to 2023-08-15.
    """
    dates = pd.DatetimeIndex(
        [
            "2023-07-10 00:00:00+00:00",
            "2023-08-14 23:00:00+00:00",
            "2023-08-15 00:00:00+00:00",
            "2023-09-01 00:00:00+00:00",
        ]
    )
    df_1h = pd.DataFrame(
        {
            "Open": [1.0, 2.0, 3.0, 4.0],
            "High": [1.5, 2.5, 3.5, 4.5],
            "Low": [0.5, 1.5, 2.5, 3.5],
            "Close": [1.2, 2.2, 3.2, 4.2],
            "Volume": [100.0, 200.0, 300.0, 400.0],
        },
        index=dates,
    )
    with (
        DatabaseManager(":memory:") as db,
        patch(
            "pyquantflow.data.database.fetch_quarterly_data", return_value=df_1h
        ) as mock_q,
    ):
        db.add_ticker("HOURLY.AX", start_date="2023-08-15", interval="1h")

        mock_q.assert_called_once()
        time_dict = mock_q.call_args.args[1]
        assert time_dict[2023] == [3, 4], (
            f"Expected 2023 quarters [3, 4] for August start, got {time_dict[2023]}"
        )

        stored = db.get_data("HOURLY.AX")
        assert len(stored) == 2
        assert stored.index.min() >= pd.Timestamp("2023-08-15 00:00:00+00:00")


@pytest.mark.offline
def test_default_start_year_is_computed_dynamically():
    """
    Default start year must be evaluated dynamically per call from current
    datetime rather than frozen at class import time.
    """
    dates = pd.date_range("2025-01-02", periods=1, freq="1D", tz="UTC")
    df_ok = pd.DataFrame(
        {
            "Open": [10.0],
            "High": [11.0],
            "Low": [9.0],
            "Close": [10.5],
            "Volume": [100.0],
        },
        index=dates,
    )
    fake_dt = MagicMock()
    fake_dt.now.return_value = real_datetime(2030, 6, 15, 12, 0, 0, tzinfo=UTC)

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.datetime", fake_dt),
        patch("pyquantflow.data.database.yf.download", return_value=df_ok) as mock_yf,
    ):
        db.add_ticker("DYN.AX", interval="1d")
        assert mock_yf.call_args.kwargs["start"] == "2025-01-01"


@pytest.mark.offline
def test_pragma_foreign_keys_enabled():
    """PRAGMA foreign_keys must be ON and reject orphan price_data inserts."""
    with DatabaseManager(":memory:") as db:
        fk_state = db.conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk_state == 1, "Expected PRAGMA foreign_keys = ON (1)."

        with pytest.raises(sqlite3.IntegrityError):
            db.conn.execute(
                """
                INSERT INTO price_data (ticker_id, datetime, open, high, low, close, volume)
                VALUES (99999, '2023-01-01 00:00:00+00:00', 1, 1, 1, 1, 1)
                """
            )


@pytest.mark.offline
def test_insert_price_data_filters_nan_and_non_finite_ohlcv_rows():
    """NaN or infinite OHLCV rows must be filtered out rather than stored as SQL NULL."""
    dates = pd.date_range("2023-01-01", periods=4, freq="1D", tz="UTC")
    df_dirty = pd.DataFrame(
        {
            "Open": [10.0, np.nan, 12.0, 13.0],
            "High": [11.0, 12.0, np.inf, 14.0],
            "Low": [9.0, 10.0, 11.0, 12.0],
            "Close": [10.5, 11.5, 12.5, 13.5],
            "Volume": [100.0, 200.0, 300.0, np.nan],
        },
        index=dates,
    )
    with DatabaseManager(":memory:") as db:
        with patch("pyquantflow.data.database.yf.download", return_value=df_dirty):
            db.add_ticker("NAN.AX", start_date="2023-01-01", interval="1d")

        stored = db.get_data("NAN.AX")
        assert len(stored) == 1
        assert stored.index[0] == pd.Timestamp("2023-01-01 00:00:00+00:00")
        assert not stored.isna().any().any()


@pytest.mark.offline
def test_add_ticker_all_nan_does_not_register_empty_ticker():
    """If all fetched OHLCV rows are NaN, add_ticker must not insert an empty ticker."""
    dates = pd.date_range("2023-01-01", periods=2, freq="1D", tz="UTC")
    df_all_nan = pd.DataFrame(
        {
            "Open": [np.nan, np.nan],
            "High": [np.nan, np.nan],
            "Low": [np.nan, np.nan],
            "Close": [np.nan, np.nan],
            "Volume": [np.nan, np.nan],
        },
        index=dates,
    )
    with DatabaseManager(":memory:") as db:
        with patch("pyquantflow.data.database.yf.download", return_value=df_all_nan):
            db.add_ticker("ALLNAN.AX", start_date="2023-01-01", interval="1d")

        row = db.conn.execute(
            "SELECT id FROM tickers WHERE ticker = ?", ("ALLNAN.AX",)
        ).fetchone()
        assert row is None


@pytest.mark.offline
def test_update_tickers_batch_deduplicates_new_and_existing_tickers():
    """
    Duplicate tickers in update_tickers_batch must be deduplicated so a new
    ticker does not trigger sqlite3.IntegrityError on UNIQUE(ticker).
    """
    dates = pd.date_range("2023-01-02", periods=2, freq="1D", tz="UTC")
    df_new = pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.0, 10.0],
            "Close": [10.5, 11.5],
            "Volume": [100.0, 200.0],
        },
        index=dates,
    )
    with (
        DatabaseManager(":memory:") as db,
        patch(
            "pyquantflow.data.database.fetch_quarterly_data", return_value=df_new
        ) as mock_q,
    ):
        db.update_tickers_batch(["DUP.AX", "DUP.AX", "DUP.AX"])
        assert mock_q.call_count == 1
        stored = db.get_data("DUP.AX")
        assert len(stored) == 2


@pytest.mark.offline
def test_canonical_utc_iso8601_ordering_for_mixed_offset_object_index():
    """
    Mixed-offset object-dtype timestamps (e.g. AEDT +11:00 and AEST +10:00)
    must be normalised to canonical UTC ISO-8601 (+00:00) so SQLite MAX(datetime)
    and ORDER BY datetime preserve true chronological order.
    """
    tz_plus11 = timezone(timedelta(hours=11))
    tz_minus5 = timezone(timedelta(hours=-5))
    # 2023-01-02 01:00+11:00 == 2023-01-01 14:00+00:00 (EARLIER!)
    # 2023-01-01 15:00-05:00 == 2023-01-01 20:00+00:00 (LATER!)
    # Naive string sort would wrongly place '2023-01-02 01:00+11:00' AFTER '2023-01-01 15:00-05:00'.
    mixed_idx = pd.Index(
        [
            pd.Timestamp("2023-01-02 01:00:00", tz=tz_plus11),
            pd.Timestamp("2023-01-01 15:00:00", tz=tz_minus5),
        ],
        dtype=object,
        name="Datetime",
    )
    df_mixed = pd.DataFrame(
        {
            "Open": [10.0, 20.0],
            "High": [11.0, 21.0],
            "Low": [9.0, 19.0],
            "Close": [10.5, 20.5],
            "Volume": [100.0, 200.0],
        },
        index=mixed_idx,
    )
    with DatabaseManager(":memory:") as db:
        cursor = db.conn.cursor()
        cursor.execute(
            "INSERT INTO tickers (ticker, interval, last_updated) VALUES (?, ?, ?)",
            ("MIXED.AX", "1h", "2023-01-01"),
        )
        ticker_id = cursor.lastrowid
        db._insert_price_data(ticker_id, df_mixed)
        db.conn.commit()

        max_dt = cursor.execute(
            "SELECT MAX(datetime) FROM price_data WHERE ticker_id = ?", (ticker_id,)
        ).fetchone()[0]
        assert max_dt == "2023-01-01 20:00:00+00:00"

        stored = db.get_data("MIXED.AX")
        assert list(stored["Close"].to_numpy()) == [10.5, 20.5]
        assert stored.index.is_monotonic_increasing


@pytest.mark.offline
def test_malformed_start_date_raises_value_error():
    """Malformed start_date must raise ValueError instead of silently falling back."""
    with DatabaseManager(":memory:") as db, pytest.raises(ValueError):
        db.add_ticker("BADDATE.AX", start_date="not-a-valid-date", interval="1d")


@pytest.mark.offline
def test_add_ticker_propagates_unexpected_programming_errors():
    """Unexpected programming errors (e.g. AttributeError) must not be swallowed."""
    with (
        DatabaseManager(":memory:") as db,
        patch(
            "pyquantflow.data.database.yf.download",
            side_effect=AttributeError("internal bug"),
        ),
        pytest.raises(AttributeError),
    ):
        db.add_ticker("BUG.AX", start_date="2023-01-01", interval="1d")


def test_tmp_path_sqlite_persistence_oracle_f(tmp_path, oracle_f_split_seam):
    """
    Disk SQLite persistence test (using tmp_path, mocked yf.download, zero
    access to tests/stocks.db): verify Oracle F split reconciliation and
    PRAGMA foreign_keys persist cleanly across close/reopen.
    """
    db_file = tmp_path / "split_seam_persistence.db"

    with (
        DatabaseManager(str(db_file)) as db,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_yf.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker("PERSIST.AX", start_date="2023-01-02", interval="1d")

        mock_yf.side_effect = [
            oracle_f_split_seam.post_split_overlap.copy(),
            oracle_f_split_seam.expected_adjusted.copy(),
        ]
        db.update_ticker("PERSIST.AX")

    with DatabaseManager(str(db_file)) as db_reopened:
        assert db_reopened.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        stored = db_reopened.get_data("PERSIST.AX")
        assert len(stored) == 4
        np.testing.assert_allclose(
            stored["Close"].to_numpy(),
            oracle_f_split_seam.expected_adjusted["Close"].to_numpy(),
        )


@pytest.mark.offline
def test_split_refresh_aborts_on_partial_quarterly_failed_chunks(oracle_f_split_seam):
    """
    For interval='1h', if fetch_quarterly_data returns partial surviving quarters
    with non-empty attrs['failed_chunks'], _refresh_full_history_atomic must abort
    and preserve all existing stored history rather than overwriting with a subset.
    """
    partial_df = oracle_f_split_seam.expected_adjusted.iloc[:1].copy()
    partial_df.attrs["failed_chunks"] = [(2023, 2, "RuntimeError")]

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.fetch_quarterly_data") as mock_q,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_q.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker("PARTIAL1H.AX", start_date="2023-01-02", interval="1h")

        mock_yf.return_value = oracle_f_split_seam.post_split_overlap.copy()
        mock_q.return_value = partial_df
        db.update_ticker("PARTIAL1H.AX")

        stored = db.get_data("PARTIAL1H.AX")
        assert len(stored) == 3
        np.testing.assert_allclose(
            stored["Close"].to_numpy(),
            oracle_f_split_seam.pre_split["Close"].to_numpy(),
        )


@pytest.mark.offline
def test_split_refresh_1h_clips_bars_prior_to_first_ts():
    """
    For 1h tickers initially ingested with a mid-quarter start_date, a split-triggered
    full-history refresh must pass clip_to_start=True so earlier quarter bars prior to
    first_ts are not silently backfilled.
    """
    dates_init = pd.DatetimeIndex(
        [
            "2023-08-14 23:00:00+00:00",
            "2023-08-15 00:00:00+00:00",
            "2023-08-16 00:00:00+00:00",
        ]
    )
    df_init = pd.DataFrame(
        {
            "Open": [200.0, 202.0, 204.0],
            "High": [201.0, 203.0, 205.0],
            "Low": [199.0, 201.0, 203.0],
            "Close": [200.0, 202.0, 204.0],
            "Volume": [1000.0, 1000.0, 1000.0],
        },
        index=dates_init,
    )
    dates_overlap = pd.DatetimeIndex(
        ["2023-08-16 00:00:00+00:00", "2023-08-17 00:00:00+00:00"]
    )
    df_overlap = pd.DataFrame(
        {
            "Open": [102.0, 103.0],
            "High": [103.0, 104.0],
            "Low": [101.0, 102.0],
            "Close": [102.0, 103.0],
            "Volume": [2000.0, 2000.0],
        },
        index=dates_overlap,
    )
    dates_full = pd.DatetimeIndex(
        [
            "2023-07-10 00:00:00+00:00",  # earlier Q3 bar prior to 2023-08-15
            "2023-08-15 00:00:00+00:00",
            "2023-08-16 00:00:00+00:00",
            "2023-08-17 00:00:00+00:00",
        ]
    )
    df_full = pd.DataFrame(
        {
            "Open": [99.0, 101.0, 102.0, 103.0],
            "High": [100.0, 102.0, 103.0, 104.0],
            "Low": [98.0, 100.0, 101.0, 102.0],
            "Close": [99.0, 101.0, 102.0, 103.0],
            "Volume": [2000.0, 2000.0, 2000.0, 2000.0],
        },
        index=dates_full,
    )

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.fetch_quarterly_data") as mock_q,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_q.return_value = df_init
        db.add_ticker("CLIP1H.AX", start_date="2023-08-15", interval="1h")

        mock_yf.return_value = df_overlap
        mock_q.return_value = df_full
        db.update_ticker("CLIP1H.AX")

        stored = db.get_data("CLIP1H.AX")
        assert len(stored) == 3
        assert stored.index.min() >= pd.Timestamp("2023-08-15 00:00:00+00:00")


@pytest.mark.offline
def test_malformed_upstream_ohlcv_handled_safely_without_uncaught_error():
    """
    Malformed upstream responses missing OHLCV columns (KeyError) or with
    unparseable timestamps (ValueError) must be caught and logged safely in
    both add_ticker and update_ticker.
    """
    dates = pd.date_range("2023-01-01", periods=2, freq="1D", tz="UTC")
    df_valid = pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.0, 10.0],
            "Close": [10.5, 11.5],
            "Volume": [100.0, 200.0],
        },
        index=dates,
    )
    df_missing_col = pd.DataFrame({"Open": [10.0], "Close": [10.5]}, index=dates[:1])
    df_bad_ts = pd.DataFrame(
        {
            "Open": [10.0],
            "High": [11.0],
            "Low": [9.0],
            "Close": [10.5],
            "Volume": [100.0],
        },
        index=pd.Index(["not-a-timestamp"]),
    )

    with DatabaseManager(":memory:") as db:
        with patch(
            "pyquantflow.data.database.yf.download", return_value=df_missing_col
        ):
            db.add_ticker("BADCOL.AX", start_date="2023-01-01", interval="1d")
        assert db.get_data("BADCOL.AX").empty

        with patch("pyquantflow.data.database.yf.download", return_value=df_bad_ts):
            db.add_ticker("BADTS.AX", start_date="2023-01-01", interval="1d")
        assert db.get_data("BADTS.AX").empty

        with patch("pyquantflow.data.database.yf.download", return_value=df_valid):
            db.add_ticker("GOOD.AX", start_date="2023-01-01", interval="1d")

        with patch(
            "pyquantflow.data.database.yf.download", return_value=df_missing_col
        ):
            db.update_ticker("GOOD.AX")
        with patch("pyquantflow.data.database.yf.download", return_value=df_bad_ts):
            db.update_ticker("GOOD.AX")
        assert len(db.get_data("GOOD.AX")) == 2


@pytest.mark.offline
def test_has_corporate_action_drift_chunks_large_overlap_over_1000_bars():
    """
    _has_corporate_action_drift must chunk IN (...) lookups in batches of 900
    so overlapping spans > 999 bars do not raise sqlite3.OperationalError.
    """
    n_bars = 1050
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1h", tz="UTC")
    df_seed = pd.DataFrame(
        {
            "Open": np.full(n_bars, 100.0),
            "High": np.full(n_bars, 101.0),
            "Low": np.full(n_bars, 99.0),
            "Close": np.full(n_bars, 100.0),
            "Volume": np.full(n_bars, 1000.0),
        },
        index=dates,
    )
    df_overlap = df_seed.copy()
    df_overlap.iloc[-1, df_overlap.columns.get_loc("Close")] = 50.0  # 2:1 split drift

    with DatabaseManager(":memory:") as db:
        cursor = db.conn.cursor()
        cursor.execute(db._SQL_INSERT_TICKER, ("CHUNK.AX", "1h", "2023-01-01"))
        ticker_id = cursor.lastrowid
        db._insert_price_data(ticker_id, df_seed)
        db.conn.commit()

        assert db._has_corporate_action_drift("CHUNK.AX", ticker_id, df_overlap) is True


@pytest.mark.offline
def test_split_refresh_commit_false_stays_uncommitted_for_rollback(oracle_f_split_seam):
    """
    Calling update_ticker(..., commit=False) on a split seam must open an outer
    transaction before SAVEPOINT split_refresh so RELEASE SAVEPOINT does not
    commit prematurely and self.conn.rollback() restores pre-split history.
    """
    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_yf.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker(
            "ROLLBACK.AX", start_date="2023-01-02", interval="1d", commit=True
        )
        assert not db.conn.in_transaction

        mock_yf.side_effect = [
            oracle_f_split_seam.post_split_overlap.copy(),
            oracle_f_split_seam.expected_adjusted.copy(),
        ]
        db.update_ticker("ROLLBACK.AX", commit=False)
        assert db.conn.in_transaction

        db.conn.rollback()
        stored = db.get_data("ROLLBACK.AX")
        assert len(stored) == 3
        np.testing.assert_allclose(
            stored["Close"].to_numpy(),
            oracle_f_split_seam.pre_split["Close"].to_numpy(),
        )


@pytest.mark.offline
def test_build_quarterly_time_dict_caps_current_year_at_current_quarter():
    """
    _build_quarterly_time_dict must cap current_year at the current quarter so
    unelapsed future quarters are not requested during Q1-Q3.
    """
    fake_dt = MagicMock()
    fake_dt.now.return_value = real_datetime(2026, 5, 15, 12, 0, 0, tzinfo=UTC)

    with patch("pyquantflow.data.database.datetime", fake_dt):
        assert DatabaseManager._build_quarterly_time_dict(
            pd.Timestamp("2025-08-15", tz="UTC")
        ) == {2025: [3, 4], 2026: [1, 2]}
        assert (
            DatabaseManager._build_quarterly_time_dict(
                pd.Timestamp("2026-08-15", tz="UTC")
            )
            == {}
        )
        assert (
            DatabaseManager._build_quarterly_time_dict(
                pd.Timestamp("2027-01-01", tz="UTC")
            )
            == {}
        )


# =====================================================================
# AGY-101 Regression Tests: Partial Downloads, SAVEPOINTs & Sanitisation
# =====================================================================


@pytest.mark.offline
def test_add_ticker_aborts_on_partial_quarterly_failed_chunks():
    """
    When fetch_quarterly_data returns partial quarters with non-empty
    attrs['failed_chunks'], add_ticker must abort without writing a tickers row,
    stamping last_updated, or inserting partial price_data rows.
    """
    dates = pd.date_range("2023-01-02", periods=3, freq="1h", tz="UTC")
    partial_df = pd.DataFrame(
        {
            "Open": [10.0, 11.0, 12.0],
            "High": [11.0, 12.0, 13.0],
            "Low": [9.0, 10.0, 11.0],
            "Close": [10.5, 11.5, 12.5],
            "Volume": [100.0, 200.0, 300.0],
        },
        index=dates,
    )
    partial_df.attrs["failed_chunks"] = [(2023, 2, "RuntimeError")]

    with (
        DatabaseManager(":memory:") as db,
        patch(
            "pyquantflow.data.database.fetch_quarterly_data", return_value=partial_df
        ),
    ):
        db.add_ticker("PARTIAL_ADD.AX", start_date="2023-01-01", interval="1h")

        ticker_row = db.conn.execute(
            "SELECT id, last_updated FROM tickers WHERE ticker = ?",
            ("PARTIAL_ADD.AX",),
        ).fetchone()
        assert ticker_row is None
        price_count = db.conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0]
        assert price_count == 0


@pytest.mark.offline
def test_add_ticker_aborts_on_empty_df_with_failed_chunks():
    """
    When all quarters fail and fetch_quarterly_data returns an empty DataFrame
    with non-empty attrs['failed_chunks'], add_ticker must insert zero rows.
    """
    empty_failed = pd.DataFrame()
    empty_failed.attrs["failed_chunks"] = [(2023, 1, "OSError")]

    with (
        DatabaseManager(":memory:") as db,
        patch(
            "pyquantflow.data.database.fetch_quarterly_data", return_value=empty_failed
        ),
    ):
        db.add_ticker("EMPTY_FAIL.AX", start_date="2023-01-01", interval="1h")

        assert (
            db.conn.execute(
                "SELECT id FROM tickers WHERE ticker = ?", ("EMPTY_FAIL.AX",)
            ).fetchone()
            is None
        )
        assert db.conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0] == 0


@pytest.mark.offline
def test_update_tickers_batch_savepoint_rolls_back_failing_ticker_only():
    """
    A mid-batch sqlite3.OperationalError inside _insert_price_data for one new
    ticker must roll back only that ticker via SAVEPOINT, leaving zero orphaned
    tickers rows while committing sibling tickers in the batch.
    """
    dates = pd.date_range("2023-01-02", periods=2, freq="1h", tz="UTC")
    valid_df = pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.0, 10.0],
            "Close": [10.5, 11.5],
            "Volume": [100.0, 200.0],
        },
        index=dates,
    )

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.fetch_quarterly_data", return_value=valid_df),
    ):
        real_insert = db._insert_price_data
        call_count = 0

        def flaky_insert(ticker_id, df, already_sanitised=False):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise sqlite3.OperationalError("simulated disk error on second ticker")
            return real_insert(ticker_id, df, already_sanitised=already_sanitised)

        with patch.object(db, "_insert_price_data", side_effect=flaky_insert):
            db.update_tickers_batch(["GOOD1.AX", "FAIL.AX", "GOOD2.AX"])

        assert not db.conn.in_transaction
        persisted_tickers = {
            row[0] for row in db.conn.execute("SELECT ticker FROM tickers").fetchall()
        }
        assert persisted_tickers == {"GOOD1.AX", "GOOD2.AX"}
        assert "FAIL.AX" not in persisted_tickers
        assert len(db.get_data("GOOD1.AX")) == 2
        assert len(db.get_data("GOOD2.AX")) == 2
        assert db.conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0] == 4


@pytest.mark.offline
def test_insert_price_data_single_pass_sanitisation_and_zip_insertion(
    oracle_f_split_seam,
):
    """
    Callers that already sanitised OHLCV data must pass already_sanitised=True
    to _insert_price_data so _sanitise_ohlcv runs only once per fetch, while
    direct calls defaulting to already_sanitised=False still sanitise.
    """
    with (
        DatabaseManager(":memory:") as db,
        patch.object(db, "_sanitise_ohlcv", wraps=db._sanitise_ohlcv) as spy_sanitise,
    ):
        with patch(
            "pyquantflow.data.database.yf.download",
            return_value=oracle_f_split_seam.pre_split.copy(),
        ):
            db.add_ticker("SINGLE.AX", start_date="2023-01-02", interval="1d")
        assert spy_sanitise.call_count == 1

        spy_sanitise.reset_mock()
        inc_dates = pd.date_range("2023-01-04", periods=2, freq="1D", tz="UTC")
        inc_df = pd.DataFrame(
            {
                "Open": [204.0, 206.0],
                "High": [205.0, 207.0],
                "Low": [203.0, 205.0],
                "Close": [204.0, 206.0],
                "Volume": [1000.0, 1200.0],
            },
            index=inc_dates,
        )
        with patch("pyquantflow.data.database.yf.download", return_value=inc_df):
            db.update_ticker("SINGLE.AX")
        assert spy_sanitise.call_count == 1

        spy_sanitise.reset_mock()
        with patch(
            "pyquantflow.data.database.yf.download",
            side_effect=[
                oracle_f_split_seam.post_split_overlap.copy(),
                oracle_f_split_seam.expected_adjusted.copy(),
            ],
        ):
            db.update_ticker("SINGLE.AX")
        # 1 for incremental check + 1 for full-history refresh (never 3 or 4)
        assert spy_sanitise.call_count == 2

        # Direct _insert_price_data without already_sanitised still sanitises
        spy_sanitise.reset_mock()
        cursor = db.conn.cursor()
        cursor.execute(db._SQL_INSERT_TICKER, ("DIRECT.AX", "1d", "2023-01-01"))
        direct_id = cursor.lastrowid
        dirty_df = inc_df.copy()
        dirty_df.iloc[0, dirty_df.columns.get_loc("Close")] = np.nan
        db._insert_price_data(direct_id, dirty_df)
        db.conn.commit()
        assert spy_sanitise.call_count == 1
        assert len(db.get_data("DIRECT.AX")) == 1


@pytest.mark.offline
def test_split_refresh_1h_rescales_older_history_beyond_retention_window():
    """
    When a 1h split refresh only returns the most recent 730 days of bars,
    older stored bars must be rescaled by the seam price ratio rather than
    deleted, and commit=False rollback must restore all rows intact.
    """
    old_dates = pd.date_range("2022-01-03 00:00", periods=3, freq="1h", tz="UTC")
    recent_dates = pd.date_range("2024-06-01 00:00", periods=3, freq="1h", tz="UTC")
    initial_dates = old_dates.append(recent_dates)
    initial_df = pd.DataFrame(
        {
            "Open": [200.0, 202.0, 204.0, 210.0, 212.0, 214.0],
            "High": [201.0, 203.0, 205.0, 211.0, 213.0, 215.0],
            "Low": [199.0, 201.0, 203.0, 209.0, 211.0, 213.0],
            "Close": [200.0, 202.0, 204.0, 210.0, 212.0, 214.0],
            "Volume": [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0],
        },
        index=initial_dates,
    )

    overlap_dates = pd.date_range("2024-06-01 01:00", periods=3, freq="1h", tz="UTC")
    overlap_df = pd.DataFrame(
        {
            "Open": [106.0, 107.0, 108.0],
            "High": [106.5, 107.5, 108.5],
            "Low": [105.5, 106.5, 107.5],
            "Close": [106.0, 107.0, 108.0],
            "Volume": [2800.0, 3000.0, 3200.0],
        },
        index=overlap_dates,
    )

    refresh_dates = pd.date_range("2024-06-01 00:00", periods=4, freq="1h", tz="UTC")
    refresh_df = pd.DataFrame(
        {
            "Open": [105.0, 106.0, 107.0, 108.0],
            "High": [105.5, 106.5, 107.5, 108.5],
            "Low": [104.5, 105.5, 106.5, 107.5],
            "Close": [105.0, 106.0, 107.0, 108.0],
            "Volume": [2600.0, 2800.0, 3000.0, 3200.0],
        },
        index=refresh_dates,
    )

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.fetch_quarterly_data") as mock_q,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_q.return_value = initial_df
        db.add_ticker("LONG1H.AX", start_date="2022-01-01", interval="1h")

        mock_yf.return_value = overlap_df
        mock_q.return_value = refresh_df
        db.update_ticker("LONG1H.AX", commit=False)
        assert db.conn.in_transaction

        stored_uncommitted = db.get_data("LONG1H.AX")
        assert len(stored_uncommitted) == 7
        np.testing.assert_allclose(
            stored_uncommitted.loc[old_dates, "Close"].to_numpy(),
            [100.0, 101.0, 102.0],
        )
        np.testing.assert_allclose(
            stored_uncommitted.loc[old_dates, "Volume"].to_numpy(),
            [2000.0, 2200.0, 2400.0],
        )
        np.testing.assert_allclose(
            stored_uncommitted.loc[refresh_dates, "Close"].to_numpy(),
            refresh_df["Close"].to_numpy(),
        )

        # Rollback restores pre-split older and newer bars intact
        db.conn.rollback()
        restored = db.get_data("LONG1H.AX")
        assert len(restored) == 6
        np.testing.assert_allclose(
            restored["Close"].to_numpy(), initial_df["Close"].to_numpy()
        )

        # Committed split refresh persists rescaled older history + refreshed tail
        db.update_ticker("LONG1H.AX", commit=True)
        committed = db.get_data("LONG1H.AX")
        assert len(committed) == 7
        np.testing.assert_allclose(
            committed.loc[old_dates, "Open"].to_numpy(), [100.0, 101.0, 102.0]
        )
        np.testing.assert_allclose(
            committed.loc[old_dates, "High"].to_numpy(), [100.5, 101.5, 102.5]
        )
        np.testing.assert_allclose(
            committed.loc[old_dates, "Low"].to_numpy(), [99.5, 100.5, 101.5]
        )
        np.testing.assert_allclose(
            committed.loc[old_dates, "Close"].to_numpy(), [100.0, 101.0, 102.0]
        )
        np.testing.assert_allclose(
            committed.loc[old_dates, "Volume"].to_numpy(), [2000.0, 2200.0, 2400.0]
        )
        np.testing.assert_allclose(
            committed.loc[refresh_dates, "Close"].to_numpy(),
            refresh_df["Close"].to_numpy(),
        )


@pytest.mark.offline
def test_split_refresh_aborts_when_disjoint_from_older_history():
    """
    If a split refresh returns data starting strictly after all stored bars
    with no overlapping seam bar, existing history must be preserved untouched.
    """
    old_dates = pd.date_range("2022-01-03 00:00", periods=3, freq="1h", tz="UTC")
    initial_df = pd.DataFrame(
        {
            "Open": [200.0, 202.0, 204.0],
            "High": [201.0, 203.0, 205.0],
            "Low": [199.0, 201.0, 203.0],
            "Close": [200.0, 202.0, 204.0],
            "Volume": [1000.0, 1100.0, 1200.0],
        },
        index=old_dates,
    )
    disjoint_dates = pd.date_range("2024-06-01 00:00", periods=2, freq="1h", tz="UTC")
    disjoint_df = pd.DataFrame(
        {
            "Open": [105.0, 106.0],
            "High": [105.5, 106.5],
            "Low": [104.5, 105.5],
            "Close": [105.0, 106.0],
            "Volume": [2000.0, 2100.0],
        },
        index=disjoint_dates,
    )

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.fetch_quarterly_data") as mock_q,
    ):
        mock_q.return_value = initial_df
        db.add_ticker("DISJOINT.AX", start_date="2022-01-01", interval="1h")
        ticker_id = db.conn.execute(
            "SELECT id FROM tickers WHERE ticker = ?", ("DISJOINT.AX",)
        ).fetchone()[0]

        mock_q.return_value = disjoint_df
        db._refresh_full_history_atomic("DISJOINT.AX", ticker_id, "1h", commit=True)

        stored = db.get_data("DISJOINT.AX")
        assert len(stored) == 3
        np.testing.assert_allclose(
            stored["Close"].to_numpy(), initial_df["Close"].to_numpy()
        )


@pytest.mark.offline
def test_update_ticker_uses_overlap_lookback_buffer_for_split_detection(
    oracle_f_split_seam,
):
    """
    _update_ticker_internal must step start back by _UPDATE_OVERLAP_DAYS so
    overlapping bars are fetched and checked for corporate-action drift even
    when last_date is the final bar of a session.
    """
    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.yf.download") as mock_yf,
    ):
        mock_yf.return_value = oracle_f_split_seam.pre_split.copy()
        db.add_ticker("OVERLAP.AX", start_date="2023-01-02", interval="1d")
        last_stored = db.get_data("OVERLAP.AX").index.max()

        mock_yf.side_effect = [
            oracle_f_split_seam.post_split_overlap.copy(),
            oracle_f_split_seam.expected_adjusted.copy(),
        ]
        db.update_ticker("OVERLAP.AX")

        first_update_call = mock_yf.call_args_list[1]
        assert first_update_call.kwargs["start"] == (
            last_stored - pd.Timedelta(days=db._UPDATE_OVERLAP_DAYS)
        )
        stored = db.get_data("OVERLAP.AX")
        np.testing.assert_allclose(
            stored["Close"].to_numpy(),
            oracle_f_split_seam.expected_adjusted["Close"].to_numpy(),
        )


@pytest.mark.offline
def test_add_ticker_default_1h_caps_lookback_to_729_days():
    """
    Default add_ticker(..., interval='1h') without start_date/start_year must
    cap the quarterly lookback to 729 days instead of requesting 5 years.
    """
    fake_dt = MagicMock()
    fake_dt.now.return_value = real_datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)

    dates = pd.date_range("2026-06-14", periods=2, freq="1h", tz="UTC")
    sample_df = pd.DataFrame(
        {
            "Open": [10.0, 10.5],
            "High": [11.0, 11.5],
            "Low": [9.5, 10.0],
            "Close": [10.2, 10.8],
            "Volume": [100.0, 120.0],
        },
        index=dates,
    )

    with (
        DatabaseManager(":memory:") as db,
        patch("pyquantflow.data.database.datetime", fake_dt),
        patch(
            "pyquantflow.data.database.fetch_quarterly_data", return_value=sample_df
        ) as mock_q,
    ):
        db.add_ticker("CAP1H.AX")

    time_dict = mock_q.call_args.args[1]
    assert time_dict == {
        2024: [2, 3, 4],
        2025: [1, 2, 3, 4],
        2026: [1, 2],
    }
    assert mock_q.call_args.kwargs["min_start"] == pd.Timestamp(
        "2024-06-16 12:00:00+00:00"
    )


@pytest.mark.offline
def test_database_manager_uri_in_memory_creates_no_files_on_disk(tmp_path, monkeypatch):
    """
    Shared in-memory SQLite URIs must pass uri=True to sqlite3.connect so they
    share RAM state and never create stray files on disk.
    """
    monkeypatch.chdir(tmp_path)
    uri = "file:test_shared_mkt?mode=memory&cache=shared"
    dates = pd.date_range("2024-01-02", periods=2, freq="1d", tz="UTC")
    df = pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.0, 10.0],
            "Close": [10.5, 11.5],
            "Volume": [100.0, 200.0],
        },
        index=dates,
    )

    with DatabaseManager(uri) as db1, DatabaseManager(uri) as db2:
        assert db1._is_memory is True
        assert (
            str(db1.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            == "memory"
        )
        with patch("pyquantflow.data.database.yf.download", return_value=df):
            db1.add_ticker("URI.AX", start_date="2024-01-01", interval="1d")
        loaded = db2.get_data("URI.AX")
        assert len(loaded) == 2

    assert list(tmp_path.iterdir()) == []


if __name__ == "__main__":
    unittest.main()
