import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pyquantflow.backtesting.backtest_database import BacktestDatabaseManager


@pytest.mark.offline
def test_create_tables_schema_and_unique_constraint():
    """Table backtest_results must include metadata JSON and UNIQUE(batch_run_name, ticker)."""
    with BacktestDatabaseManager(":memory:") as db:
        cursor = db.conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='backtest_results'"
        )
        assert cursor.fetchone() is not None

        cursor.execute("PRAGMA table_info(backtest_results)")
        columns = {row[1] for row in cursor.fetchall()}
        assert {"id", "ticker", "batch_run_name", "metrics", "metadata"}.issubset(
            columns
        )

        cursor.execute("PRAGMA index_list(backtest_results)")
        index_names = {row[1] for row in cursor.fetchall()}
        assert "idx_backtest_results_run_ticker" not in index_names


@pytest.mark.offline
def test_unique_batch_run_name_and_ticker_enforced():
    """Inserting duplicate (batch_run_name, ticker) must raise sqlite3.IntegrityError."""
    with BacktestDatabaseManager(":memory:") as db:
        db.save_result("AAPL", {"Return [%]": 10.0}, "run_001")
        with pytest.raises(sqlite3.IntegrityError):
            db.save_result("AAPL", {"Return [%]": 12.0}, "run_001")

        # Same ticker in a different batch_run_name is allowed
        db.save_result("AAPL", {"Return [%]": 12.0}, "run_002")
        rows = db.load_results()
        assert len(rows) == 2


@pytest.mark.offline
def test_save_and_load_roundtrip_types_and_metadata():
    """Verify exact round-trip fidelity for floats, numpy scalars, bools, NaN/inf, Timedelta, and metadata."""
    with BacktestDatabaseManager(":memory:") as db:
        result_dict = {
            "Return [%]": np.float64(15.5),
            "# Trades": np.int64(42),
            "Is Valid": np.bool_(True),
            "Sharpe Ratio": np.nan,
            "Profit Factor": np.inf,
            "Duration": pd.Timedelta(days=10, hours=4, minutes=30),
            "_trades": pd.DataFrame({"PnL": [1.0]}),  # must be stripped
        }
        metadata = {
            "cash": 10_000.0,
            "commission": 0.001,
            "spread": 0.0002,
            "trade_on_close": False,
        }
        db.save_result("AAPL", result_dict, "run_roundtrip", metadata=metadata)

        rows = db.load_results(batch_run_name="run_roundtrip")
        assert len(rows) == 1
        row = rows[0]
        assert row["ticker"] == "AAPL"
        assert row["batch_run_name"] == "run_roundtrip"
        assert row["metadata"] == metadata

        metrics = row["metrics"]
        assert "_trades" not in metrics
        assert metrics["Return [%]"] == 15.5
        assert isinstance(metrics["Return [%]"], float)
        assert metrics["# Trades"] == 42
        assert isinstance(metrics["# Trades"], int)
        assert metrics["Is Valid"] is True
        assert metrics["Sharpe Ratio"] is None
        assert metrics["Profit Factor"] is None
        assert metrics["Duration"] == pd.Timedelta(days=10, hours=4, minutes=30)
        assert isinstance(metrics["Duration"], pd.Timedelta)


@pytest.mark.offline
def test_save_and_load_nat_values_zero_trade_backtest():
    """pd.NaT and NumPy NaT values in zero-trade/zero-drawdown backtests must serialise cleanly as None."""
    with BacktestDatabaseManager(":memory:") as db:
        result_dict = {
            "# Trades": 0,
            "Avg. Trade Duration": pd.NaT,
            "Max. Trade Duration": pd.NaT,
            "Avg. Drawdown Duration": np.timedelta64("NaT"),
            "Last Trade Time": np.datetime64("NaT"),
        }
        db.save_result("ZERO_TRADES", result_dict, "run_nat")
        rows = db.load_results(batch_run_name="run_nat")
        assert len(rows) == 1
        metrics = rows[0]["metrics"]
        assert metrics["# Trades"] == 0
        assert metrics["Avg. Trade Duration"] is None
        assert metrics["Max. Trade Duration"] is None
        assert metrics["Avg. Drawdown Duration"] is None
        assert metrics["Last Trade Time"] is None


@pytest.mark.offline
@patch("pyquantflow.backtesting.backtest_database.json.dumps")
@patch("pyquantflow.backtesting.backtest_database.logger")
def test_save_result_serialization_error(mock_logger, mock_dumps):
    """Serialisation errors are logged, re-raised, and do not insert partial rows."""
    mock_dumps.side_effect = TypeError("Object of type XXX is not JSON serializable")

    with BacktestDatabaseManager(":memory:") as db:
        with pytest.raises(TypeError, match="not JSON serializable"):
            db.save_result("AAPL", {"unserializable": {1, 2, 3}}, "test_run_01")

        mock_logger.exception.assert_called_once()
        assert "AAPL" in mock_logger.exception.call_args[0][0]

        cursor = db.conn.cursor()
        cursor.execute("SELECT count(*) FROM backtest_results")
        assert cursor.fetchone()[0] == 0


@pytest.mark.offline
def test_context_manager():
    """Context manager closes the SQLite connection on exit."""
    with BacktestDatabaseManager(":memory:") as db:
        db.create_tables()
        db.conn.execute("SELECT 1")

    with pytest.raises(sqlite3.ProgrammingError):
        db.conn.execute("SELECT 1")


def test_file_backed_persistence_and_legacy_migration(tmp_path):
    """File-backed SQLite DB persists across connections and migrates legacy tables lacking metadata."""
    db_file = tmp_path / "legacy_backtest.db"
    # Create a legacy table without metadata column
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE backtest_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            batch_run_name TEXT NOT NULL,
            metrics JSON
        )
        """
    )
    conn.execute(
        "INSERT INTO backtest_results (ticker, batch_run_name, metrics) VALUES (?, ?, ?)",
        ("LEGACY", "old_run", json.dumps({"Return [%]": 5.0})),
    )
    conn.commit()
    conn.close()

    # Opening with BacktestDatabaseManager must add metadata column seamlessly
    with BacktestDatabaseManager(str(db_file)) as db:
        db.save_result(
            "NEW",
            {"Return [%]": 8.0, "Duration": pd.Timedelta(days=3)},
            "new_run",
            metadata={"cash": 10_000.0},
        )
        all_rows = db.load_results()
        assert len(all_rows) == 2
        by_ticker = {r["ticker"]: r for r in all_rows}
        assert by_ticker["LEGACY"]["metrics"]["Return [%]"] == 5.0
        assert by_ticker["LEGACY"]["metadata"] is None
        assert by_ticker["NEW"]["metrics"]["Duration"] == pd.Timedelta(days=3)
        assert by_ticker["NEW"]["metadata"] == {"cash": 10_000.0}

        # Clean migrated legacy tables must now enforce UNIQUE(batch_run_name, ticker)
        with pytest.raises(sqlite3.IntegrityError):
            db.save_result("NEW", {"Return [%]": 9.0}, "new_run")


def test_legacy_migration_with_existing_duplicates_warns_without_crashing(
    tmp_path, caplog
):
    """Legacy DBs with pre-existing duplicates open cleanly and log a warning."""
    db_file = tmp_path / "legacy_dups.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE backtest_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            batch_run_name TEXT NOT NULL,
            metrics JSON
        )
        """
    )
    conn.executemany(
        "INSERT INTO backtest_results (ticker, batch_run_name, metrics) VALUES (?, ?, ?)",
        [
            ("DUP", "old_run", json.dumps({"Return [%]": 1.0})),
            ("DUP", "old_run", json.dumps({"Return [%]": 2.0})),
        ],
    )
    conn.commit()
    conn.close()

    with caplog.at_level("WARNING"), BacktestDatabaseManager(str(db_file)) as db:
        rows = db.load_results(batch_run_name="old_run")
        assert len(rows) == 2

    assert any("duplicate legacy rows" in rec.message for rec in caplog.records)


@pytest.mark.offline
def test_save_result_commit_false_participates_in_outer_transaction():
    """save_result(..., commit=False) must defer commit to an outer `with db.conn:` block."""
    with BacktestDatabaseManager(":memory:") as db:
        with pytest.raises(RuntimeError, match="abort"), db.conn:
            db.save_result("AAPL", {"Return [%]": 5.0}, "tx_run", commit=False)
            raise RuntimeError("abort")

        assert db.load_results(batch_run_name="tx_run") == []


def test_file_backed_enables_wal_and_busy_timeout(tmp_path):
    """Disk-backed BacktestDatabaseManager connections must enable WAL mode and busy_timeout."""
    db_file = tmp_path / "wal_concurrency.db"
    with BacktestDatabaseManager(str(db_file)) as db:
        journal_mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
        busy_timeout = db.conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(busy_timeout) >= 5000


@pytest.mark.offline
def test_in_memory_db_preserves_pragmas_compatibility():
    """In-memory connection variants must initialise cleanly without WAL errors."""
    for mem_dsn in (":memory:", "file::memory:?cache=shared"):
        with BacktestDatabaseManager(mem_dsn) as db:
            db.save_result("MEM", {"Return [%]": 1.0}, "mem_run")
            rows = db.load_results(batch_run_name="mem_run")
            assert len(rows) == 1
            assert rows[0]["ticker"] == "MEM"


@pytest.mark.offline
def test_uri_in_memory_shares_state_and_creates_no_files(tmp_path, monkeypatch):
    """Shared in-memory SQLite URIs must use uri=True and leave no files on disk."""
    monkeypatch.chdir(tmp_path)
    uri = "file:test_shared_bt?mode=memory&cache=shared"
    with BacktestDatabaseManager(uri) as db1, BacktestDatabaseManager(uri) as db2:
        db1.save_result("URI.AX", {"Return [%]": 12.5}, "shared_run")
        rows = db2.load_results(batch_run_name="shared_run")
        assert len(rows) == 1
        assert rows[0]["ticker"] == "URI.AX"
        assert rows[0]["metrics"]["Return [%]"] == 12.5

    assert list(tmp_path.iterdir()) == []
