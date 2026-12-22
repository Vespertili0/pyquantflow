import json
import sqlite3
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from dashboard import dashboard
from pyquantflow.backtesting import (
    BacktestDatabaseManager,
    BatchBacktester,
    aggregate_batch_statistics,
)
from pyquantflow.core.dataset import LabelSchema
from pyquantflow.strategies import SmaCross
from pyquantflow.strategies.signal_strategy import (
    SignalStrategy,
    project_signals_to_bars,
)
from tests.oracles import oracle_c_short_t200_series


def _synthetic_ohlcv(seed: int = 42, n_bars: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2023-01-01", periods=n_bars, freq="D", tz="UTC")
    returns = rng.normal(0.0005, 0.015, size=n_bars)
    close = 50.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.015,
            "Low": close * 0.985,
            "Close": close,
            "Volume": rng.integers(1_000, 10_000, size=n_bars),
        },
        index=dates,
    )


def test_end_to_end_batch_backtest_and_sqlite_roundtrip(tmp_path):
    """End-to-end offline integration: BatchBacktester -> SmaCross -> SQLite -> load_results."""
    results_db = tmp_path / "results.db"
    data_map = {
        "SYNTH_A": _synthetic_ohlcv(seed=1, n_bars=120),
        "SYNTH_B": _synthetic_ohlcv(seed=2, n_bars=120),
    }

    with BatchBacktester(results_db_path=str(results_db)) as bt:
        avg = bt.run_batch_backtest(
            strategy_class=SmaCross,
            data=data_map,
            cash=10_000.0,
            commission=0.001,
            spread=0.0002,
        )

        assert isinstance(avg, dict)
        assert set(bt.results["individual_results"].keys()) == {"SYNTH_A", "SYNTH_B"}
        for ticker, stats in bt.results["individual_results"].items():
            assert "Error" not in stats, f"Backtest failed for {ticker}: {stats}"
            assert "Return [%]" in stats
            assert "# Trades" in stats

        # Recompute via public aggregate_batch_statistics for parity
        assert avg == aggregate_batch_statistics(bt.results["individual_results"])

        # Database must be empty prior to explicit save
        assert bt.results_db.load_results() == []

        batch_name = bt.save_batch_results()
        assert batch_name is not None
        assert batch_name.endswith("_SmaCross")

    # Verify persistence across a fresh connection
    with BacktestDatabaseManager(str(results_db)) as db:
        rows = db.load_results(batch_run_name=batch_name)
        assert len(rows) == 2
        tickers = {r["ticker"] for r in rows}
        assert tickers == {"SYNTH_A", "SYNTH_B"}
        for r in rows:
            assert "Return [%]" in r["metrics"]
            assert isinstance(r["metrics"]["Duration"], pd.Timedelta)
            assert r["metadata"]["cash"] == 10_000.0
            assert r["metadata"]["commission"] == 0.001
            assert r["metadata"]["spread"] == 0.0002


@pytest.mark.offline
def test_end_to_end_signal_strategy_in_batch_backtester():
    """End-to-end offline ML Signal Bridge execution via BatchBacktester."""
    ohlcv = oracle_c_short_t200_series(seed=7)
    event_idx = pd.DatetimeIndex([ohlcv.index[10], ohlcv.index[50], ohlcv.index[100]])
    events = pd.DataFrame(
        {
            "final_decision": [1, 1, 1],
            "secondary_proba": [0.8, 0.7, 0.9],
        },
        index=event_idx,
    )
    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    with BatchBacktester(":memory:") as bt:
        avg = bt.run_batch_backtest(
            strategy_class=SignalStrategy,
            data={"ML_ASSET": projected},
            cash=10_000.0,
            commission=0.0,
            label_schema=LabelSchema.BINARY,
            max_holding_bars=10,
        )
        assert "Return [%]" in avg
        stats = bt.results["individual_results"]["ML_ASSET"]
        assert stats["# Trades"] >= 1


# ---------------------------------------------------------------------------
# Dashboard Hardening Tests (dashboard/dashboard.py)
# ---------------------------------------------------------------------------


@pytest.mark.offline
def test_dashboard_parse_metrics_json_handles_malformed_payloads():
    """Malformed, NULL, or non-dict JSON payloads must not crash json_normalize."""
    assert dashboard.parse_metrics_json(None) == {}
    assert dashboard.parse_metrics_json(np.nan) == {}
    assert dashboard.parse_metrics_json("{not valid json") == {}
    assert dashboard.parse_metrics_json("[1, 2, 3]") == {}
    assert dashboard.parse_metrics_json(12345) == {}
    assert dashboard.parse_metrics_json('{"Return [%]": 4.2}') == {"Return [%]": 4.2}


@pytest.mark.offline
def test_dashboard_get_backtest_results_malformed_json_in_sqlite():
    """get_backtest_results must gracefully normalise rows containing invalid metrics JSON."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            """
            CREATE TABLE backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT,
                batch_run_name TEXT,
                metrics JSON
            )
            """
        )
        conn.executemany(
            "INSERT INTO backtest_results (ticker, batch_run_name, metrics) VALUES (?, ?, ?)",
            [
                ("GOOD", "run1", json.dumps({"Return [%]": 12.5})),
                ("BAD_STR", "run1", "{corrupt"),
                ("BAD_LIST", "run1", "[1, 2]"),
                ("NULL_ROW", "run1", None),
            ],
        )
        conn.commit()
        df = dashboard.get_backtest_results(conn)
        assert len(df) == 4
        assert "Return [%]" in df.columns
        assert df.loc[df["ticker"] == "GOOD", "Return [%]"].iloc[0] == 12.5
    finally:
        conn.close()


@pytest.mark.offline
def test_dashboard_get_backtest_results_deserialises_typed_markers():
    """Typed Timedelta/Timestamp markers saved by BacktestDatabaseManager must not mangle columns."""
    with BacktestDatabaseManager(":memory:") as db:
        db.save_result(
            "AAPL",
            {
                "Return [%]": 12.5,
                "Duration": pd.Timedelta(days=10, hours=2),
                "Start": pd.Timestamp("2023-01-01T00:00:00+00:00"),
            },
            "run_typed",
        )
        df = dashboard.get_backtest_results(db.conn)
        assert len(df) == 1
        assert df["Duration"].iloc[0] == pd.Timedelta(days=10, hours=2)
        assert df["Start"].iloc[0] == pd.Timestamp("2023-01-01T00:00:00+00:00")
        assert not any(
            col.endswith((".__type__", ".total_seconds", ".iso")) for col in df.columns
        )


@pytest.mark.offline
def test_dashboard_prepare_chart_dataframe_handles_over_5000_rows():
    """DataFrames exceeding Altair's 5,000-row limit are truncated cleanly with flag."""
    n_rows = 6_500
    df = pd.DataFrame(
        {
            "datetime": pd.date_range("2020-01-01", periods=n_rows, freq="h"),
            "open": np.ones(n_rows),
            "high": np.ones(n_rows),
            "low": np.ones(n_rows),
            "close": np.ones(n_rows),
            "volume": np.ones(n_rows),
        }
    )
    trimmed, was_truncated = dashboard.prepare_chart_dataframe(df)
    assert was_truncated is True
    assert len(trimmed) == dashboard.ALTAIR_MAX_ROWS
    # Retains the most recent rows
    assert trimmed["datetime"].iloc[-1] == df["datetime"].iloc[-1]

    small, small_truncated = dashboard.prepare_chart_dataframe(df.iloc[:100])
    assert small_truncated is False
    assert len(small) == 100


@pytest.mark.offline
def test_dashboard_surfaces_real_error_details_on_query_failure():
    """Query errors must surface underlying exception type and message (never swallowed)."""
    conn = sqlite3.connect(":memory:")
    reported: list[str] = []
    mock_st = MagicMock()
    mock_st.error.side_effect = lambda msg: reported.append(msg)

    try:
        # Table 'tickers' does not exist -> OperationalError
        old_st = dashboard.st
        dashboard.st = mock_st
        try:
            tickers = dashboard.get_tickers(conn)
        finally:
            dashboard.st = old_st
        assert tickers == []
        assert len(reported) == 1
        assert "DatabaseError" in reported[0]
        assert "no such table" in reported[0].lower()
    finally:
        conn.close()


def test_dashboard_open_db_connection_closes_on_exception(tmp_path):
    """open_db_connection must always close the SQLite connection even on exception."""
    db_file = tmp_path / "dash_test.db"
    sqlite3.connect(str(db_file)).close()

    captured_conn = None
    with (
        pytest.raises(RuntimeError, match="boom"),
        dashboard.open_db_connection(str(db_file), base_dir=tmp_path) as conn,
    ):
        captured_conn = conn
        conn.execute("SELECT 1")
        raise RuntimeError("boom")

    assert captured_conn is not None
    with pytest.raises(sqlite3.ProgrammingError):
        captured_conn.execute("SELECT 1")
