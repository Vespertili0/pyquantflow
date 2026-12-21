import json
import logging
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from pyquantflow.backtesting.backtest_database import _deserialise_value

try:
    import altair as alt
except ImportError:  # pragma: no cover - optional UI dependency
    alt = None

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional UI dependency
    st = None

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
ALTAIR_MAX_ROWS = 5_000


def _report_error(message: str) -> None:
    """Log an error and surface it in Streamlit when available."""
    logger.error(message)
    if st is not None:
        st.error(message)


def is_safe_path(path_str: str, base_dir: Path | None = None) -> bool:
    """Check whether a requested file path resolves strictly inside ``base_dir``."""
    if not isinstance(path_str, str):
        return False
    stripped = path_str.strip()
    if not stripped or stripped == ":memory:" or stripped.lower().startswith("file:"):
        return False

    root = BASE_DIR if base_dir is None else Path(base_dir).resolve()
    try:
        requested_path = Path(stripped).resolve()
        return requested_path != root and requested_path.is_relative_to(root)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Path validation failed for '%s': %s", path_str, exc)
        return False


def get_db_connection(
    db_path: str, base_dir: Path | None = None
) -> sqlite3.Connection | None:
    """Create a read-only SQLite database connection after validating the path."""
    if not is_safe_path(db_path, base_dir=base_dir):
        _report_error(f"Refused to open database outside workspace root: {db_path}")
        return None
    resolved = Path(db_path.strip()).resolve()
    if not resolved.is_file():
        _report_error(f"Database file does not exist: {resolved}")
        return None
    try:
        return sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    except Exception as exc:
        logger.exception("Failed to connect to database at %s", resolved)
        _report_error(
            f"Error connecting to database ({db_path}): {type(exc).__name__}: {exc}"
        )
        return None


@contextmanager
def open_db_connection(
    db_path: str, base_dir: Path | None = None
) -> Iterator[sqlite3.Connection | None]:
    """Context manager guaranteeing SQLite connections are closed even on error."""
    conn = get_db_connection(db_path, base_dir=base_dir)
    try:
        yield conn
    finally:
        if conn is not None:
            conn.close()


def get_tickers(conn: sqlite3.Connection) -> list[str]:
    """Fetch sorted ticker symbols from the stock database."""
    try:
        query = "SELECT ticker FROM tickers ORDER BY ticker"
        df = pd.read_sql_query(query, conn)
        return df["ticker"].tolist()
    except Exception as exc:
        logger.exception("Error fetching tickers")
        _report_error(f"Error fetching tickers: {type(exc).__name__}: {exc}")
        return []


def get_stock_data(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    """Fetch OHLCV price history for a single ticker."""
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM tickers WHERE ticker = ?", (ticker,))
        row = cursor.fetchone()
        if not row:
            return pd.DataFrame()

        ticker_id = row[0]
        query = """
            SELECT datetime, open, high, low, close, volume
            FROM price_data
            WHERE ticker_id = ?
            ORDER BY datetime
        """
        return pd.read_sql_query(
            query, conn, params=(ticker_id,), parse_dates=["datetime"]
        )
    except Exception as exc:
        logger.exception("Error fetching stock data for %s", ticker)
        _report_error(
            f"Error fetching stock data for {ticker}: {type(exc).__name__}: {exc}"
        )
        return pd.DataFrame()


def parse_metrics_json(raw_value: Any) -> dict[str, Any]:
    """Validate and parse a JSON metrics payload into a dictionary safely."""
    if raw_value is None:
        return {}
    if isinstance(raw_value, dict):
        try:
            return _deserialise_value(raw_value)
        except (TypeError, ValueError) as exc:
            logger.warning("Failed to deserialise metrics dictionary: %s", exc)
            return {}
    if isinstance(raw_value, float) and pd.isna(raw_value):
        return {}
    if isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            logger.warning("Malformed JSON in metrics column: %s", exc)
            return {}
        if isinstance(parsed, dict):
            try:
                return _deserialise_value(parsed)
            except (TypeError, ValueError) as exc:
                logger.warning("Failed to deserialise metrics payload: %s", exc)
                return {}
        logger.warning(
            "Expected JSON object in metrics column, got %s.", type(parsed).__name__
        )
        return {}

    logger.warning(
        "Unexpected metrics payload type %s; ignoring.", type(raw_value).__name__
    )
    return {}


def get_backtest_results(conn: sqlite3.Connection) -> pd.DataFrame:
    """Fetch and safely normalise backtest results from SQLite."""
    try:
        query = "SELECT * FROM backtest_results"
        df = pd.read_sql_query(query, conn)
        if not df.empty and "metrics" in df.columns:
            parsed_metrics = [parse_metrics_json(val) for val in df["metrics"]]
            metrics_df = pd.json_normalize(parsed_metrics)
            metrics_df.index = df.index
            df = pd.concat([df.drop(columns=["metrics"]), metrics_df], axis=1)
        return df
    except Exception as exc:
        logger.exception("Error fetching backtest results")
        _report_error(f"Error fetching backtest results: {type(exc).__name__}: {exc}")
        return pd.DataFrame()


def prepare_chart_dataframe(
    df: pd.DataFrame, max_rows: int = ALTAIR_MAX_ROWS
) -> tuple[pd.DataFrame, bool]:
    """Cap chart DataFrames to Altair's row budget while retaining the latest bars."""
    if len(df) <= max_rows:
        return df, False
    return df.iloc[-max_rows:].copy(), True


def main() -> None:  # pragma: no cover - Streamlit UI entry point
    """Render the Streamlit stock and backtest visualisation dashboard."""
    if st is None or alt is None:
        raise RuntimeError(
            "Both 'streamlit' and 'altair' are required to run the dashboard UI."
        )

    alt.data_transformers.disable_max_rows()
    st.set_page_config(page_title="Stock & Backtest Dashboard", layout="wide")
    st.title("Stock & Backtest Dashboard")

    st.sidebar.header("Configuration")
    default_stock_db = str(BASE_DIR / "stocks.db")
    default_backtest_db = str(BASE_DIR / "backtest_results.db")

    stock_db_path = st.sidebar.text_input("Stock Database Path", value=default_stock_db)
    backtest_db_path = st.sidebar.text_input(
        "Backtest Database Path", value=default_backtest_db
    )

    tab1, tab2 = st.tabs(["Stock Data", "Backtest Results"])

    with tab1:
        st.header("Stock Data Visualisation")

        if is_safe_path(stock_db_path) and os.path.exists(stock_db_path):
            with open_db_connection(stock_db_path) as conn_stock:
                if conn_stock is not None:
                    tickers = get_tickers(conn_stock)
                    if tickers:
                        selected_ticker = st.selectbox("Select Ticker", tickers)
                        if selected_ticker:
                            df_stock = get_stock_data(conn_stock, selected_ticker)
                            if not df_stock.empty:
                                st.write(f"Displaying data for **{selected_ticker}**")
                                chart_df, was_truncated = prepare_chart_dataframe(
                                    df_stock
                                )
                                if was_truncated:
                                    st.info(
                                        f"Displaying the most recent {ALTAIR_MAX_ROWS:,} "
                                        f"of {len(df_stock):,} rows to keep the chart responsive."
                                    )

                                base = alt.Chart(chart_df).encode(
                                    x="datetime:T",
                                    tooltip=[
                                        "datetime",
                                        "open",
                                        "high",
                                        "low",
                                        "close",
                                        "volume",
                                    ],
                                )
                                rule = base.mark_rule().encode(
                                    alt.Y("low:Q").title("Price").scale(zero=False),
                                    alt.Y2("high:Q"),
                                )
                                bar = base.mark_bar().encode(
                                    y="open:Q",
                                    y2="close:Q",
                                    color=alt.condition(
                                        "datum.open <= datum.close",
                                        alt.value("#06982d"),
                                        alt.value("#ae1325"),
                                    ),
                                )
                                chart = (
                                    (rule + bar)
                                    .properties(
                                        width="container",
                                        height=600,
                                        title=f"{selected_ticker} Price History",
                                    )
                                    .interactive()
                                )
                                st.altair_chart(chart, use_container_width=True)

                                with st.expander("View Raw Data"):
                                    st.dataframe(df_stock)
                            else:
                                st.warning(f"No data found for {selected_ticker}")
                    else:
                        st.warning("No tickers found in the database.")
        else:
            st.error("Stock database not found.")

    with tab2:
        st.header("Backtest Results")

        if is_safe_path(backtest_db_path) and os.path.exists(backtest_db_path):
            with open_db_connection(backtest_db_path) as conn_backtest:
                if conn_backtest is not None:
                    df_results = get_backtest_results(conn_backtest)
                    if not df_results.empty:
                        if "batch_run_name" in df_results.columns:
                            batch_runs = df_results["batch_run_name"].unique().tolist()
                            selected_batch = st.multiselect(
                                "Filter by Batch Run", batch_runs, default=batch_runs
                            )
                            if selected_batch:
                                df_results = df_results[
                                    df_results["batch_run_name"].isin(selected_batch)
                                ]
                        st.dataframe(df_results)
                    else:
                        st.info("No backtest results found.")
        else:
            st.error("Backtest database not found.")


if __name__ == "__main__":  # pragma: no cover
    main()
