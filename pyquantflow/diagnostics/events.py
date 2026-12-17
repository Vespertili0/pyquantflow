"""
Event Diagnostics Module

Provides visualisation wrappers for auditing CUSUM event trigger timestamps on single-asset
and multi-asset panels.
"""

import warnings

import pandas as pd
import plotly.graph_objects as go
import plotly.subplots

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamps

from ._renderer import PALETTE, DiagnosticResult, DiagnosticWarning, FigureFactory


def _extract_events_utc(events: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    """Normalises an events Series or DatetimeIndex into a UTC DatetimeIndex."""
    if isinstance(events, pd.DatetimeIndex):
        raw = events
    elif isinstance(events, pd.Series) and pd.api.types.is_datetime64_any_dtype(events):
        raw = pd.Index(events.values)
    elif isinstance(events, pd.Series):
        raw = events.index
    else:
        raw = pd.Index(events)
    return pd.DatetimeIndex(normalise_utc_timestamps(raw))


def _calendar_years_span(index: pd.Index) -> float:
    """Computes exact fractional calendar years spanned by a sorted datetime index."""
    if len(index) <= 1:
        return 0.0
    delta = index[-1] - index[0]
    total_seconds = delta.total_seconds()
    if total_seconds <= 0.0:
        return 0.0
    return float(total_seconds / (86400.0 * 365.25))


def plot_cusum_events(
    df: pd.DataFrame,
    price_col: str = "Close",
    events: pd.Series | pd.DatetimeIndex | None = None,
    ticker: str = "unknown",
) -> DiagnosticResult:
    """
    Renders price series (OHLC Candlestick or Line) with overlaid CUSUM event markers.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data. Uses OHLC columns if present, otherwise falls back to `price_col`.
    price_col : str, default="Close"
        Name of the price column to render if OHLC columns are missing.
    events : Optional[pd.Series | pd.DatetimeIndex], default=None
        Series or DatetimeIndex of CUSUM event trigger timestamps.
    ticker : str, default="unknown"
        Symbol/name of the ticker for metadata logging.

    Returns
    -------
    DiagnosticResult
        Contains the Plotly figure and metadata (`n_events`, `event_density`, `ticker`).
    """
    fig = FigureFactory.create()

    is_dt_index = pd.api.types.is_datetime64_any_dtype(df.index)
    if is_dt_index:
        df = normalise_utc_index(df)
    else:
        df = df.copy()
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        df = df[~df.index.duplicated(keep="first")].sort_index()

    has_ohlc = all(col in df.columns for col in ["Open", "High", "Low", "Close"])

    if has_ohlc:
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(x=df.index, y=df[price_col], mode="lines", name="Price")
        )

    n_events = 0
    event_density = 0.0

    if events is not None and len(events) > 0:
        n_events = len(events)
        calendar_years = _calendar_years_span(df.index) if is_dt_index else 0.0
        if calendar_years > 0.0:
            event_density = n_events / calendar_years

        events_idx = _extract_events_utc(events) if is_dt_index else pd.Index(events)

        # Causal alignment (no lookahead to future bars)
        y_vals = df[price_col].reindex(events_idx, method="ffill")

        fig.add_trace(
            go.Scatter(
                x=events_idx,
                y=y_vals.values,
                mode="markers",
                marker_color=PALETTE["accent_1"],
                marker_symbol="line-ns-open",
                marker_size=12,
                name="CUSUM Events",
            )
        )

    metadata = {
        "n_events": n_events,
        "event_density": float(event_density),
        "ticker": ticker,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)


def plot_multi_asset_events(
    multi_asset_df: pd.DataFrame,
    tickers: list[str],
    max_tickers: int = 5,
    events_map: dict[str, pd.DatetimeIndex] | None = None,
) -> DiagnosticResult:
    """
    Renders stacked, synchronised price subplots across multiple tickers with CUSUM event overlays.

    Parameters
    ----------
    multi_asset_df : pd.DataFrame
        MultiIndex DataFrame with levels ("datetime", "ticker").
    tickers : List[str]
        List of ticker symbols to visualise.
    max_tickers : int, default=5
        Maximum number of subplots to render. Truncates and raises `DiagnosticWarning` if exceeded.
    events_map : Optional[Dict[str, pd.DatetimeIndex]], default=None
        Mapping of ticker symbols to CUSUM event timestamps.

    Returns
    -------
    DiagnosticResult
        Contains the multi-subplot Plotly figure and metadata (`n_events`, `event_density`, `tickers`).
    """
    if len(tickers) == 0:
        fig = FigureFactory.create()
        return DiagnosticResult(
            figure=fig,
            metadata={"n_events": 0, "event_density": 0.0, "tickers": []},
        )

    if len(tickers) > max_tickers:
        warnings.warn(
            f"Number of tickers ({len(tickers)}) exceeds max_tickers ({max_tickers}). Truncating.",
            DiagnosticWarning,
            stacklevel=2,
        )
        tickers = tickers[:max_tickers]

    fig = plotly.subplots.make_subplots(
        rows=len(tickers),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=tickers,
    )

    total_events = 0
    total_calendar_years = 0.0

    for i, ticker in enumerate(tickers):
        row = i + 1
        df_tk = multi_asset_df.xs(ticker, level="ticker")
        is_dt_index = pd.api.types.is_datetime64_any_dtype(df_tk.index)
        if is_dt_index:
            df_tk = normalise_utc_index(df_tk)
        else:
            df_tk = df_tk.copy()
        if not df_tk.index.is_unique or not df_tk.index.is_monotonic_increasing:
            df_tk = df_tk[~df_tk.index.duplicated(keep="first")].sort_index()

        has_ohlc = all(col in df_tk.columns for col in ["Open", "High", "Low", "Close"])
        if has_ohlc:
            fig.add_trace(
                go.Candlestick(
                    x=df_tk.index,
                    open=df_tk["Open"],
                    high=df_tk["High"],
                    low=df_tk["Low"],
                    close=df_tk["Close"],
                    name=f"{ticker} Price",
                ),
                row=row,
                col=1,
            )
        else:
            price_col = "Close" if "Close" in df_tk.columns else df_tk.columns[0]
            fig.add_trace(
                go.Scatter(
                    x=df_tk.index,
                    y=df_tk[price_col],
                    mode="lines",
                    name=f"{ticker} Price",
                ),
                row=row,
                col=1,
            )

        if events_map is not None and ticker in events_map:
            events = events_map[ticker]
            if events is not None:
                if is_dt_index:
                    total_calendar_years += _calendar_years_span(df_tk.index)
                if len(events) > 0:
                    n_events = len(events)
                    total_events += n_events

                    price_col = (
                        "Close" if "Close" in df_tk.columns else df_tk.columns[0]
                    )
                    events_idx = (
                        _extract_events_utc(events) if is_dt_index else pd.Index(events)
                    )

                    # Causal alignment (no lookahead to future bars)
                    y_vals = df_tk[price_col].reindex(events_idx, method="ffill")

                    fig.add_trace(
                        go.Scatter(
                            x=events_idx,
                            y=y_vals.values,
                            mode="markers",
                            marker_color=PALETTE["accent_1"],
                            marker_symbol="line-ns-open",
                            marker_size=12,
                            name=f"{ticker} Events",
                        ),
                        row=row,
                        col=1,
                    )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        colorway=list(PALETTE.values()),
    )
    fig.update_xaxes(rangeslider_visible=False)

    metadata = {
        "n_events": total_events,
        "event_density": float(total_events / total_calendar_years)
        if total_calendar_years > 0
        else 0.0,
        "tickers": tickers,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
