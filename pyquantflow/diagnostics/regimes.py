"""
Explosive Bubble & SADF Regime Diagnostics

Audits whether event triggers and model signals fire in safe, stationary regimes
versus dangerous explosive bubble phases detected by the GSADF statistic.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamps

from ._renderer import PALETTE, DiagnosticResult


def plot_sadf_regimes(
    price_series: pd.Series,
    sadf_series: pd.Series,
    critical_value: float = 1.4,
    events: pd.Index | pd.DatetimeIndex | pd.Series | None = None,
    title: str | None = None,
) -> DiagnosticResult:
    """
    Renders price overlaid with GSADF explosive bubble regimes and event triggers.

    Parameters
    ----------
    price_series : pd.Series
        The original price series.
    sadf_series : pd.Series
        The GSADF statistic series matching the price index.
    critical_value : float, default=1.4
        The threshold above which a regime is considered explosive.
    events : Optional[Union[pd.DatetimeIndex, pd.Series]], default=None
        Optional event timestamps to overlay.
    title : Optional[str], default=None
        Custom title for the figure.

    Returns
    -------
    DiagnosticResult
        Dual-panel figure displaying price with bubble regions and the SADF statistic.
    """
    # Normalise mixed timezones, deduplicate, and sort BEFORE plotting
    is_price_dt = pd.api.types.is_datetime64_any_dtype(price_series.index)
    is_sadf_dt = pd.api.types.is_datetime64_any_dtype(sadf_series.index)
    if is_price_dt:
        price_series = normalise_utc_index(price_series)
    else:
        price_series = price_series.copy()
    if is_sadf_dt:
        sadf_series = normalise_utc_index(sadf_series)
    else:
        sadf_series = sadf_series.copy()

    if (
        not price_series.index.is_unique
        or not price_series.index.is_monotonic_increasing
    ):
        price_series = price_series[
            ~price_series.index.duplicated(keep="first")
        ].sort_index()
    if not sadf_series.index.is_unique or not sadf_series.index.is_monotonic_increasing:
        sadf_series = sadf_series[
            ~sadf_series.index.duplicated(keep="first")
        ].sort_index()

    fig = plotly.subplots.make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.05,
    )

    # Top panel: Price (already deduplicated and sorted chronologically)
    fig.add_trace(
        go.Scatter(
            x=price_series.index,
            y=price_series.values,
            mode="lines",
            name="Price",
            line={"color": PALETTE["accent_1"]},
        ),
        row=1,
        col=1,
    )

    # Explosive vrects detection
    mask = sadf_series > critical_value
    if mask.any():
        if len(sadf_series) > 1:
            bar_size = sadf_series.index[1] - sadf_series.index[0]
        else:
            bar_size = pd.Timedelta(days=1) if is_sadf_dt else 1

        changes = mask.ne(mask.shift()).cumsum()
        for _, grp in sadf_series[mask].groupby(changes[mask]):
            x0 = grp.index[0]
            x1 = grp.index[-1]
            if len(grp) == 1:
                x1 = x0 + bar_size

            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor=PALETTE["sl"],
                opacity=0.2,
                layer="below",
                line_width=0,
                row="all",
                col=1,
            )

    # Exclude warm-up NaNs from the explosive regime denominator
    valid_sadf = sadf_series.dropna()
    pct_explosive_regime = (
        float((valid_sadf > critical_value).mean()) if len(valid_sadf) > 0 else 0.0
    )

    n_events_in_explosive = 0
    pct_events_in_explosive = 0.0

    # Event overlays (UTC-normalised, causal ffill alignment — no lookahead)
    if events is not None:
        if isinstance(events, pd.Series):
            if pd.api.types.is_datetime64_any_dtype(events):
                raw_events = pd.Index(events.values)
            else:
                raw_events = events.index
        else:
            raw_events = pd.Index(events)

        if len(raw_events) > 0 and (is_price_dt or is_sadf_dt):
            events_ts: pd.Index = pd.DatetimeIndex(normalise_utc_timestamps(raw_events))
        elif is_price_dt or is_sadf_dt:
            events_ts = pd.DatetimeIndex([], tz="UTC")
        else:
            events_ts = pd.Index(raw_events)

        price_at_events = price_series.reindex(events_ts, method="ffill")

        fig.add_trace(
            go.Scatter(
                x=events_ts,
                y=price_at_events,
                mode="markers",
                marker_color=PALETTE["accent_1"],
                marker_symbol="line-ns-open",
                marker_size=10,
                name="Events",
            ),
            row=1,
            col=1,
        )

        sadf_at_events = sadf_series.reindex(events_ts, method="ffill")
        events_in_bubbles = sadf_at_events > critical_value
        n_events_in_explosive = int(events_in_bubbles.sum())

        if len(events_ts) > 0:
            pct_events_in_explosive = float(n_events_in_explosive / len(events_ts))

    # Bottom panel: GSADF
    fig.add_trace(
        go.Scatter(
            x=sadf_series.index,
            y=sadf_series.values,
            mode="lines",
            name="GSADF",
            line={"color": PALETTE["accent_2"]},
        ),
        row=2,
        col=1,
    )

    fig.add_hline(
        y=critical_value,
        row=2,
        col=1,
        line_dash="dash",
        line_color=PALETTE["warning"],
        annotation_text=f"Critical = {critical_value}",
    )

    max_sadf_stat = float(sadf_series.max()) if not sadf_series.empty else np.nan

    plot_title = title if title else "GSADF Explosive Bubble Regimes"
    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        title=plot_title,
    )

    fig.update_xaxes(rangeslider_visible=False)

    metadata = {
        "pct_explosive_regime": pct_explosive_regime,
        "n_events_in_explosive": n_events_in_explosive,
        "pct_events_in_explosive": pct_events_in_explosive,
        "max_sadf_stat": max_sadf_stat,
        "critical_value": float(critical_value),
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
