"""
Triple Barrier Trajectory Diagnostics Module

Provides visual tools for auditing Triple Barrier parameter calibration (take-profit, stop-loss, and horizon),
sampled price trajectories, exit type distributions, and holding period histograms.
"""

import warnings
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots

from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN
from pyquantflow.core.panel import (
    normalise_utc_index,
    normalise_utc_timestamp,
    normalise_utc_timestamps,
)

from ._renderer import PALETTE, DiagnosticResult, DiagnosticWarning


def plot_barrier_trajectories(
    df: pd.DataFrame,
    event_timestamps: pd.DatetimeIndex,
    pt_mult: float,
    sl_mult: float,
    horizon: int,
    n_events: int = 20,
    price_col: str = "Close",
    vol_col: str = "atr",
    seed: int = 42,
    vol_unit: Literal["auto", "return", "price"] = "auto",
) -> DiagnosticResult:
    """
    Renders price trajectory paths for sampled event entries alongside TP/SL barriers and exit summary panels.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price data, ``label``, ``t1``, and volatility column (``vol_col``).
    event_timestamps : pd.DatetimeIndex
        Timestamps of event entry points to audit.
    pt_mult : float
        Profit-taking barrier multiplier applied to volatility.
    sl_mult : float
        Stop-loss barrier multiplier applied to volatility.
    horizon : int
        Vertical barrier maximum holding period in bars.
    n_events : int, default=20
        Number of events to randomly sample and render in the main trajectory panel.
    price_col : str, default="Close"
        Name of the price column.
    vol_col : str, default="atr"
        Name of the volatility/ATR column used to scale barrier width. Falls back to
        EWMA(span=DEFAULT_VOLATILITY_SPAN=100) fractional-return volatility if missing.
    seed : int, default=42
        Random seed for reproducible event sampling.
    vol_unit : {"auto", "return", "price"}, default="auto"
        Unit convention of ``vol_col``:
        - ``"price"``: price/dollar units (e.g. ATR); barriers are ``p_entry +/- mult * sigma``.
        - ``"return"``: fractional return units (e.g. EWMA std of ``pct_change()``);
          barriers are geometric ``p_entry * exp(+/- mult * sigma)``.
        - ``"auto"``: infers ``"price"`` when ``"atr"`` appears in ``vol_col.lower()``
          (and ``vol_col`` is present in ``df``), otherwise ``"return"``.

    Returns
    -------
    DiagnosticResult
        Contains the 3-panel Plotly figure and metadata (`pct_tp`, `pct_sl`, `pct_timeout`,
        `median_holding_bars`, `n_sampled`).
    """
    if vol_unit not in ("auto", "return", "price"):
        raise ValueError("vol_unit must be 'auto', 'return', or 'price'")

    fig = plotly.subplots.make_subplots(
        rows=2,
        cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        row_heights=[0.65, 0.35],
        vertical_spacing=0.08,
        subplot_titles=[
            "Price Trajectories",
            "Exit Type Distribution",
            "Holding Period (bars)",
        ],
    )

    df = df.copy()
    is_dt_index = pd.api.types.is_datetime64_any_dtype(df.index)
    if is_dt_index:
        df = normalise_utc_index(df)
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        df = df[~df.index.duplicated(keep="first")].sort_index()

    if vol_col not in df.columns:
        warnings.warn(
            f"Column '{vol_col}' not found in df. Falling back to "
            f"EWMA(span={DEFAULT_VOLATILITY_SPAN}) volatility.",
            DiagnosticWarning,
            stacklevel=2,
        )
        sigma = df[price_col].pct_change().ewm(span=DEFAULT_VOLATILITY_SPAN).std()
        resolved_vol_unit = "return"
    else:
        sigma = df[vol_col]
        if vol_unit == "auto":
            resolved_vol_unit = "price" if "atr" in vol_col.lower() else "return"
        else:
            resolved_vol_unit = vol_unit

    df_idx = df.index
    if is_dt_index:
        event_timestamps = pd.DatetimeIndex(normalise_utc_timestamps(event_timestamps))

    valid_events = event_timestamps.intersection(df_idx)
    n_sampled = min(n_events, len(valid_events))

    if n_sampled > 0:
        rng = np.random.default_rng(seed)
        sampled_idx = rng.choice(len(valid_events), size=n_sampled, replace=False)
        sampled_ts = valid_events[np.sort(sampled_idx)]

        for ts in sampled_ts:
            label_val = df.loc[ts, "label"]
            if hasattr(label_val, "iloc"):
                label_val = label_val.iloc[0]

            t1_val = df.loc[ts, "t1"]
            if hasattr(t1_val, "iloc"):
                t1_val = t1_val.iloc[0]

            if pd.isna(t1_val):
                continue

            t1_dt = normalise_utc_timestamp(t1_val) if is_dt_index else t1_val

            colour = (
                PALETTE["tp"]
                if label_val == 2
                else PALETTE["sl"]
                if label_val == 0
                else PALETTE["timeout"]
            )

            entry_idx = df_idx.get_indexer([ts])[0]
            if entry_idx == -1:
                continue

            end_idx_max = min(entry_idx + horizon, len(df) - 1)
            end_ts_max = df_idx[end_idx_max]

            end_ts = min(t1_dt, end_ts_max)

            path = df.loc[ts:end_ts, price_col]
            fig.add_trace(
                go.Scatter(
                    x=path.index,
                    y=path.values,
                    mode="lines",
                    line={"color": colour, "width": 1.2},
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

            p_entry = df.loc[ts, price_col]
            if hasattr(p_entry, "iloc"):
                p_entry = p_entry.iloc[0]
            p_entry = float(p_entry)

            sig = sigma.loc[ts]
            if hasattr(sig, "iloc"):
                sig = sig.iloc[0]
            sig = float(sig)

            if resolved_vol_unit == "price":
                tp_level = p_entry + pt_mult * sig
                sl_level = p_entry - sl_mult * sig
            else:
                tp_level = p_entry * float(np.exp(pt_mult * sig))
                sl_level = p_entry * float(np.exp(-sl_mult * sig))

            fig.add_trace(
                go.Scatter(
                    x=[ts, end_ts],
                    y=[tp_level, tp_level],
                    mode="lines",
                    line={"color": PALETTE["tp"], "dash": "dash"},
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

            fig.add_trace(
                go.Scatter(
                    x=[ts, end_ts],
                    y=[sl_level, sl_level],
                    mode="lines",
                    line={"color": PALETTE["sl"], "dash": "dash"},
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

            fig.add_vline(
                x=end_ts_max, line_dash="dot", line_color="grey", row=1, col=1
            )

    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line={"color": PALETTE["tp"]},
            name="Take Profit",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line={"color": PALETTE["sl"]},
            name="Stop Loss",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line={"color": PALETTE["timeout"]},
            name="Timeout",
        ),
        row=1,
        col=1,
    )

    valid_mask = df.index.isin(valid_events)
    # Exclude NaN labels so exit proportions sum to 1.0 over labelled events
    labels_full = df.loc[valid_mask, "label"].dropna()
    pct_tp = float((labels_full == 2).mean()) if len(labels_full) > 0 else 0.0
    pct_sl = float((labels_full == 0).mean()) if len(labels_full) > 0 else 0.0
    pct_timeout = float((labels_full == 1).mean()) if len(labels_full) > 0 else 0.0

    fig.add_trace(
        go.Bar(
            y=["Exits"],
            x=[pct_tp * 100],
            orientation="h",
            name="Take Profit",
            marker_color=PALETTE["tp"],
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=["Exits"],
            x=[pct_timeout * 100],
            orientation="h",
            name="Timeout",
            marker_color=PALETTE["timeout"],
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=["Exits"],
            x=[pct_sl * 100],
            orientation="h",
            name="Stop Loss",
            marker_color=PALETTE["sl"],
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(barmode="stack")

    t1_full = df.loc[valid_mask, "t1"].dropna()
    holding_bars = []
    for ts, t1 in t1_full.items():
        t1_dt = normalise_utc_timestamp(t1) if is_dt_index else t1
        idx_ts = int(df_idx.get_indexer([ts])[0])
        if idx_ts == -1:
            continue
        # Causal index lookup handles both exact and non-exact t1 timestamps safely
        idx_t1 = int(df_idx.searchsorted(t1_dt, side="right")) - 1
        if idx_t1 >= idx_ts:
            holding_bars.append(idx_t1 - idx_ts)

    if holding_bars:
        fig.add_trace(
            go.Histogram(
                x=holding_bars,
                nbinsx=20,
                marker_color=PALETTE["accent_1"],
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        median_holding_bars = float(np.median(holding_bars))
    else:
        median_holding_bars = 0.0

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        colorway=list(PALETTE.values()),
    )

    metadata = {
        "pct_tp": pct_tp,
        "pct_sl": pct_sl,
        "pct_timeout": pct_timeout,
        "median_holding_bars": median_holding_bars,
        "n_sampled": n_sampled,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
