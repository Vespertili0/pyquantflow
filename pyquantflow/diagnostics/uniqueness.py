"""
Concurrency & Sample Uniqueness Diagnostics Module

Provides diagnostics for evaluating trade concurrency (c_t) and return-weighted sample uniqueness (u_i)
to detect hidden label redundancy and sample size collapse.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots

from pyquantflow.core.panel import normalise_utc_timestamps

from ._renderer import PALETTE, DiagnosticResult


def _extract_datetime_index(index: pd.Index) -> pd.DatetimeIndex:
    """Extracts and UTC-normalises datetime values from a single or MultiIndex."""
    if isinstance(index, pd.MultiIndex):
        raw = (
            index.get_level_values("datetime")
            if "datetime" in index.names
            else index.get_level_values(-1)
        )
    else:
        raw = index
    return pd.DatetimeIndex(normalise_utc_timestamps(raw))


def _infer_bar_grid(
    t0_utc: pd.DatetimeIndex,
    t1_utc: pd.DatetimeIndex,
    bar_index: pd.DatetimeIndex | None = None,
) -> pd.DatetimeIndex:
    """Builds a sorted, unique UTC bar grid from an explicit bar_index or inferred cadence."""
    if bar_index is not None:
        grid = pd.DatetimeIndex(normalise_utc_timestamps(bar_index))
        grid = grid.dropna().unique().sort_values()
        if len(grid) > 0:
            return grid

    unique_t0 = t0_utc.unique().sort_values()
    inferred_freq: str | pd.offsets.BaseOffset = "B"
    if len(unique_t0) >= 2:
        deltas = pd.Series(unique_t0).diff().dropna()
        positive_deltas = deltas[deltas > pd.Timedelta(0)]
        if len(positive_deltas) > 0:
            median_delta = pd.Timedelta(positive_deltas.median())
            if median_delta < pd.Timedelta(days=1):
                inferred_freq = pd.tseries.frequencies.to_offset(median_delta)
            elif median_delta == pd.Timedelta(days=1):
                has_weekends = bool((unique_t0.dayofweek >= 5).any())
                inferred_freq = "D" if has_weekends else "B"
            else:
                inferred_freq = pd.tseries.frequencies.to_offset(median_delta)

    date_range = pd.date_range(
        start=t0_utc.min(), end=t1_utc.max(), freq=inferred_freq, tz="UTC"
    )
    if len(date_range) == 0:
        combined = pd.DatetimeIndex(
            np.unique(np.concatenate([t0_utc.asi8, t1_utc.asi8])), tz="UTC"
        )
        return combined
    return date_range


def plot_sample_concurrency(
    t1_series: pd.Series,
    weight_series: pd.Series | None = None,
    concurrency_threshold_pct: float = 0.75,
    bar_index: pd.DatetimeIndex | None = None,
) -> DiagnosticResult:
    """
    Renders a dual-axis diagnostic chart showing active label concurrency (c_t) and sample uniqueness (u_i).

    Parameters
    ----------
    t1_series : pd.Series
        Event resolution timestamps where index represents event start time (t0) and values are end times (t1).
    weight_series : Optional[pd.Series], default=None
        Return-attributed sample uniqueness weights to overlay on secondary y-axis.
        When provided, Kish's scale-invariant effective sample size ``(sum w_i)^2 / sum w_i^2``
        is reported. When ``None``, López de Prado's effective independent sample count
        ``sum(u_i)`` is reported.
    concurrency_threshold_pct : float, default=0.75
        Percentile threshold of c_t above which contiguous time periods are shaded as warning bands.
    bar_index : Optional[pd.DatetimeIndex], default=None
        Optional explicit bar grid timestamps over which concurrency is evaluated.
        If ``None``, the bar grid frequency is inferred from ``t1_series``.

    Returns
    -------
    DiagnosticResult
        Contains dual-axis Plotly figure and metadata (`mean_uniqueness`, `peak_concurrency`,
        `effective_sample_size`, `ess_method`, `pct_high_concurrency`).
    """
    valid_s = t1_series.dropna()
    t0_utc = _extract_datetime_index(valid_s.index)
    t1_utc = pd.DatetimeIndex(normalise_utc_timestamps(valid_s))

    if len(t0_utc) == 0:
        raise ValueError("t1_series is empty or contains only NaTs")

    date_range = _infer_bar_grid(t0_utc, t1_utc, bar_index=bar_index)
    bars_i8 = date_range.asi8
    t0_i8 = t0_utc.asi8
    t1_i8 = t1_utc.asi8

    # Difference-array concurrency over UTC nanosecond grid
    start_idx = np.searchsorted(bars_i8, t0_i8, side="left")
    end_idx = np.searchsorted(bars_i8, t1_i8, side="right")

    diff = np.zeros(len(bars_i8) + 1)
    for s, e in zip(start_idx, end_idx):
        diff[s] += 1
        diff[min(e, len(bars_i8))] -= 1
    c_t = np.cumsum(diff)[:-1]

    # Point uniqueness and per-event average uniqueness (u_i)
    point_u = np.divide(1.0, c_t, out=np.zeros_like(c_t, dtype=float), where=c_t > 0)
    cum_u = np.insert(np.cumsum(point_u), 0, 0.0)
    u_i = np.array(
        [
            (cum_u[min(e, len(bars_i8))] - cum_u[s]) / max(min(e, len(bars_i8)) - s, 1)
            for s, e in zip(start_idx, end_idx)
        ],
        dtype=float,
    )

    fig = plotly.subplots.make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.05,
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(
        go.Bar(
            x=date_range,
            y=c_t,
            name="Concurrency c_t",
            marker_color=PALETTE["accent_1"],
        ),
        row=1,
        col=1,
    )

    threshold_value = float(np.percentile(c_t, concurrency_threshold_pct * 100))

    high_conc_mask = c_t > threshold_value
    runs = []
    in_run = False
    start_run = 0
    for i in range(len(high_conc_mask)):
        if high_conc_mask[i] and not in_run:
            start_run = i
            in_run = True
        elif not high_conc_mask[i] and in_run:
            runs.append((start_run, i - 1))
            in_run = False
    if in_run:
        runs.append((start_run, len(high_conc_mask) - 1))

    for s, e in runs:
        fig.add_vrect(
            x0=date_range[s],
            x1=date_range[e],
            fillcolor=PALETTE["warning"],
            opacity=0.15,
            layer="below",
            line_width=0,
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=t0_utc,
            y=u_i,
            mode="markers",
            name="Uniqueness u_i",
            marker_color=PALETTE["accent_2"],
        ),
        row=2,
        col=1,
    )

    aligned_weights: pd.Series | None = None
    if weight_series is not None:
        w_utc_idx = _extract_datetime_index(weight_series.index)
        aligned_weights = pd.Series(
            weight_series.to_numpy(dtype=float), index=w_utc_idx
        )
        aligned_weights = aligned_weights[
            ~aligned_weights.index.duplicated(keep="first")
        ].sort_index()
        aligned_weights = aligned_weights.dropna()

        fig.add_trace(
            go.Scatter(
                x=aligned_weights.index,
                y=aligned_weights.values,
                mode="lines",
                name="Sample Weight",
                line_color="rgba(255, 255, 255, 0.5)",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        colorway=list(PALETTE.values()),
        showlegend=False,
    )

    if aligned_weights is not None:
        # Kish's Effective Sample Size: N_eff = (sum w_i)^2 / sum w_i^2
        # Scale-invariant (N_eff(c * w) == N_eff(w)) and bounded in [1, N].
        w_arr = aligned_weights.to_numpy(dtype=float)
        if len(w_arr) > 0 and np.sum(w_arr**2) > 0:
            eff_sample_size = float((np.sum(w_arr) ** 2) / np.sum(w_arr**2))
        else:
            eff_sample_size = 0.0
        ess_method = "kish_weighted"
    else:
        # López de Prado's effective independent sample count: sum_i u_i
        eff_sample_size = float(np.sum(u_i)) if len(u_i) > 0 else 0.0
        ess_method = "lopez_de_prado_sum_u"

    metadata = {
        "mean_uniqueness": float(u_i.mean()) if len(u_i) > 0 else 0.0,
        "peak_concurrency": int(c_t.max()) if len(c_t) > 0 else 0,
        "effective_sample_size": eff_sample_size,
        "ess_method": ess_method,
        "pct_high_concurrency": float(high_conc_mask.sum() / len(c_t))
        if len(c_t) > 0
        else 0.0,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
