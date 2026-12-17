"""
Concurrency & Sample Uniqueness Diagnostics Module

Provides diagnostics for evaluating trade concurrency (c_t) and return-weighted sample uniqueness (u_i)
to detect hidden label redundancy and sample size collapse.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamps

from ._renderer import PALETTE, DiagnosticResult


def _normalise_multiindex_utc_ns(midx: pd.MultiIndex) -> pd.MultiIndex:
    """Normalise a MultiIndex datetime level to UTC nanosecond resolution."""
    dt_level: str | int = "datetime" if "datetime" in midx.names else -1
    dt_pos = (
        midx.names.index(dt_level)
        if isinstance(dt_level, str)
        else (midx.nlevels + dt_level)
    )
    norm_mi = normalise_utc_index(midx, datetime_level=dt_pos)
    arrays = [norm_mi.get_level_values(i) for i in range(norm_mi.nlevels)]
    arrays[dt_pos] = pd.DatetimeIndex(arrays[dt_pos]).as_unit("ns")
    return pd.MultiIndex.from_arrays(arrays, names=list(norm_mi.names))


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
            np.unique(
                np.concatenate([t0_utc.as_unit("ns").asi8, t1_utc.as_unit("ns").asi8])
            ),
            tz="UTC",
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
    bars_i8 = date_range.as_unit("ns").asi8
    t0_i8 = t0_utc.as_unit("ns").asi8
    t1_i8 = t1_utc.as_unit("ns").asi8

    if np.any(t1_i8 < t0_i8):
        raise ValueError(
            "t1 contains resolution timestamps strictly earlier than start timestamps (t1 < t0)."
        )

    # Difference-array concurrency over half-open (t0, t1] intervals on UTC nanosecond grid
    start_idx = np.searchsorted(bars_i8, t0_i8, side="right")
    end_idx = np.searchsorted(bars_i8, t1_i8, side="right")

    # Ensure instantaneous single-bar events (t0 == t1) or sub-bar intervals
    # retain a non-zero 1-bar lifespan [s, s+1) on the discrete bar timeline
    instantaneous_mask = end_idx <= start_idx
    if np.any(instantaneous_mask):
        start_idx = np.where(
            instantaneous_mask, np.maximum(0, start_idx - 1), start_idx
        )
        end_idx = np.where(instantaneous_mask, start_idx + 1, end_idx)

    diff = np.zeros(len(bars_i8) + 1)
    for s, e in zip(start_idx, end_idx):
        diff[s] += 1
        diff[min(e, len(bars_i8))] -= 1
    c_t = np.cumsum(diff)[:-1]

    # Point uniqueness and per-event average uniqueness (u_i)
    point_u = np.divide(1.0, c_t, out=np.zeros_like(c_t, dtype=float), where=c_t > 0)
    cum_u = np.insert(np.cumsum(point_u), 0, 0.0)
    u_i = np.zeros(len(t0_i8), dtype=float)
    for i, (s, e) in enumerate(zip(start_idx, end_idx)):
        e_clipped = min(e, len(bars_i8))
        count = max(1, e_clipped - s)
        if e_clipped > s:
            u_i[i] = (cum_u[e_clipped] - cum_u[s]) / count
        else:
            idx = min(s, len(point_u) - 1)
            u_i[i] = point_u[idx] if idx >= 0 else 1.0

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
        if (
            isinstance(valid_s.index, pd.MultiIndex)
            and isinstance(weight_series.index, pd.MultiIndex)
            and set(valid_s.index.names) == set(weight_series.index.names)
        ):
            valid_mi = _normalise_multiindex_utc_ns(valid_s.index)
            w_mi = _normalise_multiindex_utc_ns(weight_series.index)
            if w_mi.names != valid_mi.names:
                w_mi = w_mi.reorder_levels(list(valid_mi.names))
            w_s = pd.Series(weight_series.to_numpy(dtype=float), index=w_mi)
            w_s = w_s[~w_s.index.duplicated(keep="first")]
            aligned_weights = w_s.reindex(valid_mi).dropna()

            w_plot_x = _extract_datetime_index(aligned_weights.index).as_unit("ns")
            order = np.argsort(w_plot_x.asi8, kind="mergesort")
            plot_x = w_plot_x[order]
            plot_y = aligned_weights.to_numpy(dtype=float)[order]
        else:
            t0_ns_idx = t0_utc.as_unit("ns")
            w_utc_idx = _extract_datetime_index(weight_series.index).as_unit("ns")
            w_s = pd.Series(weight_series.to_numpy(dtype=float), index=w_utc_idx)
            w_s = w_s[~w_s.index.duplicated(keep="first")]
            aligned_weights = w_s.reindex(t0_ns_idx).dropna().sort_index()
            plot_x = aligned_weights.index
            plot_y = aligned_weights.to_numpy(dtype=float)

        fig.add_trace(
            go.Scatter(
                x=plot_x,
                y=plot_y,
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
