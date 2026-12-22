"""
CV Split Leakage Auditor

Provides visual proof that training label event horizons do not overlap with test
evaluation windows, and exposes fold-to-fold feature distribution drift.
"""

import math
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import ks_2samp

from pyquantflow.core.panel import align_t1_to_X, normalise_utc_timestamps
from pyquantflow.model.cross_validation import CombinatorialPurgedKFold, PurgedKFoldCV

from ._renderer import PALETTE, DiagnosticResult, DiagnosticWarning, FigureFactory


def _contiguous_segments(indices: np.ndarray) -> list[np.ndarray]:
    """Splits a sorted integer index array into contiguous runs."""
    if len(indices) == 0:
        return []
    sorted_idx = np.sort(indices)
    diffs = np.where(np.diff(sorted_idx) > 1)[0]
    return [seg for seg in np.split(sorted_idx, diffs + 1) if len(seg) > 0]


def plot_cv_splits(
    cv_splitter: PurgedKFoldCV | CombinatorialPurgedKFold,
    X: pd.DataFrame,
    y: pd.Series,
) -> DiagnosticResult:
    """
    Renders a Gantt-style timeline of CV splits and exposes t1 horizon and embargo leakage.

    Parameters
    ----------
    cv_splitter : PurgedKFoldCV or CombinatorialPurgedKFold
        The cross-validation splitter instance.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training targets.

    Returns
    -------
    DiagnosticResult
        Figure with Gantt chart of splits and leakage metadata.
    """
    fig = FigureFactory.create()

    splits = list(cv_splitter.split(X, y))
    n_splits = len(splits)

    datetime_level = getattr(cv_splitter, "datetime_level", "datetime")
    if isinstance(X.index, pd.MultiIndex):
        if isinstance(datetime_level, int) or datetime_level in X.index.names:
            raw_times = X.index.get_level_values(datetime_level)
        elif "datetime" in X.index.names:
            raw_times = X.index.get_level_values("datetime")
        else:
            raw_times = X.index.get_level_values(0)
    else:
        raw_times = X.index

    is_datetime = pd.api.types.is_datetime64_any_dtype(raw_times)
    if is_datetime:
        times = pd.DatetimeIndex(normalise_utc_timestamps(raw_times)).as_unit("ns")
        unique_times = pd.DatetimeIndex(np.sort(times.unique())).as_unit("ns")
        time_pos = np.searchsorted(unique_times.asi8, times.asi8)
    else:
        times = pd.Index(raw_times)
        unique_times = pd.Index(np.sort(times.unique()))
        time_pos = unique_times.searchsorted(times)

    # Resolve t1 for both PurgedKFoldCV and CombinatorialPurgedKFold via align_t1_to_X
    splitter_t1 = getattr(cv_splitter, "t1", None)
    aligned_t1: pd.Series | None = None
    if splitter_t1 is not None and len(X) > 0:
        aligned_t1 = align_t1_to_X(X, splitter_t1, datetime_level=datetime_level)

    if isinstance(cv_splitter, PurgedKFoldCV):
        embargo_pct = float(getattr(cv_splitter, "embargo_pct", 0.0) or 0.0)
        embargo_bars = (
            math.ceil(len(unique_times) * embargo_pct) if embargo_pct > 0.0 else 0
        )
    else:
        embargo_bars = int(getattr(cv_splitter, "embargo_limit", 0) or 0)

    has_leakage = False
    leaking_fold_indices: list[int] = []
    test_legend_shown = False
    train_legend_shown = False
    t1_legend_shown = False

    for i, (train_idx_raw, test_idx_raw) in enumerate(splits):
        train_idx = np.sort(np.asarray(train_idx_raw, dtype=int))
        test_idx = np.sort(np.asarray(test_idx_raw, dtype=int))
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        train_segments = _contiguous_segments(np.unique(time_pos[train_idx]))
        test_segments = _contiguous_segments(np.unique(time_pos[test_idx]))

        fold_leaks = False
        train_t0 = times[train_idx]
        test_t0 = times[test_idx]
        if aligned_t1 is not None:
            train_t1_slice = aligned_t1.iloc[train_idx]
            train_t1_eff = pd.DatetimeIndex(
                train_t1_slice.where(
                    train_t1_slice.notna(),
                    pd.Series(train_t0, index=train_t1_slice.index),
                )
            )
        else:
            train_t1_eff = train_t0

        # Render training segments
        for seg in train_segments:
            seg_start = unique_times[seg[0]]
            seg_end = unique_times[seg[-1]]
            seg_dur = (
                (seg_end - seg_start).total_seconds() * 1000.0
                if is_datetime
                else (seg_end - seg_start)
            )
            fig.add_trace(
                go.Bar(
                    base=seg_start,
                    x=[seg_dur],
                    y=[f"Fold {i}"],
                    orientation="h",
                    marker_color="steelblue",
                    name="Train",
                    showlegend=not train_legend_shown,
                )
            )
            train_legend_shown = True

        # Render each contiguous test block and audit pre-test, post-test, & embargo leakage
        for t_seg in test_segments:
            block_min = unique_times[t_seg[0]]
            block_max = unique_times[t_seg[-1]]
            block_dur = (
                (block_max - block_min).total_seconds() * 1000.0
                if is_datetime
                else (block_max - block_min)
            )

            fig.add_trace(
                go.Bar(
                    base=block_min,
                    x=[block_dur],
                    y=[f"Fold {i}"],
                    orientation="h",
                    marker_color="darkorange",
                    name="Test",
                    showlegend=not test_legend_shown,
                )
            )
            test_legend_shown = True

            effective_test_max = block_max
            if aligned_t1 is not None:
                block_test_rows = test_idx[
                    (test_t0 >= block_min) & (test_t0 <= block_max)
                ]
                valid_test_t1s = aligned_t1.iloc[block_test_rows].dropna()
                if len(valid_test_t1s) > 0:
                    max_test_t1 = valid_test_t1s.max()
                    effective_test_max = max(effective_test_max, max_test_t1)

            # Embargo end timestamp derived from splitter embargo_pct / embargo_limit
            embargo_end_ts = None
            if embargo_bars > 0 and len(unique_times) > 0:
                pos = int(unique_times.searchsorted(effective_test_max, side="right"))
                if pos < len(unique_times):
                    end_pos = min(pos + embargo_bars - 1, len(unique_times) - 1)
                    embargo_end_ts = unique_times[end_pos]

            # Audit both pre-test (t1 >= block_min) and post-test (t0 <= effective_test_max) leakage
            purge_leak = bool(
                np.any((train_t0 <= effective_test_max) & (train_t1_eff >= block_min))
            )
            embargo_leak = False
            if embargo_end_ts is not None:
                embargo_leak = bool(
                    np.any(
                        (train_t0 > effective_test_max) & (train_t0 <= embargo_end_ts)
                    )
                )
            if purge_leak or embargo_leak:
                fold_leaks = True

            # Pre-block purge shading strictly bound to fold i's y-row
            pre_train_times = train_t0[train_t0 < block_min]
            if len(pre_train_times) > 0:
                purge_x0 = pre_train_times.max()
                if purge_x0 < block_min:
                    fig.add_shape(
                        type="rect",
                        xref="x",
                        yref="y",
                        x0=purge_x0,
                        x1=block_min,
                        y0=i - 0.4,
                        y1=i + 0.4,
                        fillcolor=PALETTE["sl"],
                        opacity=0.15,
                        layer="below",
                        line_width=0,
                    )

            # Post-block embargo shading strictly bound to fold i's y-row
            if embargo_end_ts is not None and embargo_end_ts > effective_test_max:
                fig.add_shape(
                    type="rect",
                    xref="x",
                    yref="y",
                    x0=effective_test_max,
                    x1=embargo_end_ts,
                    y0=i - 0.4,
                    y1=i + 0.4,
                    fillcolor="grey",
                    opacity=0.15,
                    layer="below",
                    line_width=0,
                )

        if fold_leaks:
            has_leakage = True
            leaking_fold_indices.append(i)

        # Plot aligned t1 tick marks for training samples
        if aligned_t1 is not None:
            t1_train_vals = aligned_t1.iloc[train_idx].dropna().values
            fig.add_trace(
                go.Scatter(
                    x=t1_train_vals,
                    y=[f"Fold {i}"] * len(t1_train_vals),
                    mode="markers",
                    marker_symbol="line-ns-open",
                    marker_color=PALETTE["timeout"],
                    showlegend=not t1_legend_shown,
                    name="t₁ horizons",
                )
            )
            t1_legend_shown = True

    if has_leakage:
        warnings.warn(
            f"Leakage detected in folds: {leaking_fold_indices}. "
            "Training horizons or embargo windows overlap with test sets.",
            DiagnosticWarning,
            stacklevel=2,
        )

    layout_kwargs = {
        "template": "plotly_dark",
        "font": {"family": "Inter, DM Mono, monospace", "size": 13},
        "paper_bgcolor": "#0F0F13",
        "plot_bgcolor": "#0F0F13",
        "barmode": "overlay",
        "title": "Cross-Validation Splits & Purging",
        "xaxis_type": "date" if is_datetime else "linear",
    }

    fig.update_layout(**layout_kwargs)

    metadata = {
        "n_splits": n_splits,
        "has_leakage": has_leakage,
        "leaking_fold_indices": leaking_fold_indices,
        "embargo_bars": embargo_bars,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)


def plot_fold_feature_drift(
    X: pd.DataFrame,
    cv_splitter: PurgedKFoldCV | CombinatorialPurgedKFold,
    feature_col: str,
) -> DiagnosticResult:
    """
    Renders distribution drift of a specific feature across CV fold training sets.

    Parameters
    ----------
    X : pd.DataFrame
        Training features.
    cv_splitter : PurgedKFoldCV or CombinatorialPurgedKFold
        The cross-validation splitter instance.
    feature_col : str
        The feature column to plot.

    Returns
    -------
    DiagnosticResult
        Figure with violin plots per fold and quantitative feature drift metadata.
    """
    fig = FigureFactory.create()

    dummy_y = pd.Series(0, index=X.index)
    splits = list(cv_splitter.split(X, dummy_y))

    full_vals = X[feature_col].dropna().to_numpy(dtype=float)
    fold_arrays: list[np.ndarray] = []
    fold_means: list[float] = []
    fold_stds: list[float] = []
    fold_ks_stats: list[float] = []

    for i, (train_idx, _) in enumerate(splits):
        train_vals = X.iloc[train_idx][feature_col].dropna().to_numpy(dtype=float)
        fold_arrays.append(train_vals)

        if len(train_vals) > 0:
            fold_means.append(float(np.mean(train_vals)))
            fold_stds.append(
                float(np.std(train_vals, ddof=1)) if len(train_vals) > 1 else 0.0
            )
            ks_stat = (
                float(ks_2samp(train_vals, full_vals).statistic)
                if len(full_vals) > 0
                else np.nan
            )
            fold_ks_stats.append(ks_stat)
        else:
            fold_means.append(np.nan)
            fold_stds.append(np.nan)
            fold_ks_stats.append(np.nan)

        fig.add_trace(
            go.Violin(
                y=train_vals,
                name=f"Fold {i}",
                box_visible=True,
                meanline_visible=True,
                line_color=PALETTE["accent_1"],
            )
        )

    # Pairwise maximum two-sample KS drift across non-empty folds
    non_empty = [arr for arr in fold_arrays if len(arr) > 0]
    pairwise_ks: list[float] = []
    for idx_a in range(len(non_empty)):
        for idx_b in range(idx_a + 1, len(non_empty)):
            pairwise_ks.append(
                float(ks_2samp(non_empty[idx_a], non_empty[idx_b]).statistic)
            )
    max_ks_drift = float(max(pairwise_ks)) if pairwise_ks else 0.0

    valid_means = [m for m in fold_means if np.isfinite(m)]
    mean_spread = (
        float(max(valid_means) - min(valid_means)) if len(valid_means) >= 2 else 0.0
    )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        title=f"Feature Drift: {feature_col} (Training Folds)",
    )

    metadata = {
        "n_splits": len(splits),
        "feature_col": feature_col,
        "fold_means": fold_means,
        "fold_stds": fold_stds,
        "fold_ks_stats": fold_ks_stats,
        "max_ks_drift": max_ks_drift,
        "mean_spread": mean_spread,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
