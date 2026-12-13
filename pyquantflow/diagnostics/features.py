"""
Feature Distribution & FFD Audit Diagnostics

Provides visual proof of stationarity (ADF tests) and feature distribution
shifts (CUSUM downsampling impact) using Fractional Differentiation (FFD).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots

try:
    from scipy.integrate import trapezoid
except ImportError:
    from numpy import trapz as trapezoid
from scipy.stats import gaussian_kde, wasserstein_distance

from pyquantflow.data.features.fractional_differentiation import _adf_test_stat

from ._renderer import PALETTE, DiagnosticResult


def plot_downsampling_shift(
    raw_df: pd.DataFrame,
    event_df: pd.DataFrame,
    feature_cols: list[str],
    n_bins: int = 50,
    divergence_metric: str = "kl",
    flag_threshold: float | None = None,
) -> DiagnosticResult:
    """
    Audits how event-based downsampling reshapes feature distributions.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Continuous bar DataFrame containing the features.
    event_df : pd.DataFrame
        Event-sampled (e.g., CUSUM filtered) DataFrame containing the features.
    feature_cols : List[str]
        List of feature column names to evaluate.
    n_bins : int, default=50
        Number of points to evaluate the KDE over.
    divergence_metric : str, default="kl"
        Metric to compute divergence. One of ``"kl"`` (Kullback-Leibler),
        ``"js"`` (Jensen-Shannon), or ``"wasserstein"``.
    flag_threshold : Optional[float], default=None
        Absolute divergence threshold above which a feature is flagged.
        Defaults to ``0.1`` nats for ``"kl"``, ``0.05`` nats for ``"js"``,
        and ``0.1 * std(raw)`` for ``"wasserstein"``.

    Returns
    -------
    DiagnosticResult
        Multi-subplot figure with KDE overlays and divergence scores.
    """
    if divergence_metric not in ("kl", "js", "wasserstein"):
        raise ValueError("divergence_metric must be 'kl', 'js', or 'wasserstein'")

    fig = plotly.subplots.make_subplots(
        rows=1,
        cols=max(len(feature_cols), 1),
        subplot_titles=feature_cols,
        horizontal_spacing=0.05,
    )

    divergence_scores: dict[str, float] = {}
    feature_thresholds: dict[str, float] = {}
    flagged_features: list[str] = []

    for i, col in enumerate(feature_cols):
        raw_vals = raw_df[col].dropna()
        event_vals = event_df[col].dropna()

        if len(raw_vals) < 2 or len(event_vals) < 2:
            divergence_scores[col] = np.nan
            continue

        if raw_vals.var() == 0 or event_vals.var() == 0:
            divergence_scores[col] = np.nan
            continue

        try:
            raw_kde = gaussian_kde(raw_vals)
            event_kde = gaussian_kde(event_vals)
        except (np.linalg.LinAlgError, ValueError):
            divergence_scores[col] = np.nan
            continue

        # Shared evaluation grid
        min_val = min(raw_vals.min(), event_vals.min())
        max_val = max(raw_vals.max(), event_vals.max())
        x_grid = np.linspace(min_val, max_val, n_bins)

        raw_pdf = raw_kde(x_grid)
        event_pdf = event_kde(x_grid)

        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=raw_pdf,
                mode="lines",
                name="Raw",
                line={"color": PALETTE["accent_1"]},
                showlegend=(i == 0),
            ),
            row=1,
            col=i + 1,
        )

        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=event_pdf,
                mode="lines",
                name="Event",
                line={"color": PALETTE["accent_2"]},
                showlegend=(i == 0),
            ),
            row=1,
            col=i + 1,
        )

        if divergence_metric in ("kl", "js"):
            sigma = max(float(raw_vals.std()), float(event_vals.std()), 1e-6)
            support_min = (
                min(float(raw_vals.min()), float(event_vals.min())) - 3.5 * sigma
            )
            support_max = (
                max(float(raw_vals.max()), float(event_vals.max())) + 3.5 * sigma
            )
            eval_grid = np.linspace(support_min, support_max, max(500, n_bins * 5))

            dens_raw = raw_kde(eval_grid)
            dens_event = event_kde(eval_grid)

            # Ensure proper continuous probability measures: \int p(x) dx = 1
            int_raw = trapezoid(dens_raw, eval_grid)
            int_event = trapezoid(dens_event, eval_grid)
            p_cont = dens_event / (int_event if int_event > 0 else 1.0)
            q_cont = dens_raw / (int_raw if int_raw > 0 else 1.0)

            eps = 1e-12
            p_clipped = np.maximum(p_cont, eps)
            q_clipped = np.maximum(q_cont, eps)
            # Renormalise clipped densities so \int p_safe dx = \int q_safe dx = 1
            p_safe = p_clipped / trapezoid(p_clipped, eval_grid)
            q_safe = q_clipped / trapezoid(q_clipped, eval_grid)

            if divergence_metric == "kl":
                integrand = p_safe * np.log(p_safe / q_safe)
                score = max(0.0, float(trapezoid(integrand, eval_grid)))
                default_thresh = 0.1
            else:
                m_safe = 0.5 * (p_safe + q_safe)
                integrand = 0.5 * p_safe * np.log(
                    p_safe / m_safe
                ) + 0.5 * q_safe * np.log(q_safe / m_safe)
                score = max(0.0, float(trapezoid(integrand, eval_grid)))
                default_thresh = 0.05
        else:
            score = float(wasserstein_distance(event_vals, raw_vals))
            raw_std = float(raw_vals.std())
            default_thresh = 0.1 * raw_std if raw_std > 0 else 0.1

        divergence_scores[col] = float(score)
        feature_thresholds[col] = (
            float(flag_threshold) if flag_threshold is not None else default_thresh
        )

    for i, col in enumerate(feature_cols):
        score = divergence_scores.get(col, np.nan)
        thresh = feature_thresholds.get(col, np.inf)
        if np.isfinite(score) and score > thresh:
            flagged_features.append(col)
            if i < len(fig.layout.annotations):
                fig.layout.annotations[i].text = f"{col} ⚠"

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        title_text="Feature Distribution Shift (Raw vs Downsampled)",
    )

    metadata = {
        "divergence_scores": divergence_scores,
        "n_features_flagged": len(flagged_features),
        "flagged_features": flagged_features,
        "divergence_metric": divergence_metric,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)


def _extract_plot_x(index: pd.Index) -> pd.Index:
    """Extracts a 1D x-axis index suitable for Plotly traces from single or MultiIndex."""
    if isinstance(index, pd.MultiIndex):
        if "datetime" in index.names:
            return index.get_level_values("datetime")
        return index.get_level_values(0)
    return index


def plot_stationarity_profile(
    raw_series: pd.Series,
    ffd_series: pd.Series,
    d_order: float,
    ticker: str | None = None,
    max_lags: int = 40,
) -> DiagnosticResult:
    """
    Visualises the stationarity profile and memory preservation of an FFD series.

    Parameters
    ----------
    raw_series : pd.Series
        Original raw time series.
    ffd_series : pd.Series
        Fractionally differentiated time series.
    d_order : float
        The differencing order d* used for FFD.
    ticker : Optional[str], default=None
        Symbol/name of the ticker for metadata logging.
    max_lags : int, default=40
        Maximum number of lags to plot in the ACF chart.

    Returns
    -------
    DiagnosticResult
        Dual-panel figure with time series overlay and ACF bar chart.
    """
    fig = plotly.subplots.make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.1,
        specs=[[{"secondary_y": True}], [{}]],
        subplot_titles=("Series Overlay", "Autocorrelation Function (ACF)"),
    )

    # Top panel: Series Overlay (MultiIndex-safe x-axis)
    fig.add_trace(
        go.Scatter(
            x=_extract_plot_x(raw_series.index),
            y=raw_series.values,
            mode="lines",
            name="Raw",
            line={"color": PALETTE["accent_1"]},
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=_extract_plot_x(ffd_series.index),
            y=ffd_series.values,
            mode="lines",
            name=f"FFD (d={d_order:.2f})",
            line={"color": PALETTE["accent_2"]},
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    # Bottom panel: Gap-safe ACF (do NOT collapse internal NaNs via .dropna())
    lags = list(range(max_lags + 1))

    def _calc_acf(series: pd.Series, k: int) -> float:
        if isinstance(series.index, pd.MultiIndex) and "ticker" in series.index.names:
            return float(
                series.groupby(level="ticker").apply(lambda x: x.autocorr(lag=k)).mean()
            )
        return float(series.autocorr(lag=k))

    raw_acf = [_calc_acf(raw_series, k) for k in lags]
    ffd_acf = [_calc_acf(ffd_series, k) for k in lags]

    fig.add_trace(
        go.Bar(
            x=lags,
            y=raw_acf,
            name="Raw ACF",
            marker_color=PALETTE["accent_1"],
            legendgroup="raw",
            offsetgroup=1,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=lags,
            y=ffd_acf,
            name="FFD ACF",
            marker_color=PALETTE["accent_2"],
            legendgroup="ffd",
            offsetgroup=2,
        ),
        row=2,
        col=1,
    )

    # Annotations & Layout (preserve NaN ADF stats instead of coercing to 0.0)
    def _calc_adf(series: pd.Series) -> float:
        if isinstance(series.index, pd.MultiIndex) and "ticker" in series.index.names:
            stats = series.groupby(level="ticker").apply(
                lambda x: _adf_test_stat(x.dropna())
            )
            return float(stats.mean())
        return float(_adf_test_stat(series.dropna()))

    adf_stat = _calc_adf(ffd_series)
    adf_text = f"{adf_stat:.3f}" if np.isfinite(adf_stat) else "N/A"

    fig.add_annotation(
        text=f"ADF t={adf_text} | d*={d_order:.2f}",
        xref="x domain",
        yref="y domain",
        x=0.98,
        y=0.95,
        row=2,
        col=1,
        showarrow=False,
        font={"size": 13},
        bgcolor="rgba(15, 15, 19, 0.8)",
        bordercolor=PALETTE["accent_2"],
        borderwidth=1,
    )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        barmode="group",
        bargap=0.15,
        bargroupgap=0.1,
    )

    fig.update_xaxes(tickmode="linear", dtick=5, row=2, col=1)

    metadata = {
        "adf_stat": float(adf_stat),
        "d_order": float(d_order),
        "lag1_acf_raw": float(raw_acf[1]) if len(raw_acf) > 1 else np.nan,
        "lag1_acf_ffd": float(ffd_acf[1]) if len(ffd_acf) > 1 else np.nan,
        "ticker": ticker,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
