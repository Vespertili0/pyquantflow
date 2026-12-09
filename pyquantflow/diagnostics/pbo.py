"""
CPCV Path Fan Chart & PBO Visualiser

Measures and visualises the Probability of Backtest Overfitting (PBO) across all
combinatorial paths from StrategyLab's out-of-sample combinations.
"""

import itertools
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots
from scipy.stats import rankdata

from ._renderer import PALETTE, DiagnosticResult


def compute_pbo(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the Probability of Backtest Overfitting (PBO) following
    Bailey, Borwein, López de Prado, and Zhu (2015).

    Parameters
    ----------
    returns_matrix : np.ndarray
        2D array of shape (T, N) containing returns for N candidate strategies
        over T observations.
    n_splits : int, default=8
        Number of equal temporal sub-matrices S. Must be even and >= 2.

    Returns
    -------
    tuple[float, np.ndarray, np.ndarray, np.ndarray]
        - pbo_estimate: Probability that in-sample optimal strategy underperforms
          median out-of-sample performance (proportion of relative rank percentiles <= 0.5).
        - rank_distribution: Array of relative out-of-sample rank percentiles w_bar in (0, 1).
        - pbo_matrix: Array of shape (C, N) containing OOS performance metrics for all combinations.
        - logits: Array of log-odds lambda_c = ln(w_bar / (1 - w_bar)).
    """
    T, N = returns_matrix.shape
    if N < 2 or T < 2:
        return 0.0, np.array([0.5]), np.zeros((1, max(N, 1))), np.array([0.0])

    # S must be even and <= T
    S = min(n_splits, T)
    if S % 2 != 0:
        S -= 1
    S = max(S, 2)

    # Split T observations into S contiguous temporal blocks
    indices = np.arange(T)
    blocks = np.array_split(indices, S)

    k = S // 2
    combos = list(itertools.combinations(range(S), k))

    rank_dist = []
    pbo_matrix = []
    logits = []

    for is_blocks in combos:
        oos_blocks = [b for b in range(S) if b not in is_blocks]
        is_idx = np.concatenate([blocks[b] for b in is_blocks])
        oos_idx = np.concatenate([blocks[b] for b in oos_blocks])

        is_ret = returns_matrix[is_idx, :]
        oos_ret = returns_matrix[oos_idx, :]

        # Performance metric (Sharpe ratio) per strategy
        def _calc_perf(ret: np.ndarray) -> np.ndarray:
            mu = np.mean(ret, axis=0)
            std = (
                np.std(ret, axis=0, ddof=1) if len(ret) > 1 else np.zeros(ret.shape[1])
            )
            std = np.where(std == 0, 1e-8, std)
            return mu / std

        is_perf = _calc_perf(is_ret)
        oos_perf = _calc_perf(oos_ret)

        pbo_matrix.append(oos_perf)

        # In-sample optimal strategy selection
        best_is = int(np.argmax(is_perf))

        # Rank of IS-optimal strategy out-of-sample (1 = worst, N = best)
        oos_ranks = rankdata(oos_perf, method="average")
        w_bar = float(oos_ranks[best_is] / (N + 1.0))
        rank_dist.append(w_bar)

        eps = 1e-8
        w_bar_clipped = np.clip(w_bar, eps, 1.0 - eps)
        logits.append(float(np.log(w_bar_clipped / (1.0 - w_bar_clipped))))

    rank_dist_arr = np.array(rank_dist)
    pbo_estimate = float(np.mean(rank_dist_arr <= 0.5))
    return pbo_estimate, rank_dist_arr, np.array(pbo_matrix), np.array(logits)


def plot_cpcv_paths(
    population: Any,  # skfolio.Population
    benchmark_sharpe: float = 0.0,
    annualisation_factor: float = 252.0,
) -> DiagnosticResult:
    """
    Renders an equity fan chart of CPCV paths and a Sharpe Ratio histogram for PBO.

    Parameters
    ----------
    population : skfolio.Population
        The population of portfolios from StrategyLab.evaluate_robustness_combinatorial().
    benchmark_sharpe : float, default=0.0
        The target Sharpe Ratio below which a strategy is considered overfit.
    annualisation_factor : float, default=252.0
        Periods per year used in the backtest (unused mathematically here since
        the skfolio.Population handles annualisation natively, provided for API parity).

    Returns
    -------
    DiagnosticResult
        Dual-panel figure with equity paths fan chart and Sharpe distribution.
    """
    n_paths = (
        len(population)
        if not isinstance(population, np.ndarray)
        else population.shape[1]
    )
    if n_paths == 0:
        raise ValueError("Population is empty. Cannot compute PBO.")

    # Extract data from population / DataFrame / ndarray
    if isinstance(population, pd.DataFrame):
        paths = [population[col] for col in population.columns]
        sharpes = np.array(
            [
                float(
                    np.mean(population[col])
                    / (np.std(population[col], ddof=1) or 1e-8)
                    * np.sqrt(annualisation_factor)
                )
                for col in population.columns
            ]
        )
        cum_paths = [(1 + s).cumprod() for s in paths]
        aligned_df = pd.concat(cum_paths, axis=1).ffill()
        returns_matrix = population.values
    elif isinstance(population, np.ndarray):
        returns_matrix = population
        paths = [pd.Series(population[:, i]) for i in range(population.shape[1])]
        sharpes = np.array(
            [
                float(
                    np.mean(population[:, i])
                    / (np.std(population[:, i], ddof=1) or 1e-8)
                    * np.sqrt(annualisation_factor)
                )
                for i in range(population.shape[1])
            ]
        )
        cum_paths = [(1 + s).cumprod() for s in paths]
        aligned_df = pd.concat(cum_paths, axis=1).ffill()
    else:
        paths = [
            p.returns if hasattr(p, "returns") else pd.Series(p) for p in population
        ]
        sharpes = np.array(
            [
                float(p.annualized_sharpe_ratio)
                if hasattr(p, "annualized_sharpe_ratio")
                else float(
                    np.mean(s)
                    / (np.std(s, ddof=1) or 1e-8)
                    * np.sqrt(annualisation_factor)
                )
                for p, s in zip(population, paths)
            ]
        )
        cum_paths = [(1 + s).cumprod() for s in paths]
        aligned_df = pd.concat(cum_paths, axis=1).ffill()
        returns_df = pd.concat(paths, axis=1).fillna(0.0)
        returns_matrix = returns_df.values

    common_index = aligned_df.index
    path_matrix = aligned_df.values

    # Compute percentiles
    with np.errstate(invalid="ignore"):
        median_path = np.nanmedian(path_matrix, axis=1)
        p5 = np.nanpercentile(path_matrix, 5, axis=1)
        p95 = np.nanpercentile(path_matrix, 95, axis=1)

    fig = plotly.subplots.make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.1,
        subplot_titles=(
            "OOS Equity Paths (Combinatorial CV)",
            "Distribution of OOS Sharpe Ratios",
        ),
    )

    # Top panel: Fan chart
    # Band first (layer below)
    fig.add_trace(
        go.Scatter(
            x=common_index,
            y=p95,
            fill=None,
            mode="lines",
            line_color="rgba(0,0,0,0)",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=common_index,
            y=p5,
            fill="tonexty",
            mode="lines",
            line_color="rgba(0,0,0,0)",
            fillcolor="rgba(167, 139, 250, 0.15)",  # faint PALETTE["accent_2"]
            name="5th–95th Pct",
        ),
        row=1,
        col=1,
    )

    # Plot all individual paths very faintly
    # Subsampling might be necessary if n_paths is huge (e.g. thousands),
    # but Plotly handles hundreds fine.
    for i in range(n_paths):
        fig.add_trace(
            go.Scatter(
                x=common_index,
                y=path_matrix[:, i],
                mode="lines",
                line=dict(color="rgba(200, 200, 200, 0.15)", width=0.8),
                showlegend=False,
                name=f"Path {i}",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    # Median path on top
    fig.add_trace(
        go.Scatter(
            x=common_index,
            y=median_path,
            mode="lines",
            line=dict(color=PALETTE["accent_1"], width=2.5),
            name="Median Path",
        ),
        row=1,
        col=1,
    )

    # Bottom panel: Sharpe Histogram
    fig.add_trace(
        go.Histogram(
            x=sharpes,
            marker_color=PALETTE["accent_2"],
            name="OOS Sharpe",
            nbinsx=30,
        ),
        row=2,
        col=1,
    )

    median_oos_sharpe = float(np.median(sharpes))
    pct5_oos_sharpe = float(np.percentile(sharpes, 5))
    pct95_oos_sharpe = float(np.percentile(sharpes, 95))

    fig.add_vline(
        x=median_oos_sharpe,
        row=2,
        col=1,
        line_dash="dash",
        line_color=PALETTE["accent_1"],
        annotation_text=f"Median={median_oos_sharpe:.2f}",
        annotation_position="top left",
    )

    fig.add_vline(
        x=pct5_oos_sharpe,
        row=2,
        col=1,
        line_dash="dot",
        line_color=PALETTE["warning"],
        annotation_text=f"5th Pct={pct5_oos_sharpe:.2f}",
        annotation_position="top left",
    )

    # Multi-trial combinatorial PBO evaluation (Bailey & López de Prado, 2015)
    if n_paths >= 2 and returns_matrix.shape[0] >= 2:
        pbo_estimate, rank_dist, pbo_mat, logits = compute_pbo(returns_matrix)
    else:
        pbo_estimate = float((sharpes < benchmark_sharpe).mean())
        rank_dist = np.array([0.5])
        pbo_mat = np.array([sharpes])
        logits = np.array([0.0])

    fig.add_annotation(
        text=f"PBO = {pbo_estimate:.1%}",
        xref="paper",
        yref="paper",
        x=0.95,
        y=0.05,
        row=2,
        col=1,
        showarrow=False,
        font=dict(size=14, color=PALETTE["warning"]),
        bgcolor="rgba(15, 15, 19, 0.8)",
    )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        xaxis2_title="Annualised Sharpe Ratio",
        yaxis_title="Cumulative Equity",
        yaxis2_title="Count",
    )

    # Use logarithmic y-axis if equity grows significantly (optional, leaving linear as default)
    # fig.update_yaxes(type="log", row=1, col=1)

    metadata = {
        "pbo_estimate": pbo_estimate,
        "median_oos_sharpe": median_oos_sharpe,
        "pct5_oos_sharpe": pct5_oos_sharpe,
        "pct95_oos_sharpe": pct95_oos_sharpe,
        "n_paths": n_paths,
        "pbo_matrix": pbo_mat,
        "rank_distribution": rank_dist,
        "pbo_logits": logits,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
