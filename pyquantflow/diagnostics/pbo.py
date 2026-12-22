"""
CPCV Path Fan Chart & PBO Visualiser

Measures and visualises the Probability of Backtest Overfitting (PBO) across all
combinatorial paths from StrategyLab's out-of-sample combinations.
"""

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots
from scipy.stats import rankdata

from ._renderer import PALETTE, DiagnosticResult


def _safe_sharpe_1d(values: np.ndarray, annualisation_factor: float = 1.0) -> float:
    """
    Compute a scale-invariant, zero-variance-safe Sharpe ratio for a 1D return array.

    Returns ``np.nan`` if no finite observations exist, and ``0.0`` if fewer than
    two finite observations exist or the sample variance is zero (including
    floating-point rounding noise on constant return streams).
    """
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    if finite.size < 2:
        return 0.0
    if float(np.max(finite)) == float(np.min(finite)):
        return 0.0

    max_abs = float(np.max(np.abs(finite)))
    if max_abs == 0.0:
        return 0.0

    scaled = finite / max_abs
    mu = float(np.mean(scaled))
    std = float(np.std(scaled, ddof=1))
    if not np.isfinite(std) or std <= 0.0 or (abs(mu) > 0.0 and std <= 1e-12 * abs(mu)):
        return 0.0

    sr = (mu / std) * float(np.sqrt(annualisation_factor))
    return sr if np.isfinite(sr) else 0.0


def _safe_sharpe_matrix(
    returns: np.ndarray, annualisation_factor: float = 1.0
) -> np.ndarray:
    """Compute column-wise zero-variance-safe Sharpe ratios for a 2D return matrix."""
    n_cols = returns.shape[1]
    return np.array(
        [
            _safe_sharpe_1d(returns[:, j], annualisation_factor=annualisation_factor)
            for j in range(n_cols)
        ],
        dtype=float,
    )


def _has_sufficient_overlap(returns_matrix: np.ndarray) -> bool:
    """Return True if at least 2 rows contain >= 2 finite strategy observations."""
    finite_mask = np.isfinite(returns_matrix)
    overlapping_rows = int(np.sum(finite_mask.sum(axis=1) >= 2))
    return overlapping_rows >= 2


def _extract_path_returns_series(path_obj: Any) -> pd.Series:
    """Extract a 1D float pd.Series of returns from a skfolio portfolio, mock, or array-like."""
    returns_df = getattr(path_obj, "returns_df", None)
    if isinstance(returns_df, pd.Series):
        return returns_df.astype(float)
    if isinstance(returns_df, pd.DataFrame) and returns_df.shape[1] == 1:
        return returns_df.iloc[:, 0].astype(float)

    if hasattr(path_obj, "returns"):
        raw = path_obj.returns
        if isinstance(raw, pd.Series):
            return raw.astype(float)
        arr = np.asarray(raw, dtype=float)
        obs = getattr(path_obj, "observations", None)
        index = (
            obs
            if isinstance(obs, (pd.Index, np.ndarray, list, tuple))
            and len(obs) == len(arr)
            else None
        )
        return pd.Series(arr, index=index)

    if isinstance(path_obj, pd.Series):
        return path_obj.astype(float)
    return pd.Series(np.asarray(path_obj, dtype=float))


def _is_single_strategy_skfolio_population(population: Any) -> bool:
    """
    Detect whether ``population`` is a single-strategy ``skfolio.Population``
    of recombined CPCV paths rather than multiple competing strategies.
    """
    cls = type(population)
    if cls.__name__ == "Population" and "skfolio" in cls.__module__:
        tags = {getattr(p, "tag", None) for p in population}
        return len(tags) <= 1
    return False


def compute_pbo(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
    max_combinations: int = 100_000,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the Probability of Backtest Overfitting (PBO) following
    Bailey, Borwein, López de Prado, and Zhu (2015).

    Parameters
    ----------
    returns_matrix : np.ndarray
        2D array of shape (T, N) containing aligned returns for N >= 2 candidate
        strategies over T >= 2 observations.
    n_splits : int, default=8
        Number of equal temporal sub-matrices S. Must be >= 2 (adjusted down to
        an even integer <= T when necessary).
    max_combinations : int, default=100_000
        Upper bound on the number of CSCV combinations ``math.comb(S, S // 2)``
        permitted before raising ``ValueError``.

    Returns
    -------
    tuple[float, np.ndarray, np.ndarray, np.ndarray]
        - pbo_estimate: Probability that the in-sample optimal strategy strictly
          underperforms median out-of-sample performance (proportion of relative
          rank percentiles w_bar < 0.5, i.e. lambda_c < 0).
        - rank_distribution: Array of relative out-of-sample rank percentiles w_bar in (0, 1).
        - pbo_matrix: Array of shape (C, N) containing OOS performance metrics for all valid combinations.
        - logits: Array of finite log-odds lambda_c = ln(w_bar / (1 - w_bar)).

    Raises
    ------
    TypeError
        If ``n_splits`` or ``max_combinations`` is a boolean or non-integer.
    ValueError
        If ``returns_matrix`` is not 2D, is empty, has ``N < 2`` or ``T < 2``,
        has ``n_splits < 2``, has ``max_combinations < 1``, exceeds
        ``max_combinations`` CSCV splits, or contains disjoint / non-overlapping
        single-strategy fold observations.
    """
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(
        n_splits, (int, np.integer)
    ):
        raise TypeError(
            f"n_splits must be a non-boolean integer; got {type(n_splits).__name__} ({n_splits!r})."
        )
    if isinstance(max_combinations, (bool, np.bool_)) or not isinstance(
        max_combinations, (int, np.integer)
    ):
        raise TypeError(
            "max_combinations must be a non-boolean integer; "
            f"got {type(max_combinations).__name__} ({max_combinations!r})."
        )
    n_splits_int = int(n_splits)
    max_combinations_int = int(max_combinations)
    if max_combinations_int < 1:
        raise ValueError(
            f"max_combinations must be at least 1; got {max_combinations_int}."
        )

    mat = np.asarray(returns_matrix, dtype=float)
    if mat.ndim != 2:
        raise ValueError(
            f"returns_matrix must be a 2D array of shape (T, N); got {mat.ndim}D."
        )

    T, N = mat.shape
    if T == 0 or N == 0:
        raise ValueError("returns_matrix must not be empty.")
    if N < 2:
        raise ValueError(
            f"compute_pbo requires at least N >= 2 candidate strategies; got N={N}."
        )
    if T < 2:
        raise ValueError(
            f"compute_pbo requires at least T >= 2 observations; got T={T}."
        )
    if n_splits_int < 2:
        raise ValueError(f"n_splits must be at least 2; got {n_splits_int}.")

    if not _has_sufficient_overlap(mat):
        raise ValueError(
            "returns_matrix contains disjoint or non-overlapping strategy observations; "
            "compute_pbo requires an aligned multi-trial (T, N) matrix with overlapping "
            "observations across strategies."
        )

    # S must be even and <= T
    S = min(n_splits_int, T)
    if S % 2 != 0:
        S -= 1
    S = max(S, 2)

    k = S // 2
    n_combos = math.comb(S, k)
    if n_combos > max_combinations_int:
        raise ValueError(
            f"n_splits={n_splits_int} (S={S}, k={k}) generates {n_combos:,} CSCV "
            f"combinations, exceeding max_combinations={max_combinations_int:,}."
        )

    # Split T observations into S contiguous temporal blocks
    indices = np.arange(T)
    blocks = np.array_split(indices, S)

    rank_dist: list[float] = []
    pbo_matrix: list[np.ndarray] = []
    logits: list[float] = []
    eps = 1e-8

    for is_blocks in itertools.combinations(range(S), k):
        is_set = set(is_blocks)
        oos_blocks = [b for b in range(S) if b not in is_set]
        is_idx = np.concatenate([blocks[b] for b in is_blocks])
        oos_idx = np.concatenate([blocks[b] for b in oos_blocks])

        is_ret = mat[is_idx, :]
        oos_ret = mat[oos_idx, :]

        is_perf = _safe_sharpe_matrix(is_ret)
        oos_perf = _safe_sharpe_matrix(oos_ret)

        valid_both = np.isfinite(is_perf) & np.isfinite(oos_perf)
        n_valid = int(np.sum(valid_both))
        if n_valid < 2:
            continue

        valid_indices = np.flatnonzero(valid_both)
        pbo_matrix.append(oos_perf)

        # NaN-safe in-sample optimal strategy selection over finite strategies
        best_pos = int(np.argmax(is_perf[valid_indices]))

        # Rank of IS-optimal strategy out-of-sample (1 = worst, n_valid = best)
        oos_ranks = rankdata(oos_perf[valid_indices], method="average")
        w_bar = float(oos_ranks[best_pos] / (n_valid + 1.0))
        rank_dist.append(w_bar)

        w_bar_clipped = float(np.clip(w_bar, eps, 1.0 - eps))
        logits.append(float(np.log(w_bar_clipped / (1.0 - w_bar_clipped))))

    if not rank_dist:
        raise ValueError(
            "No valid CSCV combinations contained at least 2 overlapping finite "
            "strategies; cannot compute multi-trial PBO."
        )

    rank_dist_arr = np.asarray(rank_dist, dtype=float)
    pbo_estimate = float(np.mean(rank_dist_arr < 0.5))
    return (
        pbo_estimate,
        rank_dist_arr,
        np.asarray(pbo_matrix, dtype=float),
        np.asarray(logits, dtype=float),
    )


def plot_cpcv_paths(
    population: Any,  # skfolio.Population, pd.DataFrame, np.ndarray, or sequence of paths
    benchmark_sharpe: float = 0.0,
    annualisation_factor: float = 252.0,
) -> DiagnosticResult:
    """
    Renders an equity fan chart of CPCV paths and a Sharpe Ratio histogram for PBO.

    Multi-trial CSCV PBO (Bailey et al., 2015) is evaluated only when ``population``
    forms a genuinely aligned multi-trial matrix of ``N >= 2`` competing strategies.
    Single-strategy recombined CPCV populations or disjoint OOS fold paths are
    visualised without artificial zero-padding and without conflating them into
    competing strategies for ``compute_pbo``.

    Parameters
    ----------
    population : skfolio.Population | pd.DataFrame | np.ndarray | Sequence
        Aligned multi-trial return matrix (T, N) or collection of CPCV paths.
    benchmark_sharpe : float, default=0.0
        The target annualised Sharpe Ratio reference threshold plotted on the
        histogram and reported in ``metadata["pct_below_benchmark"]``.
    annualisation_factor : float, default=252.0
        Periods per year used to annualise Sharpe ratios when not pre-computed on
        the path objects.

    Returns
    -------
    DiagnosticResult
        Dual-panel figure with equity paths fan chart and Sharpe distribution.
    """
    # Validate and determine column / path count
    if isinstance(population, pd.DataFrame):
        n_paths = population.shape[1]
        if n_paths == 0 or population.shape[0] == 0:
            raise ValueError("Population is empty. Cannot compute PBO.")
        paths = [population[col] for col in population.columns]
        returns_matrix = population.to_numpy(dtype=float)
        sharpes = _safe_sharpe_matrix(
            returns_matrix, annualisation_factor=annualisation_factor
        )
        cum_paths = [(1.0 + s).cumprod() for s in paths]
        aligned_df = pd.concat(cum_paths, axis=1)
    elif isinstance(population, np.ndarray):
        if population.ndim != 2:
            raise ValueError(
                f"Expected a 2D array of shape (T, N); got {population.ndim}D."
            )
        n_paths = population.shape[1]
        if n_paths == 0 or population.shape[0] == 0:
            raise ValueError("Population is empty. Cannot compute PBO.")
        returns_matrix = np.asarray(population, dtype=float)
        paths = [pd.Series(returns_matrix[:, i]) for i in range(n_paths)]
        sharpes = _safe_sharpe_matrix(
            returns_matrix, annualisation_factor=annualisation_factor
        )
        cum_paths = [(1.0 + s).cumprod() for s in paths]
        aligned_df = pd.concat(cum_paths, axis=1)
    else:
        n_paths = len(population)
        if n_paths == 0:
            raise ValueError("Population is empty. Cannot compute PBO.")
        paths = [_extract_path_returns_series(p) for p in population]
        sharpes = np.array(
            [
                float(p.annualized_sharpe_ratio)
                if hasattr(p, "annualized_sharpe_ratio")
                else _safe_sharpe_1d(
                    s.to_numpy(dtype=float), annualisation_factor=annualisation_factor
                )
                for p, s in zip(population, paths)
            ],
            dtype=float,
        )
        cum_paths = [(1.0 + s).cumprod() for s in paths]
        aligned_df = pd.concat(cum_paths, axis=1)
        returns_df = pd.concat(paths, axis=1)
        returns_matrix = returns_df.to_numpy(dtype=float)

    common_index = aligned_df.index
    path_matrix = aligned_df.to_numpy(dtype=float)

    # Compute equity fan percentiles safely across NaNs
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

    # Top panel: Fan chart (band first, layer below)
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

    # Individual paths plotted faintly without artificial zero-padding
    for i in range(n_paths):
        fig.add_trace(
            go.Scatter(
                x=common_index,
                y=path_matrix[:, i],
                mode="lines",
                line={"color": "rgba(200, 200, 200, 0.15)", "width": 0.8},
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
            line={"color": PALETTE["accent_1"], "width": 2.5},
            name="Median Path",
        ),
        row=1,
        col=1,
    )

    # Bottom panel: Sharpe Histogram
    finite_sharpes = sharpes[np.isfinite(sharpes)]
    fig.add_trace(
        go.Histogram(
            x=finite_sharpes,
            marker_color=PALETTE["accent_2"],
            name="OOS Sharpe",
            nbinsx=30,
        ),
        row=2,
        col=1,
    )

    if finite_sharpes.size > 0:
        median_oos_sharpe = float(np.nanmedian(finite_sharpes))
        pct5_oos_sharpe = float(np.nanpercentile(finite_sharpes, 5))
        pct95_oos_sharpe = float(np.nanpercentile(finite_sharpes, 95))
        pct_below_benchmark = float(np.mean(finite_sharpes < benchmark_sharpe))
    else:
        median_oos_sharpe = float("nan")
        pct5_oos_sharpe = float("nan")
        pct95_oos_sharpe = float("nan")
        pct_below_benchmark = float("nan")

    if np.isfinite(median_oos_sharpe):
        fig.add_vline(
            x=median_oos_sharpe,
            row=2,
            col=1,
            line_dash="dash",
            line_color=PALETTE["accent_1"],
            annotation_text=f"Median={median_oos_sharpe:.2f}",
            annotation_position="top left",
        )

    if np.isfinite(pct5_oos_sharpe):
        fig.add_vline(
            x=pct5_oos_sharpe,
            row=2,
            col=1,
            line_dash="dot",
            line_color=PALETTE["warning"],
            annotation_text=f"5th Pct={pct5_oos_sharpe:.2f}",
            annotation_position="top left",
        )

    # Consistently render benchmark_sharpe reference line across all path counts
    fig.add_vline(
        x=float(benchmark_sharpe),
        row=2,
        col=1,
        line_dash="dashdot",
        line_color=PALETTE["timeout"],
        annotation_text=f"Benchmark={benchmark_sharpe:.2f}",
        annotation_position="top right",
    )

    # Multi-trial combinatorial PBO evaluation (Bailey & López de Prado, 2015)
    # Only run on genuinely aligned multi-trial matrices (not single-strategy CPCV or disjoint folds).
    is_single_strategy = _is_single_strategy_skfolio_population(population)
    pbo_applicable = False
    if (
        not is_single_strategy
        and n_paths >= 2
        and returns_matrix.shape[0] >= 2
        and _has_sufficient_overlap(returns_matrix)
    ):
        try:
            pbo_estimate, rank_dist, pbo_mat, logits = compute_pbo(returns_matrix)
            pbo_applicable = True
        except ValueError:
            pbo_applicable = False

    if not pbo_applicable:
        pbo_estimate = float("nan")
        rank_dist = np.array([], dtype=float)
        pbo_mat = np.empty((0, n_paths), dtype=float)
        logits = np.array([], dtype=float)

    bench_str = (
        f"{pct_below_benchmark:.1%}" if np.isfinite(pct_below_benchmark) else "N/A"
    )
    annotation_text = (
        f"PBO = {pbo_estimate:.1%} | < Benchmark = {bench_str}"
        if pbo_applicable
        else f"PBO = N/A (single-strategy / disjoint) | < Benchmark = {bench_str}"
    )

    fig.add_annotation(
        text=annotation_text,
        xref="paper",
        yref="paper",
        x=0.95,
        y=0.05,
        row=2,
        col=1,
        showarrow=False,
        font={"size": 14, "color": PALETTE["warning"]},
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

    metadata = {
        "pbo_estimate": pbo_estimate,
        "pbo_applicable": pbo_applicable,
        "median_oos_sharpe": median_oos_sharpe,
        "pct5_oos_sharpe": pct5_oos_sharpe,
        "pct95_oos_sharpe": pct95_oos_sharpe,
        "benchmark_sharpe": float(benchmark_sharpe),
        "pct_below_benchmark": pct_below_benchmark,
        "n_paths": n_paths,
        "pbo_matrix": pbo_mat,
        "rank_distribution": rank_dist,
        "pbo_logits": logits,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
