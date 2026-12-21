"""Fixed-Width Window Fractional Differentiation (FFD) and ADF stationarity screening."""

import numpy as np
import pandas as pd

from pyquantflow.core.defaults import (
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
    default_ffd_d_grid,
)


def _adf_test_stat(series: pd.Series, lags: int = 1) -> float:
    """
    Compute the Augmented Dickey-Fuller t-statistic (constant-only model).

    Preserves interior ``NaN`` gaps (never stitching across missing bars via
    ``.dropna()`` prior to differencing) and computes standard errors via
    centred QR factorisation rather than inverting ``X.T @ X``.
    """
    if lags < 0:
        raise ValueError(f"'lags' must be non-negative, got {lags}.")

    y = np.asarray(
        series.values if isinstance(series, pd.Series) else series, dtype=np.float64
    )
    if len(y) < lags + 2:
        return np.nan

    dy = np.diff(y)
    if lags == 0:
        Y_raw = dy
        X_raw = np.column_stack([y[:-1], np.ones(len(Y_raw), dtype=np.float64)])
    else:
        Y_raw = dy[lags:]
        lagged_diffs = [dy[lags - 1 - i : len(dy) - 1 - i] for i in range(lags)]
        # Preserve exact level-lag slice y[lags:-1] for Delta y_t = gamma * y_{t-1} + c + ...
        X_raw = np.column_stack(
            [y[lags:-1], np.ones(len(Y_raw), dtype=np.float64)] + lagged_diffs
        )

    valid_rows = np.isfinite(Y_raw) & np.all(np.isfinite(X_raw), axis=1)
    Y = Y_raw[valid_rows]
    X = X_raw[valid_rows]

    n, k = X.shape
    dof = n - k
    if dof <= 0:
        return np.nan

    # Centre non-constant regressors so large constant price offsets do not
    # degrade condition number (leaves slope estimate, residuals, and SE invariant).
    X_work = X.copy()
    X_work[:, 0] -= np.mean(X_work[:, 0])
    if k > 2:
        X_work[:, 2:] -= np.mean(X_work[:, 2:], axis=0)

    if np.linalg.matrix_rank(X_work) < k:
        return np.nan

    try:
        beta, _residuals, rank, _s = np.linalg.lstsq(X_work, Y, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan

    if rank < k:
        return np.nan

    resid = Y - X_work @ beta
    sse = float(np.dot(resid, resid))
    mse = sse / dof

    try:
        _, R = np.linalg.qr(X_work, mode="reduced")
        R_inv = np.linalg.solve(R, np.eye(k, dtype=np.float64))
        var_gamma = mse * float(np.dot(R_inv[0], R_inv[0]))
    except np.linalg.LinAlgError:
        return np.nan

    if var_gamma <= 0.0 or not np.isfinite(var_gamma):
        return np.nan

    se_gamma = np.sqrt(var_gamma)
    return float(beta[0] / se_gamma)


def _adf_p_value(t_stat: float) -> float:
    """
    Approximate the MacKinnon p-value for the ADF test (constant-only model)
    from the t-statistic.

    Uses continuous piecewise interpolation across critical values and a smooth
    exponential left tail below the 1% critical value (``-3.43``) so strict
    significance thresholds (``significance_level < 0.01``) are honoured.
    """
    if np.isnan(t_stat):
        return 1.0

    cv_1_pct = -3.43
    cv_5_pct = -2.86
    cv_10_pct = -2.57
    cv_50_pct = -1.53
    cv_90_pct = -0.44
    cv_99_pct = 0.60
    cv_max = 2.50

    if t_stat < cv_1_pct:
        # Smooth asymptotic left tail anchored at p(-3.43) = 0.01 and p(-4.00) ≈ 0.001
        decay_rate = np.log(10.0) / 0.57
        return float(0.01 * np.exp(decay_rate * (t_stat - cv_1_pct)))
    elif t_stat == cv_1_pct:
        return 0.01
    elif t_stat <= cv_5_pct:
        return 0.01 + 0.04 * (t_stat - cv_1_pct) / (cv_5_pct - cv_1_pct)
    elif t_stat <= cv_10_pct:
        return 0.05 + 0.05 * (t_stat - cv_5_pct) / (cv_10_pct - cv_5_pct)
    elif t_stat <= cv_50_pct:
        return 0.10 + 0.40 * (t_stat - cv_10_pct) / (cv_50_pct - cv_10_pct)
    elif t_stat <= cv_90_pct:
        return 0.50 + 0.40 * (t_stat - cv_50_pct) / (cv_90_pct - cv_50_pct)
    elif t_stat <= cv_99_pct:
        return 0.90 + 0.09 * (t_stat - cv_90_pct) / (cv_99_pct - cv_90_pct)
    elif t_stat <= cv_max:
        return 0.99 + 0.01 * (t_stat - cv_99_pct) / (cv_max - cv_99_pct)
    else:
        return 1.0


def adf_screened_ffd(
    series: np.ndarray | pd.Series,
    d: float | None = None,
    thres: float = DEFAULT_FFD_THRES,
    significance_level: float = DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    d_grid: np.ndarray | None = None,
) -> tuple[pd.Series, float]:
    """
    ADF-screened Fixed-Width Window Fractional Differentiation.

    Operates in two modes:
        1. **Explicit mode** (``d`` is not None): applies ``frac_diff_ffd`` directly
           using the given differencing order. No ADF screening is performed.
        2. **Screening mode** (``d`` is None): iterates through ``d_grid`` to find
           the minimum ``d*`` that achieves stationarity (``ADF p <= significance_level``),
           preserving as much price memory as possible. Falls back to ``d=1.0`` if
           no value in the grid achieves stationarity.

    Parameters
    ----------
    series : np.ndarray or pd.Series
        Input time series (e.g. raw prices or log prices).
    d : float or None, default None
        If provided, applies FFD with this fixed order (explicit mode).
        If None, runs the ADF screening loop (screening mode).
    thres : float, default DEFAULT_FFD_THRES (1e-4)
        Weight cutoff threshold for FFD kernel truncation.
    significance_level : float, default DEFAULT_FFD_SIGNIFICANCE_LEVEL (0.05)
        Maximum ADF p-value to accept stationarity during screening.
    d_grid : Optional[np.ndarray], default None
        Grid of candidate differencing orders to evaluate during screening.
        Defaults to ``default_ffd_d_grid()`` (``0.0, 0.05, ..., 1.0``) if None.

    Returns
    -------
    tuple[pd.Series, float]
        A tuple of ``(differenced_series, d_used)`` where ``d_used`` is the
        differencing order that was applied.
    """
    if not np.isfinite(significance_level) or not (0.0 < significance_level <= 1.0):
        raise ValueError(
            f"'significance_level' must be in (0, 1], got {significance_level}."
        )
    if d_grid is None:
        d_grid = default_ffd_d_grid()

    if isinstance(series, np.ndarray):
        series = pd.Series(series)

    if d is not None:
        result = frac_diff_ffd(series, d=d, thres=thres)
        return result, float(d)

    optimal_d = 1.0
    result = None

    for d_candidate in d_grid:
        diff_series = frac_diff_ffd(series, d=float(d_candidate), thres=thres)

        t_stat = _adf_test_stat(diff_series)
        p_value = _adf_p_value(t_stat)

        if p_value <= significance_level:
            optimal_d = float(d_candidate)
            result = diff_series
            break

    if result is None:
        result = frac_diff_ffd(series, d=optimal_d, thres=thres)

    return result, optimal_d


def frac_diff_ffd(
    series: pd.Series,
    d: float,
    thres: float = DEFAULT_FFD_THRES,
) -> pd.Series:
    """
    Apply Fixed-Width Window Fractional Differentiation (FFD).

    Parameters
    ----------
    series : pd.Series
        Time series of prices (or log prices).
    d : float
        Non-negative differencing order (e.g. ``0.4``).
    thres : float, default DEFAULT_FFD_THRES (1e-4)
        Strictly positive weight cutoff threshold for kernel truncation.

    Returns
    -------
    pd.Series
        Fractionally differentiated series aligned to ``series.index``.
    """
    if not np.isfinite(d) or d < 0.0:
        raise ValueError(
            f"Differencing order 'd' must be finite and non-negative, got {d}."
        )
    if not np.isfinite(thres) or thres <= 0.0:
        raise ValueError(
            f"Weight cutoff threshold 'thres' must be finite and strictly positive, got {thres}."
        )

    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    if len(series) == 0:
        return pd.Series(dtype=np.float64, index=series.index, name=f"frac_diff_{d}")

    arr = np.asarray(series.values, dtype=np.float64)

    # Calculate binomial weights truncated at |w_k| < thres.
    # Bound kernel growth by len(arr) + 1: once len(weights) - 1 >= len(arr),
    # every output bar falls inside the cold-start cutoff and is guaranteed NaN.
    w = [1.0]
    k = 1
    max_weights = len(arr) + 1
    while len(w) < max_weights:
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    if len(w) > len(arr):
        return pd.Series(
            np.full(len(arr), np.nan, dtype=np.float64),
            index=series.index,
            name=f"frac_diff_{d}",
        )
    weights = np.array(w, dtype=np.float64)

    res = np.convolve(arr, weights, mode="full")
    result = res[: len(arr)].astype(np.float64, copy=False)

    cutoff_idx = min(len(result), len(weights) - 1)
    result[:cutoff_idx] = np.nan

    return pd.Series(result, index=series.index, name=f"frac_diff_{d}")
