"""JAX-accelerated OLS Trend Scanning labelling."""

from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

_DEFAULT_TREND_WINDOWS: tuple[int, ...] = (5, 10, 20, 40, 80, 120)


@partial(jax.jit, static_argnames=["window"])
def _rolling_ols_t_stat_opt(prices, window):
    """
    Highly optimised rolling OLS t-statistic calculation using direct residual
    sums (preventing catastrophic cancellation) and an explicit analytical
    boundary policy for degenerate/noiseless windows.
    """
    n = prices.shape[0]
    num_windows = n - window + 1

    # Precompute analytical constants for X = [0, 1, ..., window-1]
    x = jnp.arange(window, dtype=jnp.float64)
    x_mean = (window - 1) / 2.0
    ss_xx = (window * (window**2 - 1)) / 12.0
    x_dev = x - x_mean

    def scan_window(start_idx):
        y = jax.lax.dynamic_slice_in_dim(prices, start_idx, window)
        y_mean = jnp.mean(y)
        y_dev = y - y_mean

        # Direct residual sum avoids catastrophic cancellation of ss_yy - beta1^2 * ss_xx
        ss_yy = jnp.sum(y_dev**2)
        beta1 = jnp.sum(x_dev * y_dev) / ss_xx
        resid = y_dev - beta1 * x_dev
        ssr = jnp.sum(resid**2)

        # Explicit analytical boundary policy (scale-invariant):
        # - NaN window -> NaN
        # - Constant flatline (ss_yy == 0) -> 0.0
        # - Noiseless linear ramp (ssr <= 1e-24 * ss_yy) -> sign(beta1) * inf
        # - Standard noisy window -> beta1 / (sqrt(ssr / (window - 2)) / sqrt(ss_xx))
        is_nan = jnp.isnan(ss_yy) | jnp.isnan(beta1) | jnp.isnan(ssr)
        is_flat = ss_yy <= 0.0
        is_noiseless = (~is_flat) & (ssr <= 1e-24 * ss_yy)

        safe_ssr = jnp.where(is_flat | is_noiseless | is_nan, 1.0, ssr)
        sigma = jnp.sqrt(safe_ssr / (window - 2))
        slope_se = sigma / jnp.sqrt(ss_xx)
        t_regular = beta1 / slope_se

        t_ramp = jnp.where(beta1 > 0.0, jnp.inf, jnp.where(beta1 < 0.0, -jnp.inf, 0.0))
        return jnp.where(
            is_nan,
            jnp.nan,
            jnp.where(is_flat, 0.0, jnp.where(is_noiseless, t_ramp, t_regular)),
        )

    t_stats = jax.vmap(scan_window)(jnp.arange(num_windows))
    return t_stats


def trend_scanning(
    series: pd.Series,
    windows: Sequence[int] | int | None = None,
) -> pd.DataFrame:
    """
    Optimised, memory-safe Trend Scanning labelling via JAX.

    For each bar ``i``, computes the OLS slope t-statistic over all valid
    look-forward windows ``w in windows`` (``i + w <= n``) and selects the
    t-statistic with maximum absolute magnitude. To prevent lookahead leakage
    in purged cross-validation, ``t1[i]`` records the true maximum inspected
    window horizon ``i + max(W_i) - 1`` rather than only the winning window.

    Parameters
    ----------
    series : pd.Series
        Price series indexed by timestamp.
    windows : Sequence[int] or int, optional
        Look-forward window lengths (each must be an integer ``>= 3``).
        Defaults to ``(5, 10, 20, 40, 80, 120)``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``['t_value', 't1']`` aligned to ``series.index``.
    """
    n = len(series)

    if windows is None:
        win_list = list(_DEFAULT_TREND_WINDOWS)
    elif isinstance(windows, (int, np.integer)):
        win_list = [int(windows)]
    else:
        win_list = [int(w) for w in windows]

    if len(win_list) == 0:
        raise ValueError("windows must contain at least one window length >= 3.")
    if any(w <= 2 for w in win_list):
        raise ValueError(
            f"All trend scanning windows must be >= 3 for OLS degrees of freedom; got {win_list}."
        )

    with jax.enable_x64():
        arr = jnp.array(series.to_numpy(dtype=np.float64), dtype=jnp.float64)
        t_stats_collection = []

        for w in win_list:
            if w > n:
                t_stats_collection.append(jnp.full(n, jnp.nan, dtype=jnp.float64))
                continue

            t_vals = _rolling_ols_t_stat_opt(arr, w)
            padded = jnp.pad(t_vals, (0, n - t_vals.shape[0]), constant_values=jnp.nan)
            t_stats_collection.append(padded)

        all_t = np.array(jnp.stack(t_stats_collection, axis=1), dtype=np.float64)

    abs_t = np.abs(all_t)
    valid_rows = ~np.isnan(abs_t).all(axis=1)
    final_values = np.full(n, np.nan, dtype=np.float64)
    t1_times = pd.Series(pd.NaT, index=series.index, dtype=series.index.dtype)

    if np.any(valid_rows):
        valid_abs = abs_t[valid_rows]
        valid_raw = all_t[valid_rows]

        best_window_idx = np.nanargmax(valid_abs, axis=1)
        row_indices = np.arange(len(best_window_idx))
        final_values[valid_rows] = valid_raw[row_indices, best_window_idx]

        # Record true max-window purge horizon across all inspected valid windows
        windows_arr = np.asarray(win_list, dtype=int)
        inspected_max_w = np.max(
            np.where(~np.isnan(valid_abs), windows_arr[None, :], 0), axis=1
        )
        full_row_indices = np.where(valid_rows)[0]
        end_indices = np.clip(full_row_indices + inspected_max_w - 1, 0, n - 1)
        t1_times.iloc[valid_rows] = series.index[end_indices]

    return pd.DataFrame({"t_value": final_values, "t1": t1_times}, index=series.index)
