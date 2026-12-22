"""JAX-accelerated Supremum Augmented Dickey-Fuller (SADF) bubble detector."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


def _get_y_x(
    series: pd.Series, model: str, lags: int | list, add_const: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare the ``X`` and ``y`` design matrices for SADF estimation.

    Preserves interior ``NaN`` gap semantics (never stitching across missing bars
    before computing differences or lags), honours ``add_const`` across all models,
    and validates strict positivity before logarithmic transformations.
    """
    series_df = pd.DataFrame(series)
    series_diff = series_df.diff()
    x = _lag_df(series_diff, lags)
    x["y_lagged"] = series_df.shift(1)
    y = series_diff.copy()

    # Drop any row with missing or non-finite response, lagged level, or lagged
    # differences without stitching across interior gaps.
    valid_mask = np.isfinite(y.to_numpy(dtype=np.float64)).all(axis=1) & np.isfinite(
        x.to_numpy(dtype=np.float64)
    ).all(axis=1)
    x = x.loc[valid_mask].copy()
    y = y.loc[valid_mask].copy()

    if add_const:
        x["const"] = 1.0

    n_samples = x.shape[0]
    trend = np.arange(1, n_samples + 1, dtype=np.float64) / max(n_samples, 1)

    if model == "no_trend":
        beta_column = "y_lagged"
    elif model == "linear":
        x["trend"] = trend
        beta_column = "y_lagged"
    elif model == "quadratic":
        x["trend"] = trend
        x["quad_trend"] = trend**2
        beta_column = "y_lagged"
    elif model == "sm_poly_1":
        y = series_df.loc[y.index].copy()
        x = pd.DataFrame(index=y.index)
        if add_const:
            x["const"] = 1.0
        x["trend"] = trend
        x["quad_trend"] = trend**2
        beta_column = "quad_trend"
    elif model in ("sm_poly_2", "sm_exp", "sm_power"):
        raw_y = series_df.loc[y.index]
        if (raw_y.to_numpy(dtype=np.float64) <= 0.0).any():
            raise ValueError(
                f"Model '{model}' requires strictly positive series values for logarithmic transformation."
            )
        y = np.log(raw_y)
        x = pd.DataFrame(index=y.index)
        if add_const:
            x["const"] = 1.0
        if model == "sm_poly_2":
            x["trend"] = trend
            x["quad_trend"] = trend**2
            beta_column = "quad_trend"
        elif model == "sm_exp":
            x["trend"] = trend
            beta_column = "trend"
        else:  # sm_power
            # Preserve verified sound t_vec starting at 1 (non-zero log_trend)
            t_vec = np.arange(1, n_samples + 1, dtype=np.float64)
            x["log_trend"] = np.log(t_vec)
            beta_column = "log_trend"
    else:
        raise ValueError(f"Unknown model: {model}")

    # Move beta_column to index 0 so the JAX kernel selects the target coefficient
    columns = list(x.columns)
    if beta_column in columns:
        columns.insert(0, columns.pop(columns.index(beta_column)))
    x = x[columns]

    return x, y


def _lag_df(df: pd.DataFrame, lags: int | list[int]) -> pd.DataFrame:
    """Apply lags to a DataFrame without dropping intermediate NaNs."""
    if isinstance(lags, int):
        if lags < 0:
            raise ValueError(f"'lags' must be non-negative, got {lags}.")
        lags = list(range(1, lags + 1))
    else:
        lags = [int(lag) for lag in lags]
        if any(lag < 1 for lag in lags):
            raise ValueError(
                f"Explicit lag orders must be strictly positive (>= 1), got {lags}."
            )

    lagged_dfs = []
    for lag in lags:
        temp_df = df.shift(lag).copy(deep=True)
        temp_df.columns = [f"{col}_{lag}" for col in temp_df.columns]
        lagged_dfs.append(temp_df)

    if not lagged_dfs:
        return pd.DataFrame(index=df.index)

    return pd.concat(lagged_dfs, axis=1)


@jax.jit
def _solve_ols_moment_stats(
    xx_window: jnp.ndarray,
    xy_window: jnp.ndarray,
    yy_window: jnp.ndarray,
    n_obs: int,
    yy_cum_scale: float | jnp.ndarray = 0.0,
) -> float:
    """
    Solve OLS from precomputed moment matrices ``(X'X, X'y, y'y)`` via causal
    diagonal equilibration and a single Cholesky factorisation, returning the
    t-statistic for the first coefficient (index 0).

    Returns ``NaN`` whenever degrees of freedom ``n_obs - k <= 0``, input
    moments are non-finite, ``X'X`` is singular or ill-conditioned, or the
    estimated residual energy / standard error is degenerate or non-finite.
    """
    k = xx_window.shape[0]
    yy_val = jnp.asarray(yy_window, dtype=xx_window.dtype).reshape(())
    yy_ref = jnp.asarray(yy_cum_scale, dtype=xx_window.dtype).reshape(())
    inputs_finite = (
        jnp.all(jnp.isfinite(xx_window))
        & jnp.all(jnp.isfinite(xy_window))
        & jnp.isfinite(yy_val)
        & jnp.isfinite(yy_ref)
    )

    # Causal diagonal equilibration: normalise X'X to unit diagonal using only
    # the current window's moments so conditioning checks are scale-invariant
    # and require no full-series lookahead scaling.
    diag_xx = jnp.diag(xx_window)
    diag_valid = jnp.all(jnp.isfinite(diag_xx)) & jnp.all(diag_xx > 1e-300)
    safe_diag = jnp.where(diag_valid, diag_xx, 1.0)
    inv_d = 1.0 / jnp.sqrt(safe_diag)

    xx_scaled = (inv_d[:, None] * xx_window) * inv_d[None, :]
    xy_scaled = inv_d[:, None] * xy_window

    c_factor, lower = jax.scipy.linalg.cho_factor(xx_scaled, lower=True)
    l_factor = jnp.tril(c_factor)
    chol_diag = jnp.diag(c_factor)
    max_diag = jnp.max(chol_diag)
    l_fro_norm = jnp.sqrt(jnp.maximum(jnp.trace(xx_scaled), 0.0))
    chol_valid = (
        inputs_finite
        & diag_valid
        & jnp.all(jnp.isfinite(l_factor))
        & jnp.isfinite(max_diag)
        & jnp.isfinite(l_fro_norm)
        & (max_diag > 0.0)
        & (l_fro_norm > 0.0)
        & jnp.all(chol_diag > 1e-6 * l_fro_norm)
    )

    # Solve (D^-1 X'X D^-1) beta_scaled = D^-1 X'y and (D^-1 X'X D^-1) v = e_0
    # from the single Cholesky factor. Because beta_scaled[0] = d_0 * beta[0]
    # and (xx_scaled^-1)[0, 0] = d_0^2 * (X'X^-1)[0, 0], d_0 cancels identically
    # in the t-statistic beta[0] / SE(beta[0]).
    e_0 = jnp.zeros((k, 1), dtype=xx_window.dtype).at[0, 0].set(1.0)
    rhs = jnp.concatenate([xy_scaled, e_0], axis=1)
    sol = jax.scipy.linalg.cho_solve((c_factor, lower), rhs)
    beta = sol[:, :1]
    xx_inv_00 = sol[0, 1]

    term_1 = yy_val
    term_2 = 2.0 * (beta.T @ xy_scaled)[0, 0]
    term_3 = (beta.T @ (xx_scaled @ beta))[0, 0]
    sse = jnp.maximum(term_1 - term_2 + term_3, 0.0)
    energy_scale = jnp.maximum(yy_val, jnp.maximum(yy_ref, 0.0))

    dof = n_obs - k
    valid_dof = dof > 0
    safe_dof = jnp.where(valid_dof, dof, 1.0)
    mse = sse / safe_dof

    beta_var_00 = mse * jnp.maximum(xx_inv_00, 0.0)
    b_mean = beta[0, 0]
    b_std = jnp.sqrt(beta_var_00)
    t_raw = b_mean / b_std

    valid_result = (
        valid_dof
        & chol_valid
        & jnp.all(jnp.isfinite(beta))
        & jnp.isfinite(xx_inv_00)
        & (xx_inv_00 > 0.0)
        & (yy_val > 0.0)
        & jnp.isfinite(sse)
        & (sse > 1e-11 * energy_scale)
        & jnp.isfinite(b_mean)
        & jnp.isfinite(b_std)
        & (b_std > 0.0)
        & jnp.isfinite(t_raw)
    )
    t_stat = jnp.where(valid_result, t_raw, jnp.nan)
    return t_stat


@functools.partial(
    jax.jit,
    static_argnames=["min_length", "phi", "use_abs_penalty", "max_window"],
)
def _run_sadf_kernel(
    X: jnp.ndarray,
    y: jnp.ndarray,
    min_length: int,
    phi: float,
    use_abs_penalty: bool,
    max_window: int | None = None,
) -> jnp.ndarray:
    """
    Core JAX kernel for SADF using prefix-sum cumulative moments.

    When ``max_window`` is specified, expanding lookback start indices at bar
    ``t`` are capped to ``[max(0, t - max_window + 1), t]``, yielding
    ``O(N * max_window)`` work per call instead of ``O(N^2)``.
    """
    if max_window is not None:
        if isinstance(max_window, (bool, np.bool_)) or not isinstance(
            max_window, (int, np.integer)
        ):
            raise TypeError(
                f"'max_window' must be a positive integer or None, got {max_window!r}."
            )
        max_window = int(max_window)
        if max_window <= 0:
            raise ValueError(f"'max_window' must be positive, got {max_window}.")
        if max_window < min_length:
            raise ValueError(
                f"'max_window' ({max_window}) must be >= 'min_length' ({min_length})."
            )

    n_samples, n_features = X.shape

    xx_moments = jax.vmap(lambda x_row: jnp.outer(x_row, x_row))(X)
    xy_moments = jax.vmap(lambda x_row, y_row: jnp.outer(x_row, y_row))(X, y)
    yy_moments = y.reshape(-1, 1, 1) ** 2

    xx_cum = jnp.concatenate(
        [
            jnp.zeros((1, n_features, n_features), dtype=xx_moments.dtype),
            jnp.cumsum(xx_moments, axis=0),
        ],
        axis=0,
    )
    xy_cum = jnp.concatenate(
        [
            jnp.zeros((1, n_features, 1), dtype=xy_moments.dtype),
            jnp.cumsum(xy_moments, axis=0),
        ],
        axis=0,
    )
    yy_cum = jnp.concatenate(
        [
            jnp.zeros((1, 1, 1), dtype=yy_moments.dtype),
            jnp.cumsum(yy_moments, axis=0),
        ],
        axis=0,
    )

    use_bounded_window = max_window is not None and max_window < n_samples
    if use_bounded_window:
        window_offsets = jnp.arange(max_window)
    else:
        all_starts = jnp.arange(n_samples)

    def scan_body(carry, t):
        end_idx_cum = t + 1
        if use_bounded_window:
            raw_starts = (t + 1) - max_window + window_offsets
            starts = jnp.clip(raw_starts, 0, n_samples)
        else:
            raw_starts = all_starts
            starts = all_starts

        xx_windows = xx_cum[end_idx_cum] - xx_cum[starts]
        xy_windows = xy_cum[end_idx_cum] - xy_cum[starts]
        yy_windows = yy_cum[end_idx_cum] - yy_cum[starts]

        lengths = (t + 1) - starts

        yy_cum_end = yy_cum[end_idx_cum, 0, 0]
        t_stats = jax.vmap(_solve_ols_moment_stats, in_axes=(0, 0, 0, 0, None))(
            xx_windows, xy_windows, yy_windows, lengths, yy_cum_end
        )

        valid_mask = (
            (raw_starts >= 0)
            & (raw_starts <= t)
            & (lengths >= min_length)
            & (lengths > 0)
        )
        stats_processed = jnp.where(use_abs_penalty, jnp.abs(t_stats), t_stats)

        if phi > 0.0:
            penalty = jnp.maximum(lengths, 1) ** phi
            stats_processed = stats_processed / penalty

        stats_masked = jnp.where(
            valid_mask & ~jnp.isnan(stats_processed), stats_processed, -jnp.inf
        )

        bsadf_t = jnp.max(stats_masked)
        bsadf_t = jnp.where(jnp.isneginf(bsadf_t), jnp.nan, bsadf_t)

        return carry, bsadf_t

    time_indices = jnp.arange(n_samples)
    _, sadf_series_values = jax.lax.scan(scan_body, None, time_indices)

    return sadf_series_values


def get_sadf_jax(
    series: pd.Series,
    model: str,
    lags: int | list,
    min_length: int,
    add_const: bool = True,
    phi: float = 0,
    verbose: bool = True,  # Kept for API compatibility; unused in JAX
    max_window: int | None = None,
) -> pd.Series:
    """
    JAX-accelerated Supremum Augmented Dickey-Fuller (SADF) estimator.

    Parameters
    ----------
    series : pd.Series
        Input series for which SADF statistics are generated.
    model : str
        One of ``'no_trend'``, ``'linear'``, ``'quadratic'``, ``'sm_poly_1'``,
        ``'sm_poly_2'``, ``'sm_exp'``, ``'sm_power'``.
    lags : int or list
        Number of lags or explicit list of lag orders.
    min_length : int
        Minimum number of observations required for estimation (must exceed
        the number of regressors ``k``).
    add_const : bool, default True
        Whether to include an intercept term.
    phi : float, default 0
        Penalty exponent for sub-martingale test sample lengths, in ``[0, 1]``.
    verbose : bool, default True
        Kept for API compatibility.
    max_window : int or None, default None
        Optional maximum lookback window length. When set, expanding lookback
        start indices for bar ``t`` are capped to ``[t - max_window + 1, t]``
        for linear ``O(N * max_window)`` scaling. ``None`` preserves full
        expanding-window behaviour.

    Returns
    -------
    pd.Series
        SADF statistics aligned to the valid end timestamps, or an all-``NaN``
        Series aligned to ``series.index`` when insufficient observations exist.
    """
    _ = verbose

    if isinstance(min_length, (bool, np.bool_)) or not isinstance(
        min_length, (int, np.integer)
    ):
        raise TypeError(f"'min_length' must be a positive integer, got {min_length!r}.")
    min_length = int(min_length)
    if min_length <= 0:
        raise ValueError(f"'min_length' must be positive, got {min_length}.")
    if max_window is not None:
        if isinstance(max_window, (bool, np.bool_)) or not isinstance(
            max_window, (int, np.integer)
        ):
            raise TypeError(
                f"'max_window' must be a positive integer or None, got {max_window!r}."
            )
        max_window = int(max_window)
        if max_window <= 0:
            raise ValueError(f"'max_window' must be positive, got {max_window}.")
        if max_window < min_length:
            raise ValueError(
                f"'max_window' ({max_window}) must be >= 'min_length' ({min_length})."
            )
    if not np.isfinite(phi) or phi < 0.0:
        raise ValueError(f"'phi' must be finite and non-negative, got {phi}.")

    X_df, y_df = _get_y_x(series, model, lags, add_const)
    n_regressors = X_df.shape[1]

    if min_length <= n_regressors:
        raise ValueError(
            f"'min_length' ({min_length}) must be strictly greater than the number of "
            f"regressors ({n_regressors}) to preserve positive degrees of freedom."
        )

    if len(X_df) < min_length:
        return pd.Series(np.nan, index=series.index, dtype=np.float64)

    X_np = X_df.to_numpy(dtype=np.float64, copy=True)
    y_np = y_df.to_numpy(dtype=np.float64, copy=True).reshape(-1, 1)
    has_const = "const" in X_df.columns
    use_abs_penalty = model.startswith("sm")

    # Apply strictly causal bar-0 offset removal when an intercept is present to
    # avoid DC-offset cancellation in prefix sums without any future lookahead.
    if has_const:
        for j, col_name in enumerate(X_df.columns):
            if col_name != "const":
                X_np[:, j] -= X_np[0, j]
        # Level-based sub-martingale models have non-zero baseline levels in y;
        # differenced ADF models already have zero-centred returns (and exact 0.0
        # on halted bars), so y is left unshifted for them.
        if use_abs_penalty:
            y_np -= y_np[0, 0]

    # Run JAX kernel inside a local float64 context (no global x64 mutation)
    with jax.enable_x64():
        X_jax = jnp.array(X_np, dtype=jnp.float64)
        y_jax = jnp.array(y_np, dtype=jnp.float64)
        sadf_values = _run_sadf_kernel(
            X_jax,
            y_jax,
            min_length=min_length,
            phi=phi,
            use_abs_penalty=use_abs_penalty,
            max_window=max_window,
        )
        sadf_np = np.array(sadf_values, dtype=np.float64)

    sadf_series = pd.Series(sadf_np, index=y_df.index)
    # First valid window of length == min_length terminates at index min_length - 1
    return sadf_series.iloc[min_length - 1 :]
