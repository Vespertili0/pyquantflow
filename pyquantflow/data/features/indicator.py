"""TA-Lib-style technical, volatility, and orthogonal alpha indicator functions."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from pyquantflow.core.defaults import (
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
)
from pyquantflow.core.panel import apply_by_ticker


def _ichimoku_single(
    high_s: pd.Series,
    low_s: pd.Series,
    tenkan_period: int,
    kijun_period: int,
    senkou_b_period: int,
    displacement: int,
) -> pd.DataFrame:
    """Compute Ichimoku Cloud components for a single-asset Series pair."""
    tenkan_high = high_s.rolling(window=tenkan_period).max()
    tenkan_low = low_s.rolling(window=tenkan_period).min()
    tenkan_sen = (tenkan_high + tenkan_low) / 2.0

    kijun_high = high_s.rolling(window=kijun_period).max()
    kijun_low = low_s.rolling(window=kijun_period).min()
    kijun_sen = (kijun_high + kijun_low) / 2.0

    span_a = (tenkan_sen + kijun_sen) / 2.0

    span_b_high = high_s.rolling(window=senkou_b_period).max()
    span_b_low = low_s.rolling(window=senkou_b_period).min()
    span_b = (span_b_high + span_b_low) / 2.0

    span_a_shifted = span_a.shift(displacement)
    span_b_shifted = span_b.shift(displacement)

    return pd.DataFrame(
        {
            "tenkan_sen": tenkan_sen.to_numpy(dtype=np.float64),
            "kijun_sen": kijun_sen.to_numpy(dtype=np.float64),
            "span_a": span_a.to_numpy(dtype=np.float64),
            "span_b": span_b.to_numpy(dtype=np.float64),
            "span_a_shifted": span_a_shifted.to_numpy(dtype=np.float64),
            "span_b_shifted": span_b_shifted.to_numpy(dtype=np.float64),
        },
        index=high_s.index,
    )


def ICHIMOKU(
    high: np.ndarray | pd.Series,
    low: np.ndarray | pd.Series,
    close: np.ndarray | pd.Series | None = None,
    tenkan_period: int = 9,
    kijun_period: int = 26,
    senkou_b_period: int = 52,
    displacement: int = 26,
) -> tuple:
    """
    Compute Ichimoku Cloud elements in a TA-Lib style.

    Enforces exact index alignment for ``pd.Series`` inputs and isolates tickers
    via ``apply_by_ticker`` on ``MultiIndex`` panels so rolling windows and
    displacements never bleed across assets.

    Parameters
    ----------
    high : np.ndarray or pd.Series
        High price series.
    low : np.ndarray or pd.Series
        Low price series matching ``high``.
    close : np.ndarray or pd.Series or None, default None
        Optional close series retained for TA-Lib signature compatibility.
    tenkan_period : int, default 9
        Rolling window for Tenkan-sen (conversion line).
    kijun_period : int, default 26
        Rolling window for Kijun-sen (base line).
    senkou_b_period : int, default 52
        Rolling window for Senkou Span B.
    displacement : int, default 26
        Causal shift applied to live-aligned spans (must be non-negative).

    Returns
    -------
    tuple
        ``(tenkan_sen, kijun_sen, span_a, span_b, span_a_shifted, span_b_shifted, None)``
    """
    _ = close
    for name, val in (
        ("tenkan_period", tenkan_period),
        ("kijun_period", kijun_period),
        ("senkou_b_period", senkou_b_period),
    ):
        if val < 1:
            raise ValueError(f"'{name}' must be at least 1, got {val}.")
    if displacement < 0:
        raise ValueError(
            f"'displacement' must be non-negative to prevent lookahead leakage, got {displacement}."
        )

    if isinstance(high, pd.Series) and isinstance(low, pd.Series):
        if not high.index.equals(low.index):
            raise ValueError(
                "Input 'high' and 'low' Series must have identical indices."
            )
        if isinstance(high.index, pd.MultiIndex):
            if len(high) == 0:
                empty = np.empty(0, dtype=np.float64)
                return (
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    None,
                )
            panel = pd.DataFrame({"high": high, "low": low}, index=high.index)
            res_df = apply_by_ticker(
                panel,
                lambda sub: _ichimoku_single(
                    sub["high"],
                    sub["low"],
                    tenkan_period=tenkan_period,
                    kijun_period=kijun_period,
                    senkou_b_period=senkou_b_period,
                    displacement=displacement,
                ),
            ).reindex(high.index)
            return (
                res_df["tenkan_sen"].to_numpy(dtype=np.float64, copy=True),
                res_df["kijun_sen"].to_numpy(dtype=np.float64, copy=True),
                res_df["span_a"].to_numpy(dtype=np.float64, copy=True),
                res_df["span_b"].to_numpy(dtype=np.float64, copy=True),
                res_df["span_a_shifted"].to_numpy(dtype=np.float64, copy=True),
                res_df["span_b_shifted"].to_numpy(dtype=np.float64, copy=True),
                None,
            )
        res_df = _ichimoku_single(
            high,
            low,
            tenkan_period=tenkan_period,
            kijun_period=kijun_period,
            senkou_b_period=senkou_b_period,
            displacement=displacement,
        )
    else:
        if len(high) != len(low):
            raise ValueError("Input 'high' and 'low' arrays must have the same length.")
        high_s = pd.Series(np.asarray(high, dtype=np.float64))
        low_s = pd.Series(np.asarray(low, dtype=np.float64))
        res_df = _ichimoku_single(
            high_s,
            low_s,
            tenkan_period=tenkan_period,
            kijun_period=kijun_period,
            senkou_b_period=senkou_b_period,
            displacement=displacement,
        )

    return (
        res_df["tenkan_sen"].to_numpy(dtype=np.float64, copy=True),
        res_df["kijun_sen"].to_numpy(dtype=np.float64, copy=True),
        res_df["span_a"].to_numpy(dtype=np.float64, copy=True),
        res_df["span_b"].to_numpy(dtype=np.float64, copy=True),
        res_df["span_a_shifted"].to_numpy(dtype=np.float64, copy=True),
        res_df["span_b_shifted"].to_numpy(dtype=np.float64, copy=True),
        None,
    )


def _rogersatchell_single(
    high: np.ndarray,
    low: np.ndarray,
    open_: np.ndarray,
    close: np.ndarray,
    timeperiod: int,
) -> np.ndarray:
    """Compute Rogers-Satchell volatility for a single-asset OHLC array tuple."""
    h_var = np.asarray(high, dtype=np.float64)
    l_var = np.asarray(low, dtype=np.float64)
    o_var = np.asarray(open_, dtype=np.float64)
    c_var = np.asarray(close, dtype=np.float64)

    if not (h_var.shape == l_var.shape == o_var.shape == c_var.shape):
        raise ValueError("All input arrays must have the same shape.")

    for name, arr in (
        ("high", h_var),
        ("low", l_var),
        ("open", o_var),
        ("close", c_var),
    ):
        valid = arr[~np.isnan(arr)]
        if np.any(valid <= 0.0):
            raise ValueError(f"Input '{name}' prices must be strictly positive (> 0).")

    valid_hl = ~np.isnan(h_var) & ~np.isnan(l_var)
    if np.any(h_var[valid_hl] < l_var[valid_hl]):
        raise ValueError(
            "Input 'high' prices must be greater than or equal to 'low' prices."
        )

    n = h_var.shape[0]
    if timeperiod > n:
        return np.full(n, np.nan, dtype=np.float64)

    term1 = np.log(h_var / c_var) * np.log(h_var / o_var)
    term2 = np.log(l_var / c_var) * np.log(l_var / o_var)
    rs_daily = term1 + term2

    if not np.isfinite(rs_daily).all():
        rs_mean = pd.Series(rs_daily).rolling(window=timeperiod).mean().to_numpy()
    else:
        ret = np.cumsum(rs_daily, dtype=np.float64)
        ret[timeperiod:] = ret[timeperiod:] - ret[:-timeperiod]
        rs_mean = ret / timeperiod
        rs_mean[: timeperiod - 1] = np.nan

    vol = np.sqrt(np.maximum(rs_mean, 0.0))
    vol[: timeperiod - 1] = np.nan
    return vol


def ROGERSATCHELL(high, low, open, close, timeperiod: int = 30):
    """
    Rogers-Satchell volatility estimator in a TA-Lib style.

    Parameters
    ----------
    high, low, open, close : np.ndarray or pd.Series
        Strictly positive OHLC price arrays of identical length (and identical
        index when ``pd.Series`` inputs are provided). ``MultiIndex`` panels are
        isolated per ticker via ``apply_by_ticker``.
    timeperiod : int, default 30
        Rolling window size (must be at least 1).

    Returns
    -------
    np.ndarray
        Volatility array of the same length as inputs.
        The first ``timeperiod - 1`` elements are ``NaN``.
    """
    if timeperiod < 1:
        raise ValueError(f"'timeperiod' must be at least 1, got {timeperiod}.")

    series_inputs = [isinstance(x, pd.Series) for x in (high, low, open, close)]
    if all(series_inputs):
        if not (
            high.index.equals(low.index)
            and high.index.equals(open.index)
            and high.index.equals(close.index)
        ):
            raise ValueError("All input OHLC Series must have identical indices.")
        if isinstance(high.index, pd.MultiIndex):
            if len(high) == 0:
                return np.empty(0, dtype=np.float64)
            panel = pd.DataFrame(
                {"high": high, "low": low, "open": open, "close": close},
                index=high.index,
            )
            res = apply_by_ticker(
                panel,
                lambda sub: pd.Series(
                    _rogersatchell_single(
                        sub["high"].to_numpy(dtype=np.float64),
                        sub["low"].to_numpy(dtype=np.float64),
                        sub["open"].to_numpy(dtype=np.float64),
                        sub["close"].to_numpy(dtype=np.float64),
                        timeperiod=timeperiod,
                    ),
                    index=sub.index,
                ),
            ).reindex(high.index)
            return res.to_numpy(dtype=np.float64, copy=True)

    return _rogersatchell_single(high, low, open, close, timeperiod=timeperiod)


def _ema_ribbon_single(
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    sorted_periods: tuple[int, ...],
    rs_period: int,
) -> tuple[np.ndarray, ...]:
    """Compute volatility-scaled EMA ribbon features for a single asset."""
    open_arr = np.asarray(open_arr, dtype=np.float64)
    high_arr = np.asarray(high_arr, dtype=np.float64)
    low_arr = np.asarray(low_arr, dtype=np.float64)
    close_arr = np.asarray(close_arr, dtype=np.float64)

    if not (open_arr.shape == high_arr.shape == low_arr.shape == close_arr.shape):
        raise ValueError("All input OHLC arrays must have the same shape.")

    for name, arr in (
        ("open", open_arr),
        ("high", high_arr),
        ("low", low_arr),
        ("close", close_arr),
    ):
        valid = arr[~np.isnan(arr)]
        if np.any(valid <= 0.0):
            raise ValueError(
                f"Input '{name}' asset prices must be strictly greater than 0."
            )

    valid_hl = ~np.isnan(high_arr) & ~np.isnan(low_arr)
    if np.any(high_arr[valid_hl] < low_arr[valid_hl]):
        raise ValueError(
            "Input 'high' prices must be greater than or equal to 'low' prices."
        )

    T = len(close_arr)
    M = len(sorted_periods)
    W_start = max(sorted_periods[-1], rs_period) * 3
    if T <= W_start:
        raise ValueError(
            f"Input series length ({T}) must exceed warm-up length W_start ({W_start})."
        )

    epsilon = 1e-8
    input_nan_mask = (
        np.isnan(open_arr)
        | np.isnan(high_arr)
        | np.isnan(low_arr)
        | np.isnan(close_arr)
    )

    # Rogers-Satchell volatility estimator
    rs_term = np.log(high_arr / close_arr) * np.log(high_arr / open_arr) + np.log(
        low_arr / close_arr
    ) * np.log(low_arr / open_arr)
    rs_mean = (
        pd.Series(rs_term, dtype=np.float64).rolling(window=rs_period).mean().to_numpy()
    )
    rs_nan_mask = np.isnan(rs_mean)
    sigma_RS = np.where(
        rs_nan_mask,
        np.nan,
        np.maximum(np.sqrt(np.maximum(rs_mean, 0.0)), epsilon),
    )

    # Multi-scale EMA generation (keep interior NaN bars as NaN rather than forward-filling)
    emas = np.empty((M, T), dtype=np.float64)
    close_series = pd.Series(close_arr, dtype=np.float64)
    for idx, k in enumerate(sorted_periods):
        ema_vals = close_series.ewm(span=k, adjust=False).mean().to_numpy(copy=True)
        ema_vals[input_nan_mask] = np.nan
        emas[idx, :] = ema_vals

    # Cross-sectional micro-spreads and macro-spread
    d = np.log(emas[1:] / emas[:-1])
    d_tilde = d / sigma_RS
    W_tilde = np.log(emas[-1] / emas[0]) / sigma_RS

    # Cross-sectional shape moments
    X = np.log(emas)
    mu_x = np.mean(X, axis=0)
    sigma_x = np.std(X, axis=0)
    sigma_x_safe = np.where(np.isnan(sigma_x), np.nan, np.maximum(sigma_x, epsilon))
    skew_x = np.mean((X - mu_x) ** 3, axis=0) / (sigma_x_safe**3)
    kurt_x = np.mean((X - mu_x) ** 4, axis=0) / (sigma_x_safe**4)

    # Structural consensus rank (Spearman rank with average tie handling)
    # Preserves verified sound rankdata(..., method="average") tie guard.
    R_t = rankdata(X, method="average", axis=0)
    mean_rank = (M + 1.0) / 2.0
    R_c = R_t - mean_rank
    rank_K = np.arange(1, M + 1, dtype=np.float64).reshape(M, 1)
    K_c = rank_K - mean_rank

    SS_R = np.sum(R_c**2, axis=0)
    SS_K = np.sum(K_c**2)
    cov_RK = np.sum(R_c * K_c, axis=0)
    denom = np.sqrt(SS_R * SS_K)

    rho_t = np.zeros(T, dtype=np.float64)
    valid_dispersion = ~np.isnan(SS_R) & (SS_R > 1e-12)
    rho_t[valid_dispersion] = -(cov_RK[valid_dispersion] / denom[valid_dispersion])
    rho_t[np.isnan(SS_R) | input_nan_mask] = np.nan

    # Kinematics (ribbon velocity)
    delta_d_tilde = np.empty_like(d_tilde)
    delta_d_tilde[:, 1:] = d_tilde[:, 1:] - d_tilde[:, :-1]
    delta_d_tilde[:, 0] = np.nan

    outputs = [sigma_RS]
    outputs.extend(d_tilde)
    outputs.append(W_tilde)
    outputs.extend([sigma_x, skew_x, kurt_x, rho_t])
    outputs.extend(delta_d_tilde)

    # Cold-start warm-up masking and post-W_start NaN preservation
    for arr in outputs:
        arr[:W_start] = np.nan
        arr[input_nan_mask] = np.nan

    return tuple(outputs)


def EMA_RIBBON(
    open,
    high,
    low,
    close,
    timeperiods=(10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
    rs_period: int = 14,
):
    """
    Stationary Volatility-Scaled EMA Ribbon Engine.

    Sorts ``timeperiods`` into ascending order, validates strict positivity,
    ``high >= low``, and explicit minimum length ``len(close) > W_start``,
    preserves post-warm-up interior ``NaN``s, and isolates tickers via
    ``apply_by_ticker`` for ``MultiIndex`` inputs.

    Parameters
    ----------
    open, high, low, close : np.ndarray or pd.Series
        Strictly positive OHLC series of identical length (and index for pandas
        inputs).
    timeperiods : tuple[int, ...], default (10, 20, ..., 100)
        At least two strictly positive EMA spans.
    rs_period : int, default 14
        Rogers-Satchell volatility window used for spread normalisation.

    Returns
    -------
    tuple[np.ndarray, ...]
        Volatility, micro-spreads, macro-spread, shape moments, consensus rank,
        and ribbon velocities aligned to the input length.
    """
    if not timeperiods or len(timeperiods) < 2:
        raise ValueError("'timeperiods' must contain at least 2 positive periods.")
    if any(p <= 0 for p in timeperiods):
        raise ValueError("All 'timeperiods' must be strictly positive.")
    if rs_period < 1:
        raise ValueError(f"'rs_period' must be at least 1, got {rs_period}.")

    sorted_periods = tuple(sorted(int(p) for p in timeperiods))

    series_inputs = [isinstance(x, pd.Series) for x in (open, high, low, close)]
    if all(series_inputs):
        if not (
            open.index.equals(high.index)
            and open.index.equals(low.index)
            and open.index.equals(close.index)
        ):
            raise ValueError("All input OHLC Series must have identical indices.")
        if isinstance(close.index, pd.MultiIndex):
            if len(close) == 0:
                w_start = max(sorted_periods[-1], rs_period) * 3
                raise ValueError(
                    f"Input series length (0) must exceed warm-up length W_start ({w_start})."
                )
            panel = pd.DataFrame(
                {"open": open, "high": high, "low": low, "close": close},
                index=close.index,
            )

            def _panel_fn(sub: pd.DataFrame) -> pd.DataFrame:
                outs = _ema_ribbon_single(
                    sub["open"].to_numpy(dtype=np.float64),
                    sub["high"].to_numpy(dtype=np.float64),
                    sub["low"].to_numpy(dtype=np.float64),
                    sub["close"].to_numpy(dtype=np.float64),
                    sorted_periods=sorted_periods,
                    rs_period=rs_period,
                )
                return pd.DataFrame(
                    {f"col_{i}": arr for i, arr in enumerate(outs)},
                    index=sub.index,
                )

            res_df = apply_by_ticker(panel, _panel_fn).reindex(close.index)
            return tuple(
                res_df[col].to_numpy(dtype=np.float64, copy=True)
                for col in res_df.columns
            )

    return _ema_ribbon_single(
        open, high, low, close, sorted_periods=sorted_periods, rs_period=rs_period
    )


def FRACTIONAL_DIFF(
    close: np.ndarray | pd.Series,
    d: float | None = None,
    thres: float = DEFAULT_FFD_THRES,
    significance_level: float = DEFAULT_FFD_SIGNIFICANCE_LEVEL,
) -> np.ndarray | pd.Series:
    """
    ADF-screened Fixed-Width Window Fractional Differentiation indicator.

    Operates in explicit mode (``d`` provided) or screening mode (``d=None``),
    isolating tickers via ``apply_by_ticker`` on ``MultiIndex`` panels.

    Parameters
    ----------
    close : np.ndarray or pd.Series
        Raw price or log-price series (supports ``MultiIndex`` panels).
    d : float or None, default None
        Fixed differencing order, or ``None`` to run ADF stationarity screening.
    thres : float, default DEFAULT_FFD_THRES
        Weight cutoff threshold for FFD kernel truncation.
    significance_level : float, default DEFAULT_FFD_SIGNIFICANCE_LEVEL
        Maximum ADF p-value accepted during screening mode.

    Returns
    -------
    np.ndarray or pd.Series
        Fractionally differentiated output matching the input container type
        and length.
    """
    from pyquantflow.data.features.fractional_differentiation import adf_screened_ffd

    return_array = isinstance(close, np.ndarray)
    series = pd.Series(close) if return_array else close

    if isinstance(series.index, pd.MultiIndex):
        result = apply_by_ticker(
            series,
            lambda sub: adf_screened_ffd(
                sub, d=d, thres=thres, significance_level=significance_level
            )[0],
        ).reindex(series.index)
        result.name = f"frac_diff_{'auto' if d is None else d}"
    else:
        result, _ = adf_screened_ffd(
            series, d=d, thres=thres, significance_level=significance_level
        )
        result.name = f"frac_diff_{'auto' if d is None else d}"

    if return_array:
        return result.to_numpy(dtype=np.float64, copy=True)
    return result


def SADF_JAX(
    close: np.ndarray | pd.Series,
    model: str = "linear",
    lags: int = 1,
    min_length: int = 20,
) -> np.ndarray | pd.Series:
    """
    JAX-accelerated Supremum Augmented Dickey-Fuller (SADF) indicator.

    Applies ``np.log`` internally ONLY for log-price ADF models (``'no_trend'``,
    ``'linear'``, ``'quadratic'``). Linear-level ``'sm_poly_1'`` is passed directly
    without logarithmic transformation, while ``'sm_poly_2'``, ``'sm_exp'``, and
    ``'sm_power'`` perform validated log transforms inside ``get_sadf_jax``.

    Parameters
    ----------
    close : np.ndarray or pd.Series
        Price series (must be strictly positive for log-transformed models).
    model : str, default "linear"
        SADF regression specification passed to ``get_sadf_jax``.
    lags : int, default 1
        Number of lagged difference terms included in the ADF regression.
    min_length : int, default 20
        Minimum expanding-window length required before emitting statistics.

    Returns
    -------
    np.ndarray or pd.Series
        SADF statistic series aligned to the input container type and length.
    """
    from pyquantflow.data.features.sadf import get_sadf_jax

    return_array = isinstance(close, np.ndarray)
    series = pd.Series(close) if return_array else close

    log_transformed_models = ("no_trend", "linear", "quadratic")
    requires_positive_models = (
        "no_trend",
        "linear",
        "quadratic",
        "sm_poly_2",
        "sm_exp",
        "sm_power",
    )

    def _run_single(sub: pd.Series) -> pd.Series:
        if model in requires_positive_models:
            vals = sub.to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            if np.any(valid <= 0.0):
                raise ValueError(
                    f"SADF_JAX model '{model}' requires strictly positive price values."
                )
        input_s = np.log(sub) if model in log_transformed_models else sub
        sadf_s = get_sadf_jax(input_s, model=model, lags=lags, min_length=min_length)
        return sadf_s.reindex(sub.index)

    if isinstance(series.index, pd.MultiIndex):
        result = apply_by_ticker(series, _run_single).reindex(series.index)
        result.name = "sadf_stat"
    else:
        result = _run_single(series)
        result.name = "sadf_stat"

    if return_array:
        return result.to_numpy(dtype=np.float64, copy=True)
    return result
