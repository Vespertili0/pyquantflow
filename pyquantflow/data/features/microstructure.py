"""
Market Microstructure Feature Estimators
=========================================

Implements classical microstructure spread estimators adapted for standard
OHLCV bar data. All functions follow the same architectural contract as
``FRACTIONAL_DIFF`` and ``SADF_JAX`` in ``indicator.py``:

- Accept ``pd.Series`` or ``np.ndarray`` inputs.
- Perform fully vectorised computation via pandas rolling windows.
- Return a ``np.ndarray`` of **identical length** to the input, with
  cold-start indices padded with ``np.nan``.

References
----------
Roll, R. (1984). *A simple implicit measure of the effective bid-ask spread
in an efficient market*. The Journal of Finance, 39(4), 1127–1139.

Corwin, S. A., & Schultz, P. (2012). *A simple way to estimate bid-ask
spreads from daily high and low prices*. The Journal of Finance, 67(2),
719–760.
"""

import numpy as np
import pandas as pd

from pyquantflow.core.panel import apply_by_ticker


def _roll_single(series: pd.Series, window: int) -> np.ndarray:
    n = len(series)
    if n < window + 1:
        return np.full(n, np.nan, dtype=np.float64)
    delta = series.diff()
    delta_lag = delta.shift(1)
    cov = delta.rolling(window=window).cov(delta_lag)
    spread = 2.0 * np.sqrt(np.maximum(-cov, 0.0))
    result = spread.to_numpy(dtype=np.float64, copy=True)
    result[: window + 1] = np.nan
    return result


def ROLL_MEASURE(
    close: np.ndarray | pd.Series,
    window: int = 20,
) -> np.ndarray:
    """
    Roll's (1984) Effective Bid-Ask Spread Estimator.

    Estimates the effective bid-ask spread from the serial covariance of
    price changes:

    .. math::

        \\text{spread}_t = 2 \\sqrt{\\max(-\\text{Cov}(\\Delta P_t,
        \\Delta P_{t-1}),\\ 0)}

    where :math:`\\Delta P_t = P_t - P_{t-1}` is the price change.

    Parameters
    ----------
    close : np.ndarray or pd.Series
        Raw close price series. ``MultiIndex`` panels are isolated per ticker
        via ``apply_by_ticker``.
    window : int, default 20
        Rolling window length for the covariance calculation.
        Must be at least 2. The first ``window + 1`` values are ``np.nan``.

    Returns
    -------
    np.ndarray
        Estimated bid-ask spread series. Same length as input.
        Cold-start (first ``window + 1``) indices are ``np.nan``.
        Values that would produce a positive serial covariance are clamped to ``0``.
    """
    if window < 2:
        raise ValueError("'window' must be at least 2.")

    if isinstance(close, pd.Series) and isinstance(close.index, pd.MultiIndex):
        res = apply_by_ticker(
            close,
            lambda sub: pd.Series(_roll_single(sub, window=window), index=sub.index),
        ).reindex(close.index)
        return res.to_numpy(dtype=np.float64, copy=True)

    series = pd.Series(close) if isinstance(close, np.ndarray) else close.copy()
    return _roll_single(series, window=window)


def _corwin_schultz_single(
    high_s: pd.Series, low_s: pd.Series, window: int
) -> np.ndarray:
    n = len(high_s)
    if (high_s.dropna() <= 0.0).any() or (low_s.dropna() <= 0.0).any():
        raise ValueError("'high' and 'low' prices must be strictly positive.")

    valid_hl = high_s.notna() & low_s.notna()
    if (high_s[valid_hl] < low_s[valid_hl]).any():
        raise ValueError("'high' prices must be greater than or equal to 'low' prices.")

    if n < window + 1:
        return np.full(n, np.nan, dtype=np.float64)

    log_hl_sq = np.log(high_s / low_s) ** 2
    two_day_sum = log_hl_sq + log_hl_sq.shift(1)

    # Propagate interior NaNs via np.maximum / np.minimum rather than ignoring them with fmax/fmin
    composite_high = np.maximum(high_s, high_s.shift(1))
    composite_low = np.minimum(low_s, low_s.shift(1))
    gamma_raw = np.log(composite_high / composite_low) ** 2

    # Compute daily alpha and daily spread BEFORE rolling window expectation averaging
    # to satisfy Jensen's inequality and prevent spread collapse after volatile periods.
    k = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * two_day_sum) - np.sqrt(two_day_sum)) / k - np.sqrt(
        gamma_raw / k
    )
    alpha_clamped = alpha.clip(lower=0.0)

    exp_alpha = np.exp(alpha_clamped)
    daily_spread = 2.0 * (exp_alpha - 1.0) / (1.0 + exp_alpha)
    rolling_spread = daily_spread.rolling(window=window).mean()

    return rolling_spread.to_numpy(dtype=np.float64, copy=True)


def CORWIN_SCHULTZ(
    high: np.ndarray | pd.Series,
    low: np.ndarray | pd.Series,
    window: int = 20,
) -> np.ndarray:
    """
    Corwin-Schultz (2012) High-Low Bid-Ask Spread Estimator.

    Parameters
    ----------
    high : np.ndarray or pd.Series
        Daily high price series.
    low : np.ndarray or pd.Series
        Daily low price series (must have identical length and index to ``high``,
        with ``high >= low > 0``).
    window : int, default 20
        Rolling window for smoothing daily spread estimates. Must be at least 2.
        The first ``window`` values are ``np.nan``.

    Returns
    -------
    np.ndarray
        Estimated bid-ask spread series as a fraction in ``[0, 1]``, same length
        as input. Cold-start indices are ``np.nan``.
    """
    if window < 2:
        raise ValueError("'window' must be at least 2.")
    if len(high) != len(low):
        raise ValueError("'high' and 'low' must have the same length.")

    if isinstance(high, pd.Series) and isinstance(low, pd.Series):
        if not high.index.equals(low.index):
            raise ValueError("'high' and 'low' Series must have identical indices.")
        if isinstance(high.index, pd.MultiIndex):
            if len(high) == 0:
                return np.empty(0, dtype=np.float64)
            panel = pd.DataFrame({"high": high, "low": low}, index=high.index)
            res = apply_by_ticker(
                panel,
                lambda sub: pd.Series(
                    _corwin_schultz_single(sub["high"], sub["low"], window=window),
                    index=sub.index,
                ),
            ).reindex(high.index)
            return res.to_numpy(dtype=np.float64, copy=True)
        return _corwin_schultz_single(high, low, window=window)

    high_s = pd.Series(np.asarray(high, dtype=np.float64))
    low_s = pd.Series(np.asarray(low, dtype=np.float64))
    return _corwin_schultz_single(high_s, low_s, window=window)
