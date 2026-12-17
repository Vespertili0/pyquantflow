"""
 Labelling Module

This module provides implementations of the Symmetric CUSUM Filter as proposed
by Marcos Lopez de Prado. It includes functions for extracting CUSUM events
and JAX-accelerated functions for calibrating the optimal alpha threshold.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import lax

from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN
from pyquantflow.core.panel import normalise_utc_index


def get_cusum_events(
    series: pd.Series,
    threshold: float | pd.Series,
) -> pd.DatetimeIndex:
    """
    Symmetric CUSUM Filter as proposed by Marcos Lopez de Prado in
    Advances in Financial Machine Learning, Chapter 2, Section 2.5.2.1.

    This is an event-driven filter designed to identify structural breaks/shocks
    in a series by monitoring cumulative deviations of its values.

    Parameters
    ----------
    series : pd.Series
        A **differenced** series (e.g. log-returns or ``pct_change()`` output)
        with a DatetimeIndex. Do not pass raw price levels — the filter
        accumulates values directly; passing undifferenced data will produce
        incorrect event timing.
    threshold : float or pd.Series
        The threshold parameter (h). If a pd.Series is passed, it is aligned
        to ``series.index`` with a bounded 1-bar forward-fill. Non-positive
        thresholds (``h <= 0.0``) emit zero events.

    Returns
    -------
    pd.DatetimeIndex
        DatetimeIndex of the filtered events.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series index must be a pandas DatetimeIndex.")

    # Warn callers who appear to be passing raw price levels.
    # Require >= 3 non-NaN non-constant observations to avoid false warnings on
    # 0–2 element series or zero-volatility flatlines.
    non_na = series.dropna()
    if (
        len(non_na) >= 3
        and non_na.nunique() > 1
        and (non_na.is_monotonic_increasing or non_na.is_monotonic_decreasing)
    ):
        warnings.warn(
            "get_cusum_events received a monotonic series. "
            "The CUSUM filter expects a differenced input (e.g. pct_change()). "
            "Passing raw price levels will produce incorrect results.",
            UserWarning,
            stacklevel=2,
        )

    # Align threshold if it is a Series (bounded 1-bar forward fill for gaps)
    if isinstance(threshold, pd.Series):
        threshold_aligned = threshold.reindex(series.index).ffill(limit=1)
        threshold_arr = threshold_aligned.to_numpy(dtype=np.float64)
    else:
        threshold_arr = np.full(len(series), float(threshold), dtype=np.float64)

    t_events = []
    s_pos = 0.0
    s_neg = 0.0

    series_arr = series.to_numpy(dtype=np.float64)
    times = series.index

    for i in range(len(series_arr)):
        val = series_arr[i]
        h = threshold_arr[i]

        # Reset accumulators cleanly on NaN gaps or non-positive thresholds (h <= 0.0)
        if np.isnan(val) or np.isnan(h) or h <= 0.0:
            s_pos = 0.0
            s_neg = 0.0
            continue

        s_pos = max(0.0, s_pos + val)
        s_neg = min(0.0, s_neg + val)

        if s_pos >= h or s_neg <= -h:
            s_pos = 0.0
            s_neg = 0.0
            t_events.append(times[i])

    if not t_events:
        return pd.DatetimeIndex([], tz=series.index.tz)
    return pd.DatetimeIndex(t_events)


# ---------------------------------------------------------------------------
# JAX-accelerated CUSUM grid search helpers
# ---------------------------------------------------------------------------


def _cusum_scan_step(carry, x):
    """
    Single step function for ``jax.lax.scan`` implementing the symmetric
    CUSUM filter.

    When either the input value or threshold is NaN, or the threshold is
    non-positive (``h_t <= 0.0``), the carry state ``(s_pos, s_neg)`` is reset
    to ``(0.0, 0.0)`` and ``triggered`` is ``False``, matching the CPU loop
    bit-for-bit.

    Parameters
    ----------
    carry : tuple[jax scalar, jax scalar]
        ``(s_pos, s_neg)`` — running positive and negative cumulative sums.
    x : tuple[jax scalar, jax scalar]
        ``(val, h_t)`` — current series value and threshold.

    Returns
    -------
    new_carry : tuple[jax scalar, jax scalar]
        Updated ``(s_pos, s_neg)`` after applying the CUSUM step.
    triggered : jax bool scalar
        ``True`` if the CUSUM threshold was crossed at this step.
    """
    s_pos, s_neg = carry
    val, h_t = x

    is_invalid = jnp.isnan(val) | jnp.isnan(h_t) | (h_t <= 0.0)
    zero = jnp.zeros_like(s_pos)

    # Tentative updates (computed regardless of validity to keep XLA graph simple)
    new_s_pos = jnp.maximum(zero, s_pos + val)
    new_s_neg = jnp.minimum(zero, s_neg + val)

    triggered_pos = new_s_pos >= h_t
    triggered_neg = new_s_neg <= -h_t
    triggered = triggered_pos | triggered_neg

    # Reset accumulators on trigger
    new_s_pos = jnp.where(triggered, zero, new_s_pos)
    new_s_neg = jnp.where(triggered, zero, new_s_neg)

    # Reset carry and suppress trigger on NaN gaps or non-positive threshold
    final_s_pos = jnp.where(is_invalid, zero, new_s_pos)
    final_s_neg = jnp.where(is_invalid, zero, new_s_neg)
    final_triggered = jnp.where(is_invalid, False, triggered)

    return (final_s_pos, final_s_neg), final_triggered


def _run_cusum_for_alphas(
    series_arr: jnp.ndarray | np.ndarray,
    vol_arr: jnp.ndarray | np.ndarray,
    alphas_arr: jnp.ndarray | np.ndarray,
) -> jnp.ndarray:
    """
    Vectorised CUSUM grid search over a 1-D array of alpha candidates.

    Executes inside a local ``jax.enable_x64()`` context so float64 NumPy
    inputs achieve bit-exact parity with ``get_cusum_events`` without mutating
    global JAX x64 configuration.

    Parameters
    ----------
    series_arr : jnp.ndarray or np.ndarray
        1-D array of shape ``(N,)`` — the input signal (e.g. returns).
    vol_arr : jnp.ndarray or np.ndarray
        1-D array of shape ``(N,)`` — volatility series.
    alphas_arr : jnp.ndarray or np.ndarray
        1-D array of shape ``(num_alphas,)`` — candidate multipliers.

    Returns
    -------
    jnp.ndarray
        Boolean array of shape ``(num_alphas, N)`` where ``True`` marks
        a triggered CUSUM event for that alpha at that time step.
    """
    with jax.enable_x64():
        s_jax = jnp.asarray(series_arr, dtype=jnp.float64)
        v_jax = jnp.asarray(vol_arr, dtype=jnp.float64)
        a_jax = jnp.asarray(alphas_arr, dtype=jnp.float64)

        def _scan_one_alpha(alpha):
            threshold = alpha * v_jax
            xs = (s_jax, threshold)
            init_carry = (
                jnp.zeros((), dtype=jnp.float64),
                jnp.zeros((), dtype=jnp.float64),
            )
            _, triggered = lax.scan(_cusum_scan_step, init_carry, xs)
            return triggered

        return jax.vmap(_scan_one_alpha)(a_jax)


# ---------------------------------------------------------------------------
# Public calibration API
# ---------------------------------------------------------------------------


def calibrate_cusum_alpha(
    series: pd.Series,
    target_events: int | None = None,
    volatility: pd.Series | None = None,
    alpha_min: float = 0.5,
    alpha_max: float = 3.0,
    alpha_step: float = 0.1,
    span: int = DEFAULT_VOLATILITY_SPAN,
    objective: str = "budget",
    t1: pd.Series | None = None,
) -> float:
    """
    Calibrates the CUSUM scalar multiplier ``alpha`` using one of two objectives.

    The grid search is accelerated by ``jax.vmap`` over the candidate alpha
    array and ``jax.lax.scan`` for the path-dependent accumulation. Execution
    uses a local float64 JAX context to preserve CPU/JAX parity without
    mutating global ``jax_enable_x64``.

    Parameters
    ----------
    series : pd.Series
        A **differenced** series (e.g. log-returns or ``pct_change()`` output)
        with a DatetimeIndex. Used for calibration (typically training fold only).
    target_events : Optional[int], default=None
        The target event count (budget). Required when ``objective="budget"``.
    volatility : Optional[pd.Series], default=None
        Pre-calculated volatility series. If None, dynamic EWMA volatility
        is calculated on the series.
    alpha_min : float, default=0.5
        Minimum multiplier to test (must be strictly positive and ``<= alpha_max``).
    alpha_max : float, default=3.0
        Maximum multiplier to test.
    alpha_step : float, default=0.1
        Step size for the grid search (must be strictly positive).
    span : int, default=DEFAULT_VOLATILITY_SPAN
        EWMA span for volatility calculation when ``volatility`` is None.
    objective : str, default="budget"
        ``"budget"``     — select the alpha closest to ``target_events``.
        ``"uniqueness"`` — select the alpha that maximises total effective
        sample size (``sum(u_i) = N * mean(u_i)``, subject to a minimum 10-event
        floor to prevent data starvation; requires ``t1``).
    t1 : Optional[pd.Series], default=None
        Barrier end-times series aligned to ``series.index``.
        Required when ``objective="uniqueness"``.

    Returns
    -------
    float
        The optimal alpha multiplier.

    Raises
    ------
    ValueError
        If ``alpha_step <= 0``, ``alpha_min <= 0``, ``alpha_min > alpha_max``,
        ``span < 1``, ``objective`` is invalid, or required parameters for the
        chosen objective are missing.
    """
    if not np.isfinite(alpha_step) or alpha_step <= 0.0:
        raise ValueError(f"alpha_step must be strictly positive, got {alpha_step}.")
    if not np.isfinite(alpha_min) or alpha_min <= 0.0:
        raise ValueError(f"alpha_min must be strictly positive, got {alpha_min}.")
    if not np.isfinite(alpha_max) or alpha_min > alpha_max:
        raise ValueError(
            f"alpha_min ({alpha_min}) must be less than or equal to alpha_max ({alpha_max})."
        )
    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}.")

    if objective == "budget" and target_events is None:
        raise ValueError("target_events is required when objective='budget'.")
    if objective == "uniqueness" and t1 is None:
        raise ValueError("t1 is required when objective='uniqueness'.")
    if objective not in ("budget", "uniqueness"):
        raise ValueError(
            f"Unknown objective '{objective}'. Must be 'budget' or 'uniqueness'."
        )

    if len(series) < 2:
        return float(alpha_min)

    if volatility is None:
        vol = series.ewm(span=span).std()
    else:
        vol = volatility.reindex(series.index).ffill(limit=1)

    # Generate alpha grid
    alphas = np.arange(alpha_min, alpha_max + alpha_step / 2.0, alpha_step)

    # Vectorised CUSUM in local float64 context — shape: (num_alphas, N)
    event_mask_jax = _run_cusum_for_alphas(
        series.to_numpy(dtype=np.float64),
        vol.to_numpy(dtype=np.float64),
        alphas.astype(np.float64),
    )
    event_mask_jax.block_until_ready()
    event_mask = np.asarray(event_mask_jax, dtype=bool)

    if objective == "budget":
        event_counts = event_mask.sum(axis=1)  # shape: (num_alphas,)
        best_idx = int(np.argmin(np.abs(event_counts - target_events)))
        return float(alphas[best_idx])

    # objective == "uniqueness" (effective sample size: sum(u_i) = N * u_bar)
    if t1 is None:
        raise ValueError("t1 is required when objective='uniqueness'.")
    from .sample_weights import get_sample_weights

    series_idx = (
        normalise_utc_index(series.index)
        if not pd.api.types.is_numeric_dtype(series.index.dtype)
        and not pd.api.types.is_bool_dtype(series.index.dtype)
        else series.index
    )
    t1_norm = (
        normalise_utc_index(t1)
        if not pd.api.types.is_numeric_dtype(t1.index.dtype)
        and not pd.api.types.is_bool_dtype(t1.index.dtype)
        else t1
    )

    best_alpha = alpha_min
    best_score = -1.0

    for i, row_mask in enumerate(event_mask):
        event_times = series_idx[row_mask]
        n_events = len(event_times)

        # Floor penalty: fewer than 10 events → score of 0 to prevent
        # the optimiser from starving the pipeline of data
        if n_events < 10:
            score = 0.0
        else:
            # Slice t1 to the CUSUM-selected events and compute effective sample size
            t1_slice = t1_norm.reindex(event_times)
            # Drop any events without a valid barrier end-time
            t1_slice = t1_slice.dropna()

            if len(t1_slice) < 10:
                score = 0.0
            else:
                weights = get_sample_weights(t1_slice, bar_index=series_idx)
                score = float(weights.sum())

        if score > best_score:
            best_score = score
            best_alpha = alphas[i]

    return float(best_alpha)
