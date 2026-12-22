"""Intrabar-aware Triple-Barrier labelling with conservative tie-breaking."""

import numpy as np
import pandas as pd


def _validate_and_extract(
    values: pd.Series | np.ndarray,
    name: str,
    prices: pd.Series,
) -> np.ndarray:
    """Validate index/length alignment against ``prices`` and return float64 array."""
    n = len(prices)
    if isinstance(values, pd.Series):
        if len(values) != n:
            raise ValueError(
                f"{name} length ({len(values)}) does not match prices length ({n})."
            )
        if not values.index.equals(prices.index):
            raise ValueError(f"{name} index does not match prices index.")
        return values.to_numpy(dtype=np.float64)

    arr = np.asarray(values, dtype=np.float64)
    if len(arr) != n:
        raise ValueError(
            f"{name} length ({len(arr)}) does not match prices length ({n})."
        )
    return arr


def apply_triple_barrier(
    prices: pd.Series,
    sl_col: pd.Series,
    tp_mult: float,
    horizon: int,
    tp_col: pd.Series | None = None,
    high_col: pd.Series | np.ndarray | None = None,
    low_col: pd.Series | np.ndarray | None = None,
    high: pd.Series | np.ndarray | None = None,
    low: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Apply Triple-Barrier labelling to a price series.

    Parameters
    ----------
    prices : pd.Series
        Strictly positive price series (index must be DatetimeIndex).
    sl_col : pd.Series
        Stop-loss levels (absolute price levels), aligned to ``prices.index``.
    tp_mult : float
        Multiplier applied to ``prices - sl_col`` when ``tp_col`` is not supplied.
    horizon : int
        Non-negative number of bars before vertical-barrier timeout.
    tp_col : pd.Series, optional
        Take-profit levels (absolute price levels), aligned to ``prices.index``.
    high_col, low_col (or high, low) : pd.Series or np.ndarray, optional
        Intrabar price extremes for path-dependent barrier evaluation.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``prices.index`` with columns ``['label', 't1', 'tbl_return']``:
        - ``label``: ``{0: SL hit, 1: timeout, 2: TP hit}``
        - ``t1``: timestamp when the barrier resolved
        - ``tbl_return``: execution-consistent simple return between ``t`` and ``t1``
          (uses barrier fill price on intrabar SL/TP triggers).
    """
    if horizon < 0:
        raise ValueError(f"horizon must be non-negative, got {horizon}.")

    if high_col is None and high is not None:
        high_col = high
    if low_col is None and low is not None:
        low_col = low

    n = len(prices)
    prices_arr = prices.to_numpy(dtype=np.float64)
    sl_arr = _validate_and_extract(sl_col, "sl_col", prices)
    if tp_col is not None:
        tp_arr = _validate_and_extract(tp_col, "tp_col", prices)
    else:
        tp_arr = prices_arr + tp_mult * (prices_arr - sl_arr)

    high_arr = (
        _validate_and_extract(high_col, "high_col", prices)
        if high_col is not None
        else prices_arr
    )
    low_arr = (
        _validate_and_extract(low_col, "low_col", prices)
        if low_col is not None
        else prices_arr
    )

    is_dt_index = pd.api.types.is_datetime64_any_dtype(prices.index)

    if n == 0:
        return pd.DataFrame(
            {
                "label": pd.Series(dtype=np.float64, index=prices.index),
                "t1": pd.Series(
                    dtype=prices.index.dtype if is_dt_index else object,
                    index=prices.index,
                ),
                "tbl_return": pd.Series(dtype=np.float64, index=prices.index),
            },
            index=prices.index,
        )

    non_nan_prices = prices_arr[~np.isnan(prices_arr)]
    if np.any(non_nan_prices <= 0.0):
        raise ValueError("prices must be strictly positive (> 0).")

    # 1. Build forward index matrix (offsets 0..horizon; mask offset 0 from barrier hits)
    max_h = horizon + 1
    offsets = np.arange(max_h)
    end_idx = np.minimum(np.arange(n) + horizon, n - 1)

    valid_mask = offsets[None, :] <= (end_idx - np.arange(n))[:, None]
    idx_matrix = np.where(valid_mask, np.arange(n)[:, None] + offsets[None, :], -1)

    forward_highs = np.where(idx_matrix >= 0, high_arr[idx_matrix], np.nan)
    forward_lows = np.where(idx_matrix >= 0, low_arr[idx_matrix], np.nan)

    # 2. Find the exact index offset of the first hit (strictly forward: offset >= 1)
    sl_mask = forward_lows <= sl_arr[:, None]
    tp_mask = forward_highs >= tp_arr[:, None]
    sl_mask[:, 0] = False
    tp_mask[:, 0] = False
    # Zero-width, inverted, or incomplete barriers/entry prices (NaN price, SL, or TP)
    # must not trigger spurious hits; invalid entries remain NaN/NaT while valid
    # zero-width/inverted barriers fall through to timeout.
    invalid_entry = np.isnan(prices_arr) | np.isnan(sl_arr) | np.isnan(tp_arr)
    sl_mask[invalid_entry | (sl_arr >= prices_arr), :] = False
    tp_mask[invalid_entry | (tp_arr <= prices_arr), :] = False

    # np.argmax returns the first True index (returns 0 if all are False)
    sl_hit_idx = np.argmax(sl_mask, axis=1)
    tp_hit_idx = np.argmax(tp_mask, axis=1)

    # Track whether a hit actually occurred in the window
    sl_hit_occurred = sl_mask.any(axis=1)
    tp_hit_occurred = tp_mask.any(axis=1)

    # If no hit occurred, set to infinity so we can cleanly compare which hit first
    sl_first_touch = np.where(sl_hit_occurred, sl_hit_idx, np.inf)
    tp_first_touch = np.where(tp_hit_occurred, tp_hit_idx, np.inf)

    # 3. Assign labels and resolve conflicts
    labels = np.full(n, np.nan)
    t1_offsets = np.full(n, np.nan)

    # Condition A: Stop-Loss hit first (or tied with TP — conservative rule)
    sl_wins = sl_hit_occurred & (sl_first_touch <= tp_first_touch)
    labels[sl_wins] = 0
    t1_offsets[sl_wins] = sl_first_touch[sl_wins]

    # Condition B: Take-Profit hit first
    tp_wins = tp_hit_occurred & (tp_first_touch < sl_first_touch)
    labels[tp_wins] = 2
    t1_offsets[tp_wins] = tp_first_touch[tp_wins]

    # Condition C: Timeout (Vertical Barrier)
    full_window = (np.arange(n) + horizon < n) & (~invalid_entry)
    timeout_mask = (~sl_hit_occurred) & (~tp_hit_occurred) & full_window
    labels[timeout_mask] = 1
    t1_offsets[timeout_mask] = horizon

    # 4. Calculate actual t1 timestamps and execution-consistent tbl_return
    base_idx = np.arange(n)
    final_idx = base_idx + t1_offsets

    if is_dt_index:
        t1_times = pd.Series(pd.NaT, index=prices.index, dtype=prices.index.dtype)
    else:
        t1_times = pd.Series(np.nan, index=prices.index, dtype=object)
    tbl_return = np.full(n, np.nan)

    valid_t1 = ~np.isnan(final_idx) & (final_idx < n)
    valid_int_idx = final_idx[valid_t1].astype(int)

    t1_times.iloc[valid_t1] = prices.index[valid_int_idx]

    exit_prices = prices_arr[valid_int_idx].copy()
    valid_labels = labels[valid_t1]
    is_sl = valid_labels == 0.0
    is_tp = valid_labels == 2.0
    exit_prices[is_sl] = np.fmin(exit_prices[is_sl], sl_arr[valid_t1][is_sl])
    exit_prices[is_tp] = np.fmax(exit_prices[is_tp], tp_arr[valid_t1][is_tp])
    tbl_return[valid_t1] = (exit_prices / prices_arr[valid_t1]) - 1.0

    return pd.DataFrame(
        {"label": labels, "t1": t1_times, "tbl_return": tbl_return}, index=prices.index
    )
