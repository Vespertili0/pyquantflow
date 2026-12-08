import numpy as np
import pandas as pd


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
    prices: pd.Series of prices (Index must be Datetime)
    sl_col: pd.Series of stop-loss levels (absolute price levels)
    tp_mult: float, multiplier applied to distance between price and SL to compute TP
    horizon: int, number of bars before timeout
    tp_col: Optional[pd.Series] of take-profit levels (absolute price levels)
    high_col, low_col (or high, low): Optional price extremes series/arrays for intrabar evaluation.

    Returns: pd.DataFrame with ['label', 't1', 'tbl_return']
             label: {0: SL hit, 1: timeout, 2: TP hit}
             t1: Datetime when the barrier was resolved
             tbl_return: Simple return between time t and t1
    """
    if high_col is None and high is not None:
        high_col = high
    if low_col is None and low is not None:
        low_col = low

    n = len(prices)
    prices_arr = prices.to_numpy(dtype=np.float64)
    sl_arr = sl_col.to_numpy(dtype=np.float64)
    if tp_col is not None:
        tp_arr = tp_col.to_numpy(dtype=np.float64)
    else:
        tp_arr = prices_arr + tp_mult * (prices_arr - sl_arr)

    if high_col is not None:
        high_arr = (
            high_col.to_numpy(dtype=np.float64)
            if hasattr(high_col, "to_numpy")
            else np.asarray(high_col, dtype=np.float64)
        )
    else:
        high_arr = prices_arr

    if low_col is not None:
        low_arr = (
            low_col.to_numpy(dtype=np.float64)
            if hasattr(low_col, "to_numpy")
            else np.asarray(low_col, dtype=np.float64)
        )
    else:
        low_arr = prices_arr

    # 1. Build forward index matrix (offsets 0..horizon; mask offset 0 from barrier hits)
    max_h = horizon + 1
    offsets = np.arange(max_h)
    end_idx = np.minimum(np.arange(n) + horizon, n - 1)

    valid_mask = offsets[None, :] <= (end_idx - np.arange(n))[:, None]
    idx_matrix = np.where(valid_mask, np.arange(n)[:, None] + offsets[None, :], -1)

    forward_highs = np.where(idx_matrix >= 0, high_arr[idx_matrix], np.nan)
    forward_lows = np.where(idx_matrix >= 0, low_arr[idx_matrix], np.nan)

    # 2. Find the EXACT index offset of the first hit (strictly forward: offset >= 1)
    sl_mask = forward_lows <= sl_arr[:, None]
    tp_mask = forward_highs >= tp_arr[:, None]
    sl_mask[:, 0] = False
    tp_mask[:, 0] = False

    # np.argmax returns the first True index. (Returns 0 if all are False)
    sl_hit_idx = np.argmax(sl_mask, axis=1)
    tp_hit_idx = np.argmax(tp_mask, axis=1)

    # Track if a hit actually occurred in the window
    sl_hit_occurred = sl_mask.any(axis=1)
    tp_hit_occurred = tp_mask.any(axis=1)

    # If no hit occurred, set to infinity so we can cleanly compare which hit first
    sl_first_touch = np.where(sl_hit_occurred, sl_hit_idx, np.inf)
    tp_first_touch = np.where(tp_hit_occurred, tp_hit_idx, np.inf)

    # 3. Assign Labels and Resolve Conflicts
    labels = np.full(n, np.nan)
    t1_offsets = np.full(n, np.nan)

    # Condition A: Stop Loss hit first (or tied with TP - be conservative!)
    sl_wins = sl_hit_occurred & (sl_first_touch <= tp_first_touch)
    labels[sl_wins] = 0
    t1_offsets[sl_wins] = sl_first_touch[sl_wins]

    # Condition B: Take Profit hit first
    tp_wins = tp_hit_occurred & (tp_first_touch < sl_first_touch)
    labels[tp_wins] = 2
    t1_offsets[tp_wins] = tp_first_touch[tp_wins]

    # Condition C: Timeout (Vertical Barrier)
    full_window = (
        (np.arange(n) + horizon < n) & (~np.isnan(sl_arr)) & (~np.isnan(tp_arr))
    )
    timeout_mask = (~sl_hit_occurred) & (~tp_hit_occurred) & full_window
    labels[timeout_mask] = 1
    t1_offsets[timeout_mask] = horizon

    # 4. Calculate actual t1 timestamps and tbl_return
    base_idx = np.arange(n)
    final_idx = base_idx + t1_offsets

    t1_times = pd.Series(pd.NaT, index=prices.index, dtype=prices.index.dtype)
    tbl_return = np.full(n, np.nan)

    valid_t1 = ~np.isnan(final_idx) & (final_idx < n)
    valid_int_idx = final_idx[valid_t1].astype(int)

    t1_times.iloc[valid_t1] = prices.index[valid_int_idx]
    tbl_return[valid_t1] = (prices_arr[valid_int_idx] / prices_arr[valid_t1]) - 1.0

    return pd.DataFrame(
        {"label": labels, "t1": t1_times, "tbl_return": tbl_return}, index=prices.index
    )
