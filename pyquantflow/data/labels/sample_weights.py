import numpy as np
import pandas as pd


def get_sample_weights(
    t1: pd.Series,
    returns: pd.Series | None = None,
    bar_index: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """
    Calculates sample uniqueness (u_i) and optionally weights it by absolute returns.

    Parameters:
    -----------
    t1 : pd.Series
        A Pandas Series where the index is the start time (t0) and the
        values are the end times (t1). Must be sorted chronologically.
    returns : pd.Series, optional
        A Pandas Series of returns corresponding to the same index.
        If provided, the final weight is Uniqueness * |Return|.
    bar_index : pd.DatetimeIndex, optional
        Underlying continuous price bar index.

    Returns:
    --------
    pd.Series
        The final sample weights for each event. The index is always
        timezone-aware and standardised to UTC, regardless of the input timezone.
    """
    # Ensure t1 is a proper datetime series and drop missing values
    t1 = pd.to_datetime(t1, utc=True).dropna()

    # Normalise both index and values to UTC, then strip tz for NumPy compatibility.
    # The tz_convert(None) is strictly internal: it allows np.searchsorted to operate
    # on the raw int64 nanosecond values without dtype confusion.
    if hasattr(t1.index, "tz"):
        t1.index = t1.index.tz_localize("UTC") if t1.index.tz is None else t1.index
        t1.index = t1.index.tz_convert(None)

    if hasattr(t1, "dt"):
        t1 = t1.dt.tz_localize("UTC") if t1.dt.tz is None else t1
        t1 = t1.dt.tz_convert(None)

    # Ensure chronological order
    t1 = t1.sort_index()

    if bar_index is not None and len(bar_index) > 0:
        b_idx = pd.to_datetime(bar_index, utc=True).tz_convert(None)
        bars = np.sort(b_idx.unique().values)
        # Use half-open interval (t0, t1] on discrete timeline
        start_idx = np.searchsorted(bars, t1.index.values, side="right")
        end_idx = np.searchsorted(bars, t1.values, side="right")
        # Ensure instantaneous single-bar events (t0 == t1) or sub-bar intervals
        # retain a non-zero 1-bar lifespan [s, s+1) on the discrete bar timeline
        instantaneous_mask = end_idx <= start_idx
        if np.any(instantaneous_mask):
            start_idx = np.where(
                instantaneous_mask, np.maximum(0, start_idx - 1), start_idx
            )
            end_idx = np.where(instantaneous_mask, start_idx + 1, end_idx)
    else:
        # Combine event start and end times to form the finest available timeline
        bars = np.unique(np.concatenate([t1.index.values, t1.values]))
        start_idx = np.searchsorted(bars, t1.index.values, side="left")
        end_idx = np.searchsorted(bars, t1.values, side="right")

    # 2. Fast Concurrency (c_t) via Difference Array
    # Add +1 when an event starts, -1 when it ends
    diff = np.zeros(len(bars) + 1)
    for s, e in zip(start_idx, end_idx):
        diff[s] += 1
        diff[min(e, len(bars))] -= 1  # Cap at the end of our dataset

    # Cumulative sum gives the exact number of overlapping labels at each bar
    c_t = np.cumsum(diff)[:-1]

    # 3. Point Uniqueness (1 / c_t)
    point_uniqueness = np.zeros_like(c_t, dtype=float)
    np.divide(1.0, c_t, out=point_uniqueness, where=c_t > 0)

    # 4. Average Uniqueness per Sample (u_i)
    # We use a cumulative sum array of point_uniqueness to allow O(1) range sums
    cum_u = np.insert(np.cumsum(point_uniqueness), 0, 0)

    u_i = np.zeros(len(t1))
    for i, (s, e) in enumerate(zip(start_idx, end_idx)):
        e_clipped = min(e, len(bars))
        count = max(1, e_clipped - s)
        if e_clipped > s:
            # Sum of point uniqueness in range [s, e_clipped) divided by lifespan
            u_i[i] = (cum_u[e_clipped] - cum_u[s]) / count
        else:
            idx = min(s, len(point_uniqueness) - 1)
            u_i[i] = point_uniqueness[idx] if idx >= 0 else 1.0

    # 5. Combine with Returns (Optional but highly recommended)
    # At this point t1.index is timezone-naive (UTC nanoseconds stripped of tz info),
    # so we align returns using the same naive representation to avoid index mismatches.
    weights = pd.Series(u_i, index=t1.index, name="weight")

    if returns is not None:
        returns_naive = returns.copy()
        if hasattr(returns_naive.index, "tz") and returns_naive.index.tz is not None:
            returns_naive.index = returns_naive.index.tz_convert(None)

        abs_rets = returns_naive.reindex(t1.index).abs()
        # Fill missing return on initial bar with median absolute return (or 1.0) so events are not dropped
        valid_rets = abs_rets[abs_rets > 1e-7]
        fallback_ret = float(valid_rets.median()) if len(valid_rets) > 0 else 1.0
        if np.isnan(fallback_ret) or fallback_ret <= 0.0:
            fallback_ret = 1.0
        abs_rets = abs_rets.fillna(fallback_ret)
        if len(abs_rets) > 0 and (
            np.isnan(abs_rets.iloc[0]) or abs_rets.iloc[0] <= 1e-7
        ):
            abs_rets.iloc[0] = fallback_ret
        weights = weights * np.maximum(abs_rets, 1e-8)

    # Always return with a UTC-localised index, regardless of the caller's input timezone.
    # This prevents NaN rows when AssetOrganiser joins weights into a timezone-aware panel.
    weights.index = weights.index.tz_localize("UTC")

    return weights
