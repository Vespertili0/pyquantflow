"""Half-open ``(t0, t1]`` sample concurrency and return-weighted uniqueness."""

import numpy as np
import pandas as pd

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamps


def get_sample_weights(
    t1: pd.Series,
    returns: pd.Series | None = None,
    bar_index: pd.Index | None = None,
) -> pd.Series:
    """
    Calculates sample uniqueness (``u_i``) over half-open ``(t0, t1]`` holding
    intervals and optionally weights it by absolute returns.

    Parameters
    ----------
    t1 : pd.Series
        A Pandas Series where the index is the start time (``t0``) and the
        values are the resolution end times (``t1``). Must satisfy ``t1 >= t0``.
    returns : pd.Series, optional
        A Pandas Series of returns corresponding to the event index.
        If provided, the final weight is ``u_i * |return_i|`` with missing
        returns causally filled with ``0.0`` (no full-series median leakage).
    bar_index : pd.Index, optional
        Underlying continuous price bar index.

    Returns
    -------
    pd.Series
        The final sample weights for each event. The index is always
        timezone-aware and standardised to UTC, regardless of the input timezone.

    Raises
    ------
    ValueError
        If any non-null resolution timestamp satisfies ``t1 < t0``, or if
        ``returns`` contains ambiguous duplicate index entries that do not
        align to ``t1.index``.
    """
    if len(t1) == 0:
        return pd.Series(
            dtype=np.float64,
            index=pd.DatetimeIndex([], tz="UTC"),
            name="weight",
        )

    # Normalise both index (t0) and values (t1) to UTC via canonical panel primitive
    t1_utc = normalise_utc_timestamps(t1)
    t1_utc.index = normalise_utc_index(t1.index)
    t1_utc = t1_utc.dropna()
    if t1_utc.index.hasnans:
        t1_utc = t1_utc[t1_utc.index.notna()]

    if len(t1_utc) == 0:
        return pd.Series(
            dtype=np.float64,
            index=pd.DatetimeIndex([], tz="UTC"),
            name="weight",
        )

    # Ensure chronological order (stable sort preserves duplicate-timestamp order)
    t1_utc = t1_utc.sort_index(kind="mergesort")

    # Coerce all UTC DatetimeIndex objects to nanosecond resolution before .asi8
    # so mixed datetime64 units (s, ms, us, ns) never corrupt comparisons or searchsorted.
    t0_ns = t1_utc.index.as_unit("ns").asi8
    t1_ns = pd.DatetimeIndex(t1_utc).as_unit("ns").asi8

    # Reject inverted horizons (t1 < t0) in canonical nanosecond coordinates
    if np.any(t1_ns < t0_ns):
        raise ValueError(
            "t1 contains resolution timestamps strictly earlier than start timestamps (t1 < t0)."
        )

    if bar_index is not None and len(bar_index) > 0:
        b_idx = normalise_utc_index(bar_index).dropna()
    else:
        b_idx = None

    if b_idx is not None and len(b_idx) > 0:
        bars = np.sort(np.unique(b_idx.as_unit("ns").asi8))
    else:
        # Construct finest available discrete timeline from event boundaries
        bars = np.unique(np.concatenate([t0_ns, t1_ns]))

    # Half-open (t0, t1] concurrency on the discrete bar timeline
    start_idx = np.searchsorted(bars, t0_ns, side="right")
    end_idx = np.searchsorted(bars, t1_ns, side="right")

    # Ensure instantaneous single-bar events (t0 == t1) or sub-bar intervals
    # retain a non-zero 1-bar lifespan [s, s+1) on the discrete bar timeline
    instantaneous_mask = end_idx <= start_idx
    if np.any(instantaneous_mask):
        start_idx = np.where(
            instantaneous_mask, np.maximum(0, start_idx - 1), start_idx
        )
        end_idx = np.where(instantaneous_mask, start_idx + 1, end_idx)

    # 2. Fast Concurrency (c_t) via Difference Array
    diff = np.zeros(len(bars) + 1, dtype=np.float64)
    for s, e in zip(start_idx, end_idx):
        diff[s] += 1.0
        diff[min(e, len(bars))] -= 1.0

    c_t = np.cumsum(diff)[:-1]

    # 3. Point Uniqueness (1 / c_t)
    point_uniqueness = np.zeros_like(c_t, dtype=np.float64)
    np.divide(1.0, c_t, out=point_uniqueness, where=c_t > 0)

    # 4. Average Uniqueness per Sample (u_i) via O(1) prefix sums
    cum_u = np.insert(np.cumsum(point_uniqueness), 0, 0.0)

    u_i = np.zeros(len(t1_utc), dtype=np.float64)
    for i, (s, e) in enumerate(zip(start_idx, end_idx)):
        e_clipped = min(e, len(bars))
        count = max(1, e_clipped - s)
        if e_clipped > s:
            u_i[i] = (cum_u[e_clipped] - cum_u[s]) / count
        else:
            idx = min(s, len(point_uniqueness) - 1)
            u_i[i] = point_uniqueness[idx] if idx >= 0 else 1.0

    weights = pd.Series(u_i, index=t1_utc.index, name="weight")

    # 5. Optional causal return magnitude weighting (no [0, T] median leakage)
    if returns is not None:
        returns_utc = normalise_utc_index(returns)
        if returns_utc.index.is_unique:
            aligned_rets = returns_utc.reindex(t1_utc.index)
        elif len(returns_utc) == len(t1_utc) and returns_utc.index.as_unit("ns").equals(
            t1_utc.index.as_unit("ns")
        ):
            aligned_rets = pd.Series(
                returns_utc.to_numpy(dtype=np.float64), index=t1_utc.index
            )
        else:
            raise ValueError(
                "returns index contains duplicate timestamps that cannot be "
                "unambiguously aligned to t1."
            )

        abs_rets = aligned_rets.abs().fillna(0.0)
        weights = weights * abs_rets

    return weights
