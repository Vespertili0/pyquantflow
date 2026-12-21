"""
Shared multi-asset panel primitives for pyquantflow.

Provides deterministic, side-effect-free operations for:
- UTC timestamp and MultiIndex normalisation (``normalise_utc_index``)
- Chronological per-ticker dispatch without cross-ticker bleed (``apply_by_ticker``)
- Horizon-purged chronological train/test slicing (``slice_purged_train``)
- Fail-fast ``t1`` horizon alignment to feature matrices (``align_t1_to_X``)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, TypeVar, overload

import numpy as np
import pandas as pd

from .defaults import DEFAULT_DATETIME_LEVEL, DEFAULT_TICKER_LEVEL

FrameOrSeries = TypeVar("FrameOrSeries", pd.DataFrame, pd.Series)


def _reject_numeric_timestamp_values(values: pd.Index | pd.Series) -> None:
    """Reject numeric or boolean inputs that pandas would silently coerce to epoch ns."""
    if pd.api.types.is_bool_dtype(values.dtype) or pd.api.types.is_numeric_dtype(
        values.dtype
    ):
        raise TypeError(
            f"Expected datetime-like values for UTC normalisation, got numeric/bool dtype '{values.dtype}'."
        )
    if values.dtype == object:
        for val in values:
            if pd.isna(val):
                continue
            if isinstance(val, (bool, np.bool_, int, np.integer, float, np.floating)):
                raise TypeError(
                    f"Expected datetime-like value for UTC normalisation, got {type(val).__name__}: {val!r}"
                )


def normalise_utc_timestamp(value: object) -> pd.Timestamp:
    """
    Convert a scalar timestamp-like value to a UTC-aware ``pd.Timestamp``.

    Parameters
    ----------
    value : object
        Timestamp-like scalar (``str``, ``datetime``, ``pd.Timestamp``, or NA).

    Returns
    -------
    pd.Timestamp
        UTC-normalised timestamp, or ``pd.NaT`` when ``value`` is missing.

    Raises
    ------
    TypeError
        If ``value`` is a numeric or boolean scalar.
    """
    if pd.isna(value):
        return pd.NaT  # type: ignore[return-value]
    if isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)):
        raise TypeError(
            f"Expected datetime-like scalar for UTC normalisation, got {type(value).__name__}: {value!r}"
        )
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def normalise_utc_timestamps(values: pd.Series | pd.Index) -> pd.Series:
    """
    Normalise a Series or Index of timestamps to ``datetime64[ns, UTC]``,
    preserving ``NaT`` entries and index alignment.

    Parameters
    ----------
    values : pd.Series or pd.Index
        Input sequence of datetime-like values.

    Returns
    -------
    pd.Series
        UTC-normalised timestamp series aligned to ``values.index``.

    Raises
    ------
    TypeError
        If ``values`` is not a ``pd.Series``/``pd.Index`` or contains numeric
        or boolean elements.
    """
    if isinstance(values, pd.Series):
        idx = values.index
        name = values.name
        if len(values) == 0:
            return pd.Series(
                pd.DatetimeIndex([], tz="UTC"),
                index=idx,
                name=name,
                dtype="datetime64[ns, UTC]",
            )
        _reject_numeric_timestamp_values(values)
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            converted = values.dt.tz_convert("UTC")
        elif pd.api.types.is_datetime64_any_dtype(values.dtype):
            converted = values.dt.tz_localize("UTC")
        else:
            converted = pd.to_datetime(values, utc=True, format="mixed")
        return converted.rename(name)

    if isinstance(values, pd.Index):
        dt_idx = _normalise_single_index_to_utc(values)
        return pd.Series(dt_idx, index=values, name=values.name)

    raise TypeError(
        f"normalise_utc_timestamps expects a pd.Series or pd.Index, got {type(values).__name__}."
    )


def _normalise_single_index_to_utc(idx: pd.Index) -> pd.DatetimeIndex:
    """Normalise a non-MultiIndex to a UTC-aware ``pd.DatetimeIndex``."""
    if len(idx) == 0:
        return pd.DatetimeIndex([], tz="UTC", name=idx.name)
    _reject_numeric_timestamp_values(idx)
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is None:
            return idx.tz_localize("UTC")
        return idx.tz_convert("UTC")
    parsed = pd.to_datetime(idx, utc=True, format="mixed")
    return pd.DatetimeIndex(parsed, name=idx.name)


def _resolve_level_position(midx: pd.MultiIndex, level: str | int, label: str) -> int:
    """Resolve a MultiIndex level name or integer index, raising ValueError if absent."""
    if isinstance(level, int):
        if -midx.nlevels <= level < midx.nlevels:
            return level % midx.nlevels
        raise ValueError(
            f"MultiIndex level index {level} out of range for {midx.nlevels} levels."
        )
    if level in midx.names:
        return list(midx.names).index(level)
    raise ValueError(
        f"MultiIndex is missing required '{label}' level '{level}'. "
        f"Available levels: {list(midx.names)}."
    )


@overload
def normalise_utc_index(
    obj: pd.MultiIndex,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
) -> pd.MultiIndex: ...


@overload
def normalise_utc_index(
    obj: pd.Index,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
) -> pd.DatetimeIndex: ...


@overload
def normalise_utc_index(
    obj: FrameOrSeries,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
) -> FrameOrSeries: ...


def normalise_utc_index(
    obj: pd.Index | pd.DataFrame | pd.Series,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
) -> pd.Index | pd.DataFrame | pd.Series:
    """
    Deterministically normalise timestamps in an Index, MultiIndex level,
    Series, or DataFrame to UTC.

    Handles tz-naive DatetimeIndex, tz-aware DatetimeIndex (e.g.
    ``Australia/Sydney``, ``America/New_York``), mixed-offset DST object
    arrays (strings or Timestamp objects), and MultiIndex panels.

    Parameters
    ----------
    obj : pd.Index or pd.DataFrame or pd.Series
        Object whose index (or datetime MultiIndex level) is normalised to UTC.
    datetime_level : str or int, default "datetime"
        Name or position of the datetime level when ``obj`` has a ``MultiIndex``.

    Returns
    -------
    pd.Index or pd.DataFrame or pd.Series
        Copy/index of the same container type with UTC-normalised timestamps.

    Raises
    ------
    TypeError
        If ``obj`` is not a pandas Index, Series, or DataFrame.
    ValueError
        If ``datetime_level`` is missing from a ``MultiIndex``.
    """
    if isinstance(obj, pd.MultiIndex):
        dt_pos = _resolve_level_position(obj, datetime_level, "datetime")
        arrays = [obj.get_level_values(i) for i in range(obj.nlevels)]
        arrays[dt_pos] = _normalise_single_index_to_utc(arrays[dt_pos])
        return pd.MultiIndex.from_arrays(arrays, names=list(obj.names))

    if isinstance(obj, pd.Index):
        return _normalise_single_index_to_utc(obj)

    if isinstance(obj, (pd.DataFrame, pd.Series)):
        out = obj.copy()
        out.index = normalise_utc_index(obj.index, datetime_level=datetime_level)
        return out

    raise TypeError(
        f"normalise_utc_index expects a pandas Index, Series, or DataFrame; got {type(obj).__name__}."
    )


def apply_by_ticker(
    data: pd.DataFrame | pd.Series,
    func: Callable[[pd.DataFrame | pd.Series], pd.DataFrame | pd.Series],
    *,
    ticker_level: str | int = DEFAULT_TICKER_LEVEL,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
    sort_chronologically: bool = True,
    allow_duplicates: bool = False,
) -> pd.DataFrame | pd.Series:
    """
    Dispatch ``func`` independently and chronologically per ticker without
    cross-ticker bleed.

    Exceptions raised by ``func`` propagate immediately; this primitive never
    catches failures to fall back to 1D concatenation across tickers.

    Parameters
    ----------
    data : pd.DataFrame or pd.Series
        MultiIndex panel or single-asset datetime-indexed object.
    func : Callable
        Callback receiving a single-asset slice and returning a pandas
        ``DataFrame`` or ``Series``.
    ticker_level : str or int, default "ticker"
        Name or position of the ticker level in a ``MultiIndex``.
    datetime_level : str or int, default "datetime"
        Name or position of the datetime level in a ``MultiIndex``.
    sort_chronologically : bool, default True
        Sort each ticker slice and the concatenated output chronologically.
    allow_duplicates : bool, default False
        When ``False``, raise ``ValueError`` on duplicate index entries.

    Returns
    -------
    pd.DataFrame or pd.Series
        Reassembled output preserving original ``MultiIndex`` level names.

    Raises
    ------
    TypeError
        If ``data`` or callback return value is not a ``DataFrame`` or ``Series``.
    ValueError
        If required levels are missing/identical or duplicate timestamps exist.
    """
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        raise TypeError(
            f"apply_by_ticker expects a pd.DataFrame or pd.Series, got {type(data).__name__}."
        )

    if isinstance(data.index, pd.MultiIndex):
        tk_pos = _resolve_level_position(data.index, ticker_level, "ticker")
        dt_pos = _resolve_level_position(data.index, datetime_level, "datetime")
        if tk_pos == dt_pos:
            raise ValueError(
                "ticker_level and datetime_level must refer to distinct levels."
            )

        if len(data) == 0:
            return data.copy()

        orig_names = list(data.index.names)
        sub_dt_pos = dt_pos - 1 if tk_pos < dt_pos else dt_pos

        results: list[pd.DataFrame | pd.Series] = []
        for tk, group in data.groupby(level=tk_pos, sort=False):
            sub = group.droplevel(tk_pos)
            if not allow_duplicates and not sub.index.is_unique:
                raise ValueError(f"Duplicate index entries detected for ticker '{tk}'.")
            if sort_chronologically:
                if isinstance(sub.index, pd.MultiIndex):
                    sub = sub.sort_index(level=sub_dt_pos)
                else:
                    sub = sub.sort_index()

            res = func(sub)
            if not isinstance(res, (pd.DataFrame, pd.Series)):
                raise TypeError(
                    f"apply_by_ticker callback must return a pd.DataFrame or pd.Series, "
                    f"got {type(res).__name__} for ticker '{tk}'."
                )

            res = res.copy()
            if isinstance(res.index, pd.MultiIndex):
                remaining_arrays = [
                    res.index.get_level_values(i) for i in range(res.index.nlevels)
                ]
            else:
                remaining_arrays = [res.index]
            tk_array = np.full(len(res), tk, dtype=object)
            rebuilt_arrays = (
                remaining_arrays[:tk_pos] + [tk_array] + remaining_arrays[tk_pos:]
            )
            res.index = pd.MultiIndex.from_arrays(rebuilt_arrays, names=orig_names)
            results.append(res)

        combined = pd.concat(results, axis=0)
        return combined.sort_index() if sort_chronologically else combined

    # Single-asset path (requires DatetimeIndex)
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError(  # noqa: TRY004
            "apply_by_ticker requires a MultiIndex with ticker/datetime levels "
            "or a single-asset DatetimeIndex."
        )
    if not allow_duplicates and not data.index.is_unique:
        raise ValueError("Duplicate timestamps detected in single-asset index.")

    sub = data.sort_index() if sort_chronologically else data.copy()
    res = func(sub)
    if not isinstance(res, (pd.DataFrame, pd.Series)):
        raise TypeError(
            f"apply_by_ticker callback must return a pd.DataFrame or pd.Series, "
            f"got {type(res).__name__}."
        )
    return res


def align_t1_to_X(
    X: pd.DataFrame | pd.Series,
    t1: pd.Series | str | None,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
) -> pd.Series:
    """
    Align horizon resolution timestamps ``t1`` to the exact index of ``X`` in UTC.

    Fails fast with ``ValueError`` on non-unique or ambiguous indices rather
    than falling back to positional ``iloc[:len(X)]`` slicing.

    Parameters
    ----------
    X : pd.DataFrame or pd.Series
        Feature matrix or series defining the target alignment index.
    t1 : pd.Series or str or None
        Series of horizon timestamps, column name inside ``X``, or ``None``
        (which emits an all-``NaT`` UTC series).
    datetime_level : str or int, default "datetime"
        Datetime level name or position when aligning ``MultiIndex`` objects.

    Returns
    -------
    pd.Series
        UTC ``datetime64[ns, UTC]`` series named ``"t1"`` aligned to ``X.index``.

    Raises
    ------
    TypeError
        If ``X`` or ``t1`` has an unsupported type.
    KeyError
        If ``t1`` is a column name missing from ``X``.
    ValueError
        If indices are non-unique or incompatible for unambiguous alignment.
    """
    if not isinstance(X, (pd.DataFrame, pd.Series)):
        raise TypeError(
            f"X must be a pd.DataFrame or pd.Series, got {type(X).__name__}."
        )

    if t1 is None:
        return pd.Series(
            pd.NaT,
            index=X.index,
            dtype="datetime64[ns, UTC]",
            name="t1",
        )

    if isinstance(t1, str):
        if not isinstance(X, pd.DataFrame) or t1 not in X.columns:
            raise KeyError(f"Column '{t1}' not found in X.")
        aligned = normalise_utc_timestamps(X[t1])
        return aligned.rename("t1")

    if not isinstance(t1, pd.Series):
        raise TypeError(
            f"t1 must be a pd.Series, column name str, or None; got {type(t1).__name__}."
        )

    if not X.index.is_unique:
        raise ValueError(
            "X index must be unique; ambiguous duplicate index entries cannot be safely aligned."
        )
    if not t1.index.is_unique:
        raise ValueError(
            "t1 index must be unique; ambiguous duplicate index entries cannot be safely aligned."
        )

    t1_utc_vals = normalise_utc_timestamps(t1)

    if isinstance(X.index, pd.MultiIndex):
        dt_pos = _resolve_level_position(X.index, datetime_level, "datetime")
        if isinstance(t1.index, pd.MultiIndex):
            # Both MultiIndex: normalise datetime levels to UTC and align on full tuple key
            x_idx_norm = normalise_utc_index(X.index, datetime_level=dt_pos)
            t1_idx_norm = normalise_utc_index(t1.index, datetime_level=datetime_level)
            if t1_idx_norm.names != x_idx_norm.names:
                if set(t1_idx_norm.names) == set(x_idx_norm.names):
                    t1_idx_norm = t1_idx_norm.reorder_levels(list(x_idx_norm.names))
                else:
                    raise ValueError(
                        f"MultiIndex level names mismatch between X {list(x_idx_norm.names)} "
                        f"and t1 {list(t1_idx_norm.names)}."
                    )
            if not x_idx_norm.is_unique or not t1_idx_norm.is_unique:
                raise ValueError(
                    "Ambiguous duplicate keys detected after UTC index normalisation."
                )
            t1_reindexed = pd.Series(t1_utc_vals.values, index=t1_idx_norm).reindex(
                x_idx_norm
            )
            return pd.Series(
                t1_reindexed.values,
                index=X.index,
                dtype="datetime64[ns, UTC]",
                name="t1",
            )

        # MultiIndex X with single-level t1: broadcast by datetime level
        raw_times = _normalise_single_index_to_utc(X.index.get_level_values(dt_pos))
        t1_idx_utc = _normalise_single_index_to_utc(t1.index)
        if not t1_idx_utc.is_unique:
            raise ValueError(
                "Ambiguous duplicate timestamps in t1 index after UTC normalisation."
            )
        t1_broadcast = pd.Series(t1_utc_vals.values, index=t1_idx_utc).reindex(
            raw_times
        )
        return pd.Series(
            t1_broadcast.values,
            index=X.index,
            dtype="datetime64[ns, UTC]",
            name="t1",
        )

    # Single-level X
    if isinstance(t1.index, pd.MultiIndex):
        raise ValueError(  # noqa: TRY004
            "Cannot ambiguously align a MultiIndex t1 Series to a single-level X index."
        )

    def _try_utc_index(idx: pd.Index) -> pd.DatetimeIndex | None:
        if isinstance(idx, pd.DatetimeIndex):
            return _normalise_single_index_to_utc(idx)
        if len(idx) > 0 and (
            idx.dtype == object or pd.api.types.is_string_dtype(idx.dtype)
        ):
            try:
                return _normalise_single_index_to_utc(idx)
            except (TypeError, ValueError):
                return None
        return None

    if isinstance(X.index, pd.DatetimeIndex) or isinstance(t1.index, pd.DatetimeIndex):
        x_idx_utc = _normalise_single_index_to_utc(X.index)
        t1_idx_utc = _normalise_single_index_to_utc(t1.index)
    else:
        x_idx_utc = _try_utc_index(X.index)
        t1_idx_utc = _try_utc_index(t1.index)

    if x_idx_utc is not None and t1_idx_utc is not None:
        if not x_idx_utc.is_unique or not t1_idx_utc.is_unique:
            raise ValueError(
                "Ambiguous duplicate timestamps detected after UTC normalisation."
            )
        t1_reindexed = pd.Series(t1_utc_vals.values, index=t1_idx_utc).reindex(
            x_idx_utc
        )
        return pd.Series(
            t1_reindexed.values,
            index=X.index,
            dtype="datetime64[ns, UTC]",
            name="t1",
        )

    t1_reindexed = t1_utc_vals.reindex(X.index)
    return pd.Series(
        t1_reindexed.values,
        index=X.index,
        dtype="datetime64[ns, UTC]",
        name="t1",
    )


def slice_purged_train(
    df: pd.DataFrame,
    cutoff_date: str | pd.Timestamp,
    t1_col: str | None = "t1",
    *,
    t1: pd.Series | None = None,
    datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
    na_t1_policy: Literal["drop", "raise", "keep"] = "drop",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronologically split a panel or single-asset DataFrame at ``cutoff_date``
    while purging all training rows whose label horizon extends to or past
    ``cutoff_date``.

    Rules:

    - Training entries must satisfy ``dt < cutoff_date``.
    - Test entries satisfy ``dt >= cutoff_date``.
    - When horizon timestamps are active (via ``t1`` or ``t1_col``), training
      entries with ``t1 >= cutoff_date`` are purged. Rows with missing ``t1``
      (``NaT``) are governed by ``na_t1_policy`` (default ``"drop"``).
    - Raises ``ValueError`` if the required ``"datetime"`` index level is
      missing or if the purged training split is empty (never falls back to
      returning ``(df, df)``).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame indexed by ``DatetimeIndex`` or a ``MultiIndex``
        containing ``datetime_level``.
    cutoff_date : str or pd.Timestamp
        Chronological split boundary normalised to UTC.
    t1_col : str or None, default "t1"
        Horizon column name used for purging when ``t1`` is not passed explicitly.
        Set to ``None`` to disable horizon purging.
    t1 : pd.Series or None, default None
        Optional explicit horizon series aligned via ``align_t1_to_X``.
    datetime_level : str or int, default "datetime"
        Datetime level name or position for ``MultiIndex`` inputs.
    na_t1_policy : {"drop", "raise", "keep"}, default "drop"
        Policy governing training rows whose ``t1`` timestamp is ``NaT``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Pair ``(train_df, test_df)`` with horizon leakage purged from ``train_df``.

    Raises
    ------
    TypeError
        If ``df`` is not a ``pd.DataFrame``.
    KeyError
        If ``t1_col`` is specified but absent from ``df``.
    ValueError
        If ``na_t1_policy`` is invalid, ``datetime_level`` is missing, or the
        purged training partition is empty.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"slice_purged_train expects a pd.DataFrame, got {type(df).__name__}."
        )
    if na_t1_policy not in ("drop", "raise", "keep"):
        raise ValueError(
            f"na_t1_policy must be 'drop', 'raise', or 'keep'; got {na_t1_policy!r}."
        )

    if isinstance(df.index, pd.MultiIndex):
        dt_pos = _resolve_level_position(df.index, datetime_level, "datetime")
        dt_vals = _normalise_single_index_to_utc(df.index.get_level_values(dt_pos))
    elif isinstance(df.index, pd.DatetimeIndex):
        dt_vals = _normalise_single_index_to_utc(df.index)
    else:
        raise ValueError(  # noqa: TRY004
            "slice_purged_train requires a DatetimeIndex or a MultiIndex with a "
            f"'{datetime_level}' level; got {type(df.index).__name__}."
        )

    cutoff = normalise_utc_timestamp(cutoff_date)
    if pd.isna(cutoff):
        raise ValueError("cutoff_date cannot be NaT/None.")

    train_df = df.loc[dt_vals < cutoff].copy()
    test_df = df.loc[dt_vals >= cutoff].copy()

    t1_train: pd.Series | None = None
    if t1 is not None:
        t1_train = align_t1_to_X(train_df, t1, datetime_level=datetime_level)
    elif t1_col is not None:
        if t1_col not in df.columns:
            raise KeyError(
                f"Horizon column '{t1_col}' not found in DataFrame. "
                "Pass t1_col=None to disable horizon purging explicitly."
            )
        t1_train = normalise_utc_timestamps(train_df[t1_col])

    if t1_train is not None and len(train_df) > 0:
        is_na = t1_train.isna()
        if na_t1_policy == "raise" and is_na.any():
            raise ValueError(
                f"Training split contains {int(is_na.sum())} missing/NaT t1 timestamps."
            )
        if na_t1_policy == "drop":
            keep_mask = (~is_na) & (t1_train < cutoff)
        else:  # "keep"
            keep_mask = is_na | (t1_train < cutoff)
        train_df = train_df.loc[keep_mask].copy()

    if len(train_df) == 0:
        raise ValueError(
            f"Purged training split is empty for cutoff_date={cutoff.isoformat()}."
        )

    return train_df, test_df


__all__ = [
    "align_t1_to_X",
    "apply_by_ticker",
    "normalise_utc_index",
    "normalise_utc_timestamp",
    "normalise_utc_timestamps",
    "slice_purged_train",
]
