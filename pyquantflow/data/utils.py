"""Shared utility helpers for multi-asset panel restructuring, alignment, and indicators."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from pyquantflow.core.panel import normalise_utc_index, normalise_utc_timestamps


def pipe_indicator(
    df: pd.DataFrame, indicator, input_map, output_names, **kwargs
) -> pd.DataFrame:
    """
    A pandas ``pipe``-compatible helper to calculate indicators and inject them
    back into a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input OHLCV or feature DataFrame (not mutated in place).
    indicator : callable
        Indicator function (e.g. ``ICHIMOKU``, ``ROGERSATCHELL``, or ``talib.RSI``).
    input_map : dict or list or tuple
        - If ``dict``: maps function keyword arguments to DataFrame column names
          (e.g. ``{"high": "High", "low": "Low"}``).
        - If ``list`` or ``tuple``: maps positional function arguments to
          DataFrame column names (e.g. ``["Close"]``).
    output_names : str or list[str | None]
        Column name(s) for the resulting outputs. When ``indicator`` returns a
        tuple, provide a list matching the tuple length; use ``None`` to skip
        specific return positions.
    **kwargs
        Static keyword arguments forwarded to ``indicator`` (e.g. ``timeperiod=14``).

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` containing the newly computed indicator columns.

    Raises
    ------
    TypeError
        If ``input_map`` is not a ``dict``, ``list``, or ``tuple``.
    ValueError
        If a returned ``pd.Series`` index does not match ``df.index`` or if
        ``output_names`` length mismatches the returned tuple.
    """
    df = df.copy()

    if isinstance(input_map, dict):
        data_inputs = {arg: df[col] for arg, col in input_map.items()}
        full_kwargs = {**data_inputs, **kwargs}
        results = indicator(**full_kwargs)
    elif isinstance(input_map, (list, tuple)):
        pos_inputs = [df[col] for col in input_map]
        results = indicator(*pos_inputs, **kwargs)
    else:
        raise TypeError("input_map must be a dict or list/tuple.")

    if not isinstance(results, tuple):
        results = (results,)

    if isinstance(output_names, str):
        output_names = [output_names]

    for name, data in zip(output_names, results, strict=True):
        if name is not None and data is not None:
            if isinstance(data, pd.Series) and not data.index.equals(df.index):
                raise ValueError(
                    f"Indicator output '{name}' Series index ({type(data.index).__name__}) "
                    f"does not align with target DataFrame index ({type(df.index).__name__})."
                )
            df[name] = data

    return df


def restructure_map_2_multiasset_df(
    df_dict: dict[str, pd.DataFrame], key_column_name: str = "ticker"
) -> pd.DataFrame:
    """
    Merge a dictionary of per-ticker DataFrames into a single UTC-normalised
    ``MultiIndex(['datetime', key_column_name])`` DataFrame without premature
    row dropping across unrelated columns.

    Parameters
    ----------
    df_dict : dict[str, pd.DataFrame]
        Mapping from asset identifier keys to asset DataFrames.
    key_column_name : str, default="ticker"
        Name of the asset identifier index level.

    Returns
    -------
    pd.DataFrame
        Combined MultiIndex DataFrame canonically normalised to UTC.
    """
    if not df_dict:
        return pd.DataFrame()

    dfs_to_concat: list[pd.DataFrame] = []

    for key, df in df_dict.items():
        temp_df = df.copy()
        temp_df.index = normalise_utc_index(temp_df.index)
        temp_df.index.name = "datetime"
        temp_df[key_column_name] = key
        dfs_to_concat.append(temp_df)

    final_df = pd.concat(dfs_to_concat).reset_index()

    if "index" in final_df.columns and "datetime" not in final_df.columns:
        final_df = final_df.rename(columns={"index": "datetime"})

    final_df["datetime"] = normalise_utc_timestamps(final_df["datetime"])
    final_df = final_df.dropna(subset=["datetime"])

    return final_df.set_index(["datetime", key_column_name]).sort_index()


def align_and_ffill_multiasset(
    df: pd.DataFrame,
    time_level: str = "datetime",
    ticker_level: str = "ticker",
    max_ffill: int | None = 5,
    volume_cols: Sequence[str] = ("Volume", "volume"),
) -> pd.DataFrame:
    """
    Align a multi-asset DataFrame to a timestamp × ticker grid and causally
    forward-fill non-volume columns per ticker up to ``max_ffill`` bars.

    Pre-IPO timestamps before a ticker's first observation are never backfilled,
    halted/delisted gaps beyond ``max_ffill`` are dropped rather than extended
    indefinitely, volume columns are set to ``0.0`` on newly introduced gap
    bars instead of fabricating phantom liquidity by forward-filling, and
    ``Open``/``High``/``Low`` on gap-filled bars are flattened to the
    forward-filled ``Close`` (when present) so halted bars do not retain the
    prior session's intraday range.

    Parameters
    ----------
    df : pd.DataFrame
        Multi-asset panel DataFrame indexed by ``(time_level, ticker_level)``.
    time_level : str, default "datetime"
        Name of the datetime index level.
    ticker_level : str, default "ticker"
        Name of the asset identifier index level.
    max_ffill : int or None, default 5
        Maximum consecutive missing bars to forward-fill per ticker (``None``
        for unbounded fill).
    volume_cols : Sequence[str], default ("Volume", "volume")
        Column names treated as volume and zero-filled on synthetic gap bars.

    Returns
    -------
    pd.DataFrame
        Aligned and sorted multi-asset DataFrame.

    Raises
    ------
    ValueError
        If ``max_ffill`` is negative.
    """
    if max_ffill is not None and max_ffill < 0:
        raise ValueError(f"max_ffill must be non-negative or None, got {max_ffill}.")

    if df.empty:
        return df.copy()

    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise ValueError(
            "align_and_ffill_multiasset requires a 2-level MultiIndex "
            f"with '{time_level}' and '{ticker_level}'."
        )
    if not {time_level, ticker_level}.issubset(set(df.index.names)):
        raise ValueError(
            f"MultiIndex must contain levels '{time_level}' and '{ticker_level}'; "
            f"got {list(df.index.names)}."
        )

    work = df.copy()
    if list(work.index.names) != [time_level, ticker_level]:
        work = work.reorder_levels([time_level, ticker_level])

    time_vals = work.index.get_level_values(time_level)
    if not isinstance(time_vals, pd.DatetimeIndex):
        work = normalise_utc_index(work, datetime_level=time_level)
        time_vals = work.index.get_level_values(time_level)

    sorted_times = time_vals.unique().sort_values()
    unique_tickers = work.index.get_level_values(ticker_level).unique()
    full_index = pd.MultiIndex.from_product(
        [sorted_times, unique_tickers],
        names=[time_level, ticker_level],
    )

    observed_mask = pd.Series(True, index=work.index).reindex(
        full_index, fill_value=False
    )

    aligned = work.reindex(full_index).sort_index(level=[ticker_level, time_level])
    observed_sorted = observed_mask.reindex(aligned.index, fill_value=False)

    volume_set = set(volume_cols)
    vol_cols = [c for c in aligned.columns if c in volume_set]
    non_vol_cols = [c for c in aligned.columns if c not in volume_set]

    if non_vol_cols:
        if max_ffill is None:
            aligned[non_vol_cols] = (
                aligned[non_vol_cols].groupby(level=ticker_level).ffill()
            )
        elif max_ffill > 0:
            aligned[non_vol_cols] = (
                aligned[non_vol_cols].groupby(level=ticker_level).ffill(limit=max_ffill)
            )
        valid_rows = aligned[non_vol_cols].notna().any(axis=1)
    else:
        valid_rows = observed_sorted & aligned[vol_cols].notna().any(axis=1)

    filled_gap_mask = valid_rows & (~observed_sorted)
    if filled_gap_mask.any():
        if vol_cols:
            aligned.loc[filled_gap_mask, vol_cols] = 0.0

        close_col = next(
            (c for c in ("Close", "close") if c in aligned.columns),
            None,
        )
        if close_col is not None:
            ohl_cols = [
                c
                for c in aligned.columns
                if c in ("Open", "High", "Low", "open", "high", "low")
            ]
            for col in ohl_cols:
                aligned.loc[filled_gap_mask, col] = aligned.loc[
                    filled_gap_mask, close_col
                ]

    aligned = aligned.loc[valid_rows]
    return aligned.sort_index(level=[time_level, ticker_level])


def generate_ema_ribbon_names(prefix: str = "EMAR", M: int = 10) -> list[str]:
    """
    Generate dynamic column headers for the ``EMA_RIBBON`` feature outputs.

    Parameters
    ----------
    prefix : str, default "EMAR"
        Column name prefix applied to every ribbon feature.
    M : int, default 10
        Number of EMA periods supplied to ``EMA_RIBBON``.

    Returns
    -------
    list[str]
        Ordered column names matching the tuple returned by ``EMA_RIBBON``.
    """
    names = [f"{prefix}_RS_VOL"]
    names.extend([f"{prefix}_MICRO_{i}v{i + 1}" for i in range(1, M)])
    names.append(f"{prefix}_MACRO")
    names.extend(
        [
            f"{prefix}_STD",
            f"{prefix}_SKEW",
            f"{prefix}_KURT",
            f"{prefix}_CONSENSUS_RANK",
        ]
    )
    names.extend([f"{prefix}_VELOCITY_{i}v{i + 1}" for i in range(1, M)])
    return names


def safe_stack(df: pd.DataFrame, level: str = "ticker") -> pd.Series | pd.DataFrame:
    """
    Safely stack a DataFrame level across pandas versions while retaining
    missing cold-start values without triggering ``FutureWarning``.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with multi-level columns.
    level : str, default "ticker"
        Column level name to stack into the row index.

    Returns
    -------
    pd.Series or pd.DataFrame
        Stacked pandas object preserving ``NaN`` cold-start rows.
    """
    try:
        return df.stack(level=level, future_stack=True)
    except TypeError:
        return df.stack(level=level, dropna=False)
