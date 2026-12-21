"""
Hypothesis composite strategies for property-based testing across pyquantflow.

Provides fast, in-memory generators for:
1. Synthetic OHLCV series (flatlines, ties, intrabar extremes, controlled drift).
2. Multi-asset panels with MultiIndex(['datetime', 'ticker']) and staggered listing dates.
3. Event horizon series (t1) spanning multi-bar intervals, back-to-back events,
   and instantaneous single-bar resolutions.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from hypothesis import strategies as st


@st.composite
def ohlcv_series(
    draw,
    min_bars: int = 30,
    max_bars: int = 100,
    regime: str | None = None,
    tz: str | None = "UTC",
    base_price: float = 100.0,
) -> pd.DataFrame:
    """
    Generate synthetic OHLCV DataFrame respecting physical bar constraints:
    Low <= min(Open, Close) <= max(Open, Close) <= High, all prices > 0.

    Parameters
    ----------
    draw : hypothesis.strategies.DrawFn
    min_bars : int, minimum number of bars.
    max_bars : int, maximum number of bars.
    regime : str, optional ('flatline', 'extremes', 'drift', 'random'). If None, sampled.
    tz : str or None, timezone for DatetimeIndex.
    base_price : float, starting price.
    """
    n_bars = draw(st.integers(min_value=min_bars, max_value=max_bars))
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz=tz)

    if regime is None:
        regime = draw(st.sampled_from(["flatline", "extremes", "drift", "ties"]))

    if regime == "flatline":
        # All bars strictly identical
        p = draw(st.floats(min_value=10.0, max_value=200.0))
        open_p = np.full(n_bars, p)
        high_p = np.full(n_bars, p)
        low_p = np.full(n_bars, p)
        close_p = np.full(n_bars, p)
        volume = np.full(n_bars, 1000.0)

    elif regime == "ties":
        # Stepped regimes with identical runs creating heavy ties
        n_steps = draw(st.integers(min_value=2, max_value=6))
        levels = draw(
            st.lists(
                st.floats(min_value=20.0, max_value=150.0),
                min_size=n_steps,
                max_size=n_steps,
            )
        )
        step_len = int(np.ceil(n_bars / n_steps))
        raw = np.repeat(levels, step_len)[:n_bars]
        open_p = raw.copy()
        high_p = raw * 1.005
        low_p = raw * 0.995
        close_p = raw.copy()
        volume = np.full(n_bars, 1000.0)

    elif regime == "extremes":
        # Base prices with deliberate intrabar spikes where High/Low breach limits
        # while Close recovers
        drift = draw(st.floats(min_value=-0.01, max_value=0.01))
        vol = draw(st.floats(min_value=0.005, max_value=0.02))
        increments = 1.0 + drift + vol * np.sin(np.linspace(0, 3 * np.pi, n_bars))
        close_p = base_price * np.cumprod(increments)
        open_p = np.roll(close_p, 1)
        open_p[0] = base_price

        # Extreme intrabar breaches
        high_mult = np.ones(n_bars)
        low_mult = np.ones(n_bars)
        spike_indices = draw(
            st.lists(
                st.integers(min_value=1, max_value=n_bars - 1),
                min_size=1,
                max_size=min(5, n_bars // 4),
                unique=True,
            )
        )
        for idx in spike_indices:
            high_mult[idx] = draw(st.floats(min_value=1.15, max_value=1.50))
            low_mult[idx] = draw(st.floats(min_value=0.50, max_value=0.85))

        high_p = np.maximum(open_p, close_p) * high_mult
        low_p = np.minimum(open_p, close_p) * low_mult
        volume = (
            np.random.default_rng(42).integers(500, 5000, size=n_bars).astype(float)
        )

    else:  # 'drift'
        annual_drift = draw(st.floats(min_value=-0.3, max_value=0.3))
        daily_drift = annual_drift / 252.0
        daily_vol = draw(st.floats(min_value=0.005, max_value=0.03))

        rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=100000)))
        returns = rng.normal(loc=daily_drift, scale=daily_vol, size=n_bars)
        close_p = base_price * np.exp(np.cumsum(returns))
        open_p = np.roll(close_p, 1)
        open_p[0] = base_price

        spread = np.abs(close_p) * daily_vol * 0.5
        high_p = np.maximum(open_p, close_p) + spread
        low_p = np.maximum(np.minimum(open_p, close_p) - spread, 1e-4)
        volume = rng.uniform(100.0, 10000.0, size=n_bars)

    df = pd.DataFrame(
        {
            "Open": open_p,
            "High": high_p,
            "Low": low_p,
            "Close": close_p,
            "Volume": volume,
        },
        index=dates,
    )
    return df


@st.composite
def multi_asset_panel(
    draw,
    tickers: Sequence[str] = ("AAA", "BBB", "CCC"),
    min_bars: int = 35,
    max_bars: int = 80,
    stagger: bool = True,
    tz: str | None = "UTC",
) -> pd.DataFrame:
    """
    Generate a multi-asset panel DataFrame indexed by MultiIndex(['datetime', 'ticker']).
    Supports staggered listing dates (IPO entry at varying timestamps).
    """
    n_bars = draw(st.integers(min_value=min_bars, max_value=max_bars))
    master_dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz=tz)

    dfs = []
    for i, tk in enumerate(tickers):
        if stagger and i > 0:
            offset = draw(st.integers(min_value=1, max_value=min(15, n_bars // 3)))
            tk_dates = master_dates[offset:]
        else:
            tk_dates = master_dates

        tk_n = len(tk_dates)
        base = draw(st.floats(min_value=20.0, max_value=120.0))
        vol = draw(st.floats(min_value=0.01, max_value=0.03))
        rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=100000)))
        returns = rng.normal(0.0005, vol, size=tk_n)
        close = base * np.exp(np.cumsum(returns))
        open_p = np.roll(close, 1)
        open_p[0] = base
        high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.02, size=tk_n))
        low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.02, size=tk_n))
        volume = rng.uniform(1000, 50000, size=tk_n)

        sub_df = pd.DataFrame(
            {
                "Open": open_p,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": volume,
                "ticker": tk,
                "datetime": tk_dates,
            }
        )
        dfs.append(sub_df)

    panel = pd.concat(dfs, ignore_index=True)
    panel = panel.set_index(["datetime", "ticker"]).sort_index()
    return panel


@st.composite
def event_horizon_series(
    draw,
    dates: pd.DatetimeIndex | None = None,
    min_events: int = 5,
    max_events: int = 25,
    pattern: str | None = None,
    tz: str | None = "UTC",
) -> tuple[pd.Series, pd.DatetimeIndex]:
    """
    Generate an event horizon series (t1) indexed by event start timestamps (t0).
    Supports:
    - 'multi_bar': standard horizons with t1 > t0.
    - 'back_to_back': strictly consecutive disjoint events where t1_{i} == t0_{i+1}.
    - 'instantaneous': single-bar event resolutions where t1 == t0.
    - 'mixed': combination of all patterns.

    Returns
    -------
    tuple of (t1_series, full_bar_index)
    """
    if dates is None:
        total_bars = draw(st.integers(min_value=max(min_events * 2, 40), max_value=100))
        dates = pd.date_range("2023-01-01", periods=total_bars, freq="1D", tz=tz)
    else:
        total_bars = len(dates)

    if pattern is None:
        pattern = draw(
            st.sampled_from(["multi_bar", "back_to_back", "instantaneous", "mixed"])
        )

    n_events = draw(
        st.integers(min_value=min_events, max_value=min(max_events, total_bars - 2))
    )

    if pattern == "back_to_back":
        # Strictly consecutive events: [t0, t1], [t1, t2], [t2, t3], ...
        step = draw(st.integers(min_value=1, max_value=3))
        selected_indices = np.arange(0, min(total_bars - step, n_events * step), step)
        t0_vals = dates[selected_indices]
        t1_vals = dates[selected_indices + step]
        t1 = pd.Series(t1_vals.values, index=t0_vals, name="t1")

    elif pattern == "instantaneous":
        # Instantaneous single-bar events: t1 == t0
        event_indices = np.sort(
            draw(
                st.lists(
                    st.integers(min_value=0, max_value=total_bars - 1),
                    min_size=n_events,
                    max_size=n_events,
                    unique=True,
                )
            )
        )
        t0_vals = dates[event_indices]
        t1 = pd.Series(t0_vals.values, index=t0_vals, name="t1")

    elif pattern == "multi_bar":
        # Multi-bar horizons with varying duration
        event_indices = np.sort(
            draw(
                st.lists(
                    st.integers(min_value=0, max_value=total_bars - 10),
                    min_size=n_events,
                    max_size=n_events,
                    unique=True,
                )
            )
        )
        horizons = draw(
            st.lists(
                st.integers(min_value=2, max_value=8),
                min_size=n_events,
                max_size=n_events,
            )
        )
        t0_vals = dates[event_indices]
        t1_vals = dates[np.minimum(event_indices + np.array(horizons), total_bars - 1)]
        t1 = pd.Series(t1_vals.values, index=t0_vals, name="t1")

    else:  # 'mixed'
        event_indices = np.sort(
            draw(
                st.lists(
                    st.integers(min_value=0, max_value=total_bars - 5),
                    min_size=n_events,
                    max_size=n_events,
                    unique=True,
                )
            )
        )
        horizons = draw(
            st.lists(
                st.integers(min_value=0, max_value=5),
                min_size=n_events,
                max_size=n_events,
            )
        )
        t0_vals = dates[event_indices]
        t1_vals = dates[np.minimum(event_indices + np.array(horizons), total_bars - 1)]
        t1 = pd.Series(t1_vals.values, index=t0_vals, name="t1")

    return t1, dates


@st.composite
def mixed_tz_panel(
    draw,
    min_bars: int = 25,
    max_bars: int = 75,
    include_naive: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Generate a ticker-keyed dict of OHLCV DataFrames across heterogeneous
    timezones (including DST-observing zones and optional tz-naive frames)
    with staggered listing dates.
    """
    tz_choices: list[str | None] = [
        "Australia/Sydney",
        "America/New_York",
        "Europe/London",
        "UTC",
    ]
    if include_naive:
        tz_choices.append(None)

    n_tickers = draw(st.integers(min_value=2, max_value=4))
    n_bars = draw(st.integers(min_value=min_bars, max_value=max_bars))
    selected_tzs = draw(
        st.lists(
            st.sampled_from(tz_choices),
            min_size=n_tickers,
            max_size=n_tickers,
        )
    )

    data_map: dict[str, pd.DataFrame] = {}
    for i, tz in enumerate(selected_tzs):
        stagger_days = (
            draw(st.integers(min_value=1, max_value=min(20, n_bars // 2)))
            if i > 0
            else 0
        )
        start_ts = pd.Timestamp("2023-02-15") + pd.Timedelta(days=stagger_days)
        tk_bars = max(10, n_bars - stagger_days)
        dates = pd.date_range(start_ts, periods=tk_bars, freq="1D", tz=tz)

        rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=100_000)))
        base = draw(st.floats(min_value=20.0, max_value=200.0))
        rets = rng.normal(0.0003, 0.015, size=tk_bars)
        close = base * np.exp(np.cumsum(rets))
        open_p = np.roll(close, 1)
        open_p[0] = base
        high = np.maximum(open_p, close) * (
            1.0 + rng.uniform(0.001, 0.02, size=tk_bars)
        )
        low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.02, size=tk_bars))
        volume = rng.uniform(1000.0, 50000.0, size=tk_bars)

        data_map[f"SYM_{i}"] = pd.DataFrame(
            {
                "Open": open_p,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": volume,
            },
            index=dates,
        )

    return data_map


@st.composite
def non_unique_index_frame(
    draw,
    min_rows: int = 6,
    max_rows: int = 30,
    multi_index: bool | None = None,
) -> pd.DataFrame:
    """
    Generate a DataFrame guaranteed to contain at least one duplicated index
    entry (either flat DatetimeIndex or MultiIndex(['datetime', 'ticker'])).
    """
    n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))
    if multi_index is None:
        multi_index = draw(st.booleans())

    base_dates = pd.date_range("2023-01-01", periods=n_rows, freq="1D", tz="UTC")
    dup_src = draw(st.integers(min_value=0, max_value=n_rows - 2))
    dup_dst = draw(st.integers(min_value=dup_src + 1, max_value=n_rows - 1))

    dates_list = list(base_dates)
    dates_list[dup_dst] = dates_list[dup_src]

    if multi_index:
        tickers = ["AAA"] * n_rows
        idx: pd.Index = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(dates_list), tickers],
            names=["datetime", "ticker"],
        )
    else:
        idx = pd.DatetimeIndex(dates_list, name="datetime")

    return pd.DataFrame(
        {
            "f1": np.linspace(0.0, 1.0, n_rows),
            "Close": 100.0 + np.arange(n_rows, dtype=np.float64),
        },
        index=idx,
    )


@st.composite
def interior_nan_ohlcv(
    draw,
    min_bars: int = 25,
    max_bars: int = 80,
    tz: str | None = "UTC",
) -> pd.DataFrame:
    """
    Generate an OHLCV DataFrame with valid leading and trailing bars and at
    least one interior NaN gap.
    """
    df = draw(ohlcv_series(min_bars=min_bars, max_bars=max_bars, regime="drift", tz=tz))
    df = df.copy()
    n_bars = len(df)
    n_holes = draw(st.integers(min_value=1, max_value=min(5, max(1, n_bars // 6))))
    hole_positions = draw(
        st.lists(
            st.integers(min_value=2, max_value=n_bars - 3),
            min_size=n_holes,
            max_size=n_holes,
            unique=True,
        )
    )
    for pos in hole_positions:
        df.iloc[pos, df.columns.get_loc("Close")] = np.nan
        if draw(st.booleans()):
            df.iloc[pos, df.columns.get_loc("High")] = np.nan
            df.iloc[pos, df.columns.get_loc("Low")] = np.nan
    return df


@st.composite
def extreme_vol_ohlcv(
    draw,
    min_bars: int = 25,
    max_bars: int = 80,
    allow_inverted_hl: bool = False,
    tz: str | None = "UTC",
) -> pd.DataFrame:
    """
    Generate an extreme-volatility OHLCV DataFrame with large jump shocks
    (capable of driving rolling volatility > 1.0) while keeping Close > 0.
    """
    n_bars = draw(st.integers(min_value=min_bars, max_value=max_bars))
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz=tz)
    rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=100_000)))
    vol = draw(st.floats(min_value=0.15, max_value=0.60))

    # Log-normal extreme shocks keep Close strictly positive
    log_rets = rng.normal(0.0, vol, size=n_bars)
    # Inject at least one massive jump shock
    shock_idx = draw(st.integers(min_value=2, max_value=n_bars - 2))
    log_rets[shock_idx] = draw(st.sampled_from([-1.5, 1.5, -2.0, 2.0]))
    close = np.maximum(100.0 * np.exp(np.cumsum(log_rets)), 1e-3)
    open_p = np.roll(close, 1)
    open_p[0] = 100.0
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.01, 0.25, size=n_bars))
    low = np.maximum(
        np.minimum(open_p, close) * (1.0 - rng.uniform(0.01, 0.25, size=n_bars)),
        1e-4,
    )
    if allow_inverted_hl and draw(st.booleans()):
        inv_idx = draw(st.integers(min_value=1, max_value=n_bars - 1))
        high[inv_idx], low[inv_idx] = low[inv_idx] * 0.9, high[inv_idx] * 1.1

    volume = rng.uniform(100.0, 50000.0, size=n_bars)
    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


@st.composite
def quant_dataset_strategy(
    draw,
    min_samples: int = 8,
    max_samples: int = 40,
    multi_asset: bool | None = None,
):
    """
    Generate a valid, immutable ``QuantDataset`` across all three
    ``LabelSchema`` variants (``binary``, ``signed_ternary``,
    ``ordinal_ternary``) with aligned UTC ``t1`` and non-negative finite
    ``sample_weight``.
    """
    from pyquantflow.core import LabelSchema, QuantDataset

    schema = draw(
        st.sampled_from(
            [
                LabelSchema.BINARY,
                LabelSchema.SIGNED_TERNARY,
                LabelSchema.ORDINAL_TERNARY,
            ]
        )
    )
    if multi_asset is None:
        multi_asset = draw(st.booleans())

    n_days = draw(st.integers(min_value=min_samples, max_value=max_samples))
    dates = pd.date_range("2023-01-01", periods=n_days, freq="1D", tz="UTC")
    if multi_asset:
        idx: pd.Index = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        dt_vals = idx.get_level_values("datetime")
    else:
        idx = dates
        dt_vals = dates

    n = len(idx)
    rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=100_000)))
    n_feats = draw(st.integers(min_value=1, max_value=4))
    X = pd.DataFrame(
        {f"feat_{i}": rng.normal(0.0, 1.0, size=n) for i in range(n_feats)},
        index=idx,
    )

    allowed = sorted(schema.allowed_values)
    y_vals = rng.choice(allowed, size=n)
    y = pd.Series(y_vals, index=idx, name="target")

    horizon = draw(st.integers(min_value=1, max_value=5))
    t1 = pd.Series(dt_vals + pd.Timedelta(days=horizon), index=idx, name="t1")
    w = pd.Series(rng.uniform(0.0, 2.0, size=n), index=idx, name="sample_weight")

    return QuantDataset(X=X, y=y, t1=t1, sample_weight=w, label_schema=schema)
