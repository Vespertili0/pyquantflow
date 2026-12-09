"""
Offline Deterministic Synthetic Analytical Oracles (A–F) for pyquantflow.

Frozen read-only foundation for Waves 1–3 parallel workers. Every oracle
encodes a closed-form mathematical fixture with zero disk, SQLite DB, or
network access.

Oracles
-------
- Oracle A: Intrabar Triple-Barrier SL wick recovery & extreme high-vol negative-SL fixture.
- Oracle B: Zero-vol flatline (50 bars), hand-solved step-shock CUSUM, and
  6-bar exact half-open (t0, t1] concurrency grid (u = [1.0, 0.75, 0.50]).
- Oracle C: Noiseless linear ramp (100 + 0.5*t), binomial FFD identity,
  alternating bid-ask bounce (100, 101, 100, 101), High < Low, interior NaNs,
  and short T=200 series.
- Oracle D: 2-ticker panel with known 5-day horizon [t0, t0+5d], binary {0, 1},
  signed {-1, 0, +1}, ternary {0, 1, 2}, and single-class [0] degenerate fixtures.
- Oracle E: Mixed-timezone staggered panel (Australia/Sydney + America/New_York
  listing 30d later) & Simpson's paradox Dollar-PnL Profit Factor fixture.
- Oracle F: Mocked 2-for-1 corporate-action split seam ([200, 202, 204] followed
  by adjusted overlap [102, 103]).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pyquantflow.core import LabelSchema, QuantDataset


# =====================================================================
# Oracle A — Triple Barrier Intrabar Realism & Extreme Volatility
# =====================================================================
@dataclass(frozen=True)
class IntrabarSLWickOracle:
    """6-bar intrabar SL wick recovery fixture (Close_0=100, sl=95, Low_1=94, Close_1=102)."""

    ohlcv: pd.DataFrame
    sl_series: pd.Series
    tp_series: pd.Series
    tp_mult: float
    horizon: int
    expected_label: int
    expected_t1: pd.Timestamp
    expected_fill_price: float
    expected_barrier_return: float
    buggy_close_to_close_return: float


@dataclass(frozen=True)
class ExtremeHighVolSLOracle:
    """High-volatility OHLCV series where naive arithmetic SL drops below zero."""

    ohlcv: pd.DataFrame
    vol_span: int
    pt_mult: float
    sl_mult: float
    horizon: int


def oracle_a_intrabar_sl_wick_recovery() -> IntrabarSLWickOracle:
    """
    Build a 6-bar fixture where bar 1's Low (94.0) breaches SL (95.0)
    before Close recovers to 102.0.

    Analytical truth for bar 0 (entry Close = 100.0):
    - Label = 0 (Stop-Loss hit on bar 1)
    - t1 = bar 1 timestamp
    - Barrier fill price = 95.0 -> barrier return = -0.05 (not +0.02 close-to-close)
    """
    dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 102.0, 102.0, 102.0, 102.0],
            "High": [100.5, 103.0, 103.0, 103.0, 103.0, 103.0],
            "Low": [99.5, 94.0, 101.0, 101.0, 101.0, 101.0],
            "Close": [100.0, 102.0, 102.0, 102.0, 102.0, 102.0],
            "Volume": [1000.0] * 6,
        },
        index=dates,
    )
    sl_series = pd.Series(95.0, index=dates, name="sl")
    tp_series = pd.Series(110.0, index=dates, name="tp")

    return IntrabarSLWickOracle(
        ohlcv=ohlcv,
        sl_series=sl_series,
        tp_series=tp_series,
        tp_mult=2.0,
        horizon=4,
        expected_label=0,
        expected_t1=dates[1],
        expected_fill_price=95.0,
        expected_barrier_return=(95.0 / 100.0) - 1.0,
        buggy_close_to_close_return=(102.0 / 100.0) - 1.0,
    )


def oracle_a_extreme_high_vol_negative_sl() -> ExtremeHighVolSLOracle:
    """
    Build a 25-bar extreme-volatility series whose EWMA(span=5) return volatility
    exceeds 1.0, driving naive arithmetic ``Close * (1 - vol * sl_mult)`` negative.
    """
    dates = pd.date_range("2023-01-01", periods=25, freq="1D", tz="UTC")
    close = np.array(
        [
            100.0,
            102.0,
            98.0,
            101.0,
            99.0,
            25.0,
            120.0,
            20.0,
            150.0,
            30.0,
            110.0,
            108.0,
            105.0,
            107.0,
            109.0,
            111.0,
            110.0,
            112.0,
            113.0,
            115.0,
            114.0,
            116.0,
            117.0,
            118.0,
            120.0,
        ],
        dtype=np.float64,
    )
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) * 1.02
    low = np.minimum(open_p, close) * 0.98
    ohlcv = pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(len(dates), 5000.0),
        },
        index=dates,
    )
    return ExtremeHighVolSLOracle(
        ohlcv=ohlcv,
        vol_span=5,
        pt_mult=1.0,
        sl_mult=1.0,
        horizon=5,
    )


# =====================================================================
# Oracle B — Flatline, Step-Shock CUSUM & Half-Open Concurrency Grid
# =====================================================================
@dataclass(frozen=True)
class StepShockCusumOracle:
    """Hand-solved 5-bar symmetric CUSUM fixture ([+0.02, +0.03, -0.06, +0.01, +0.04], h=0.04)."""

    returns: pd.Series
    threshold: float
    expected_events: pd.DatetimeIndex
    expected_bitmask: list[bool]


@dataclass(frozen=True)
class ConcurrencyGridOracle:
    """
    6-bar exact half-open (t0, t1] concurrency grid yielding u = [1.0, 0.75, 0.50].

    Intervals on bars [d0, d1, d2, d3, d4, d5]:
    - Event 0: (d0, d2] -> {d1, d2}, c = [1, 1] -> u_0 = 1.00
    - Event 1: (d2, d4] -> {d3, d4}, c = [1, 2] -> u_1 = (1 + 0.5) / 2 = 0.75
    - Event 2: (d3, d4] -> {d4},     c = [2]    -> u_2 = 0.50
    """

    bar_index: pd.DatetimeIndex
    t1: pd.Series
    expected_concurrency: list[int]
    expected_uniqueness: list[float]


def oracle_b_zero_vol_flatline(n_bars: int = 50, price: float = 100.0) -> pd.DataFrame:
    """50-bar strictly constant OHLCV flatline with identically zero volatility."""
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    return pd.DataFrame(
        {
            "Open": np.full(n_bars, price, dtype=np.float64),
            "High": np.full(n_bars, price, dtype=np.float64),
            "Low": np.full(n_bars, price, dtype=np.float64),
            "Close": np.full(n_bars, price, dtype=np.float64),
            "Volume": np.full(n_bars, 1000.0, dtype=np.float64),
        },
        index=dates,
    )


def oracle_b_step_shock_cusum() -> StepShockCusumOracle:
    """
    Hand-solved step-shock CUSUM sequence:
    r = [+0.02, +0.03, -0.06, +0.01, +0.04], h = 0.04.

    Trace:
    - t=0 (+0.02): s_pos=0.02, s_neg=0.00 -> False
    - t=1 (+0.03): s_pos=0.05 >= 0.04 -> True (reset s_pos=s_neg=0)
    - t=2 (-0.06): s_neg=-0.06 <= -0.04 -> True (reset s_pos=s_neg=0)
    - t=3 (+0.01): s_pos=0.01, s_neg=0.00 -> False
    - t=4 (+0.04): s_pos=0.05 >= 0.04 -> True (reset)
    """
    dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
    returns = pd.Series([0.02, 0.03, -0.06, 0.01, 0.04], index=dates, name="ret")
    bitmask = [False, True, True, False, True]
    expected_events = pd.DatetimeIndex([dates[1], dates[2], dates[4]])
    return StepShockCusumOracle(
        returns=returns,
        threshold=0.04,
        expected_events=expected_events,
        expected_bitmask=bitmask,
    )


def oracle_b_half_open_concurrency_grid() -> ConcurrencyGridOracle:
    """6-bar exact half-open (t0, t1] concurrency grid with analytical u = [1.0, 0.75, 0.50]."""
    bars = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
    t1 = pd.Series(
        [bars[2], bars[4], bars[4]],
        index=pd.DatetimeIndex([bars[0], bars[2], bars[3]]),
        name="t1",
    )
    return ConcurrencyGridOracle(
        bar_index=bars,
        t1=t1,
        expected_concurrency=[0, 1, 1, 1, 2, 0],
        expected_uniqueness=[1.0, 0.75, 0.50],
    )


# =====================================================================
# Oracle C — Econometric, FFD, Microstructure & Data-Quality Fixtures
# =====================================================================
@dataclass(frozen=True)
class BinomialFFDOracle:
    """Closed-form binomial FFD weights and exact convolved output."""

    series: pd.Series
    d: float
    thres: float
    weights: np.ndarray
    expected_ffd: pd.Series


def binomial_ffd_weights(d: float, thres: float = 1e-2) -> np.ndarray:
    """Exact binomial expansion weights w_k = -w_{k-1} * (d - k + 1) / k truncated at |w_k| < thres."""
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    return np.array(w, dtype=np.float64)


def oracle_c_linear_ramp(n_bars: int = 100) -> pd.Series:
    """Noiseless linear ramp x_t = 100.0 + 0.5 * t."""
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    vals = 100.0 + 0.5 * np.arange(n_bars, dtype=np.float64)
    return pd.Series(vals, index=dates, name="Close")


def oracle_c_binomial_ffd_identity(
    n_bars: int = 60, d: float = 0.5, thres: float = 1e-2
) -> BinomialFFDOracle:
    """Deterministic series with exact analytical binomial FFD convolution values."""
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    vals = (
        100.0
        + 0.5 * np.arange(n_bars, dtype=np.float64)
        + np.sin(np.arange(n_bars, dtype=np.float64) * 0.3)
    )
    series = pd.Series(vals, index=dates, name="Close")
    weights = binomial_ffd_weights(d=d, thres=thres)
    conv = np.convolve(vals, weights, mode="full")[:n_bars]
    cutoff = min(n_bars, len(weights) - 1)
    conv[:cutoff] = np.nan
    expected = pd.Series(conv, index=dates, name=f"frac_diff_{d}")
    return BinomialFFDOracle(
        series=series,
        d=d,
        thres=thres,
        weights=weights,
        expected_ffd=expected,
    )


def oracle_c_bid_ask_bounce(n_bars: int = 100) -> pd.DataFrame:
    """Alternating bid-ask bounce (100, 101, 100, 101, ...) with ACF1 ≈ -1.0."""
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    close = np.where(np.arange(n_bars) % 2 == 0, 100.0, 101.0).astype(np.float64)
    return pd.DataFrame(
        {
            "Open": close.copy(),
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": np.full(n_bars, 2000.0),
        },
        index=dates,
    )


def oracle_c_high_below_low(n_bars: int = 40) -> pd.DataFrame:
    """Corrupted OHLCV fixture containing deliberate High < Low bars."""
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    close = 100.0 + np.linspace(0.0, 10.0, n_bars)
    high = close + 1.0
    low = close - 1.0
    # Deliberately invert High < Low on selected interior bars
    for idx in (5, 15, 25):
        high[idx] = close[idx] - 2.0
        low[idx] = close[idx] + 2.0
    return pd.DataFrame(
        {
            "Open": close.copy(),
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(n_bars, 1500.0),
        },
        index=dates,
    )


def oracle_c_interior_nans(n_bars: int = 80) -> pd.DataFrame:
    """OHLCV fixture with finite endpoints and interior NaN holes."""
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    close = 100.0 + 0.25 * np.arange(n_bars, dtype=np.float64)
    df = pd.DataFrame(
        {
            "Open": close.copy(),
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(n_bars, 1000.0),
        },
        index=dates,
    )
    df.iloc[[20, 21, 50], df.columns.get_loc("Close")] = np.nan
    df.iloc[[20, 50], df.columns.get_loc("High")] = np.nan
    df.iloc[[21, 50], df.columns.get_loc("Low")] = np.nan
    return df


def oracle_c_short_t200_series(seed: int = 42) -> pd.DataFrame:
    """Deterministic short T=200 OHLCV series for warm-up and long-window tests."""
    n_bars = 200
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.0004, scale=0.015, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = 100.0
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.002, 0.015, size=n_bars))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.002, 0.015, size=n_bars))
    volume = rng.uniform(1000.0, 25000.0, size=n_bars)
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


# =====================================================================
# Oracle D — 2-Ticker 5-Day Horizon & All Label Schemas + Degenerate [0]
# =====================================================================
@dataclass(frozen=True)
class TwoTickerSchemaBundle:
    """2-ticker MultiIndex panel fixtures with known 5-day horizon across all schemas."""

    binary: QuantDataset
    signed_ternary: QuantDataset
    ordinal_ternary: QuantDataset
    single_class_zero: QuantDataset
    horizon_days: int = 5


def oracle_d_two_ticker_label_schemas(n_days: int = 60) -> TwoTickerSchemaBundle:
    """
    Deterministic 2-ticker panel (AAA, BBB) with exact 5-day horizon [t0, t0+5d]
    across binary {0, 1}, signed {-1, 0, +1}, ordinal ternary {0, 1, 2}, and
    single-class [0] degenerate QuantDataset instances.
    """
    dates = pd.date_range("2023-01-01", periods=n_days, freq="1D", tz="UTC")
    midx = pd.MultiIndex.from_product(
        [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
    )
    n = len(midx)
    rng = np.random.default_rng(1234)
    X = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": np.sin(np.linspace(0.0, 8.0 * np.pi, n)),
            "f3": np.cos(np.linspace(0.0, 4.0 * np.pi, n)),
        },
        index=midx,
    )
    dt_level = midx.get_level_values("datetime")
    t1 = pd.Series(dt_level + pd.Timedelta(days=5), index=midx, name="t1")
    w = pd.Series(np.linspace(0.5, 1.5, n), index=midx, name="sample_weight")

    idx_arr = np.arange(n)
    y_bin = pd.Series((idx_arr % 2).astype(int), index=midx, name="label")
    y_signed = pd.Series(np.array([-1, 0, 1])[idx_arr % 3], index=midx, name="label")
    y_ordinal = pd.Series((idx_arr % 3).astype(int), index=midx, name="label")
    y_zero = pd.Series(np.zeros(n, dtype=int), index=midx, name="label")

    return TwoTickerSchemaBundle(
        binary=QuantDataset(
            X=X, y=y_bin, t1=t1, sample_weight=w, label_schema=LabelSchema.BINARY
        ),
        signed_ternary=QuantDataset(
            X=X,
            y=y_signed,
            t1=t1,
            sample_weight=w,
            label_schema=LabelSchema.SIGNED_TERNARY,
        ),
        ordinal_ternary=QuantDataset(
            X=X,
            y=y_ordinal,
            t1=t1,
            sample_weight=w,
            label_schema=LabelSchema.ORDINAL_TERNARY,
        ),
        single_class_zero=QuantDataset(
            X=X, y=y_zero, t1=t1, sample_weight=w, label_schema=LabelSchema.BINARY
        ),
        horizon_days=5,
    )


# =====================================================================
# Oracle E — Mixed-TZ Staggered Panel & Simpson's Paradox Profit Factor
# =====================================================================
@dataclass(frozen=True)
class MixedTZStaggeredOracle:
    """Mixed-timezone staggered data_map (Australia/Sydney + America/New_York listing 30d later)."""

    data_map: dict[str, pd.DataFrame]
    nyse_ipo_utc: pd.Timestamp


@dataclass(frozen=True)
class SimpsonsParadoxProfitFactorOracle:
    """
    Closed-form Simpson's paradox Dollar-PnL Profit Factor fixture.

    - SMALL (2 trades): +$10, -$1 -> Gross Profit = 10, Gross Loss = 1, PF = 10.0, WR = 50%
    - LARGE (100 trades): 10 * (+$10), 90 * (-$10) -> Gross Profit = 100, Gross Loss = 900, PF = 1/9, WR = 10%
    - Naive unweighted mean PF = (10 + 1/9) / 2 = 5.0556 (deceptively profitable!)
    - True pooled Dollar-PnL PF = (10 + 100) / (1 + 900) = 110 / 901 ≈ 0.1221 (deeply unprofitable!)
    - True pooled Win Rate = (1 + 10) / (2 + 100) = 11 / 102 * 100% ≈ 10.7843%
    """

    individual_stats: dict[str, dict]
    expected_pooled_profit_factor: float
    naive_mean_profit_factor: float
    expected_pooled_win_rate_pct: float
    naive_mean_win_rate_pct: float


def oracle_e_mixed_tz_staggered_panel() -> MixedTZStaggeredOracle:
    """
    Build a mixed-timezone staggered panel spanning DST transitions in both
    Australia/Sydney (AEDT->AEST) and America/New_York (EST->EDT), with
    NYSE_B listing 30 days after ASX_A.
    """
    # 90 days starting 2023-02-15 crosses Australia/Sydney DST end (2023-04-02)
    asx_dates = pd.date_range(
        "2023-02-15 10:00", periods=90, freq="1D", tz="Australia/Sydney"
    )
    # 60 days starting 30 days later crosses America/New_York DST (already EDT on Mar 17)
    nyse_dates = pd.date_range(
        "2023-03-17 09:30", periods=60, freq="1D", tz="America/New_York"
    )

    def _make_ohlcv(
        dates: pd.DatetimeIndex, start_price: float, step: float
    ) -> pd.DataFrame:
        close = start_price + step * np.arange(len(dates), dtype=np.float64)
        return pd.DataFrame(
            {
                "Open": close.copy(),
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(dates), 10000.0),
            },
            index=dates,
        )

    data_map = {
        "ASX_A": _make_ohlcv(asx_dates, start_price=50.0, step=0.25),
        "NYSE_B": _make_ohlcv(nyse_dates, start_price=150.0, step=0.50),
    }
    return MixedTZStaggeredOracle(
        data_map=data_map,
        nyse_ipo_utc=nyse_dates[0].tz_convert("UTC"),
    )


def oracle_e_simpsons_paradox_profit_factor() -> SimpsonsParadoxProfitFactorOracle:
    """Build the Simpson's paradox Dollar-PnL Profit Factor and Win Rate fixture."""
    small_trades = pd.DataFrame({"PnL": [10.0, -1.0]})
    large_trades = pd.DataFrame({"PnL": [10.0] * 10 + [-10.0] * 90})

    individual_stats = {
        "SMALL": {
            "# Trades": 2,
            "Win Rate [%]": 50.0,
            "Profit Factor": 10.0,
            "Return [%]": 9.0,
            "_trades": small_trades,
        },
        "LARGE": {
            "# Trades": 100,
            "Win Rate [%]": 10.0,
            "Profit Factor": 100.0 / 900.0,
            "Return [%]": -80.0,
            "_trades": large_trades,
        },
    }
    return SimpsonsParadoxProfitFactorOracle(
        individual_stats=individual_stats,
        expected_pooled_profit_factor=110.0 / 901.0,
        naive_mean_profit_factor=(10.0 + (100.0 / 900.0)) / 2.0,
        expected_pooled_win_rate_pct=(11.0 / 102.0) * 100.0,
        naive_mean_win_rate_pct=(50.0 + 10.0) / 2.0,
    )


# =====================================================================
# Oracle F — Mocked 2-for-1 Corporate-Action Split Seam
# =====================================================================
@dataclass(frozen=True)
class CorporateActionSplitSeamOracle:
    """
    2-for-1 corporate-action split seam fixture.

    - Pre-split stored history:  [200, 202, 204] on Jan 2–4
    - Post-split adjusted fetch: [102, 103]      on Jan 4–5 (overlaps on Jan 4!)
    - Expected full adjusted:    [100, 101, 102, 103] on Jan 2–5
    """

    pre_split: pd.DataFrame
    post_split_overlap: pd.DataFrame
    expected_adjusted: pd.DataFrame
    overlap_date: pd.Timestamp
    split_ratio: float
    expected_post_split_return: float
    naive_cliff_return: float


def oracle_f_corporate_action_split_seam() -> CorporateActionSplitSeamOracle:
    """Build the 2-for-1 corporate-action split seam oracle."""
    all_dates = pd.date_range("2023-01-02", periods=4, freq="1D", tz="UTC")

    def _frame(
        dates: pd.DatetimeIndex, closes: list[float], vol: float
    ) -> pd.DataFrame:
        arr = np.array(closes, dtype=np.float64)
        return pd.DataFrame(
            {
                "Open": arr.copy(),
                "High": arr * 1.01,
                "Low": arr * 0.99,
                "Close": arr,
                "Volume": np.full(len(arr), vol, dtype=np.float64),
            },
            index=dates,
        )

    pre_split = _frame(all_dates[:3], [200.0, 202.0, 204.0], vol=1000.0)
    post_split_overlap = _frame(all_dates[2:], [102.0, 103.0], vol=2000.0)
    expected_adjusted = _frame(all_dates, [100.0, 101.0, 102.0, 103.0], vol=2000.0)

    return CorporateActionSplitSeamOracle(
        pre_split=pre_split,
        post_split_overlap=post_split_overlap,
        expected_adjusted=expected_adjusted,
        overlap_date=all_dates[2],
        split_ratio=2.0,
        expected_post_split_return=(103.0 / 102.0) - 1.0,
        naive_cliff_return=(103.0 / 204.0) - 1.0,
    )


__all__ = [
    "BinomialFFDOracle",
    "ConcurrencyGridOracle",
    "CorporateActionSplitSeamOracle",
    "ExtremeHighVolSLOracle",
    "IntrabarSLWickOracle",
    "MixedTZStaggeredOracle",
    "SimpsonsParadoxProfitFactorOracle",
    "StepShockCusumOracle",
    "TwoTickerSchemaBundle",
    "binomial_ffd_weights",
    "oracle_a_extreme_high_vol_negative_sl",
    "oracle_a_intrabar_sl_wick_recovery",
    "oracle_b_half_open_concurrency_grid",
    "oracle_b_step_shock_cusum",
    "oracle_b_zero_vol_flatline",
    "oracle_c_bid_ask_bounce",
    "oracle_c_binomial_ffd_identity",
    "oracle_c_high_below_low",
    "oracle_c_interior_nans",
    "oracle_c_linear_ramp",
    "oracle_c_short_t200_series",
    "oracle_d_two_ticker_label_schemas",
    "oracle_e_mixed_tz_staggered_panel",
    "oracle_e_simpsons_paradox_profit_factor",
    "oracle_f_corporate_action_split_seam",
]
