import numpy as np
import pandas as pd
import pytest
from backtesting import Backtest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.core.dataset import LabelSchema
from pyquantflow.strategies.signal_strategy import (
    SignalStrategy,
    project_signals_to_bars,
)
from tests.strategies import ohlcv_series

pytestmark = pytest.mark.offline


def _make_trending_ohlcv(n_bars: int = 40, start: str = "2023-01-01") -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=n_bars, freq="D", tz="UTC")
    prices = np.linspace(100.0, 140.0, n_bars)
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices + 2.0,
            "Low": prices - 2.0,
            "Close": prices,
            "Volume": np.full(n_bars, 1000.0),
        },
        index=dates,
    )


def test_project_signals_to_bars_neutral_fill_and_immutability():
    """Sparse events map onto continuous UTC bars with schema-specific neutral values."""
    ohlcv = _make_trending_ohlcv(20)
    ohlcv_before = ohlcv.copy(deep=True)

    event_idx = pd.DatetimeIndex([ohlcv.index[5], ohlcv.index[12]])
    events = pd.DataFrame(
        {"final_decision": [2, 0], "secondary_proba": [0.85, 0.72]},
        index=event_idx,
    )
    events_before = events.copy(deep=True)

    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.ORDINAL_TERNARY
    )

    # Caller immutability
    pd.testing.assert_frame_equal(ohlcv, ohlcv_before, check_exact=True)
    pd.testing.assert_frame_equal(events, events_before, check_exact=True)

    # Schema neutral value (1 for ORDINAL_TERNARY) on non-event bars
    assert projected.loc[ohlcv.index[5], "final_decision"] == 2
    assert projected.loc[ohlcv.index[12], "final_decision"] == 0
    non_event_mask = ~projected.index.isin(event_idx)
    assert (projected.loc[non_event_mask, "final_decision"] == 1).all()
    assert projected.loc[non_event_mask, "secondary_proba"].isna().all()


def test_project_signals_to_bars_strict_causal_no_lookahead():
    """An event occurring strictly between bar t and bar t+1 must map to t+1, never t."""
    ohlcv = _make_trending_ohlcv(15)
    # Event at 12:00 UTC between bar 4 (00:00) and bar 5 (00:00)
    mid_ts = ohlcv.index[4] + pd.Timedelta(hours=12)
    events = pd.DataFrame(
        {"final_decision": [1], "secondary_proba": [0.9]},
        index=pd.DatetimeIndex([mid_ts]),
    )

    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    # Must NOT leak backwards onto bar 4
    assert projected.loc[ohlcv.index[4], "final_decision"] == 0
    # Must land causally on bar 5
    assert projected.loc[ohlcv.index[5], "final_decision"] == 1
    assert np.isclose(projected.loc[ohlcv.index[5], "secondary_proba"], 0.9)


def test_project_signals_to_bars_mixed_timezones():
    """Mixed-tz event timestamps normalise cleanly to UTC without lookahead."""
    ohlcv = _make_trending_ohlcv(15)
    # Naive timestamp matching bar 3 UTC
    naive_ts = ohlcv.index[3].tz_localize(None)
    events = pd.DataFrame({"final_decision": [1]}, index=pd.DatetimeIndex([naive_ts]))

    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)
    assert projected.index.tz is not None
    assert projected.loc[ohlcv.index[3], "final_decision"] == 1


@pytest.mark.parametrize(
    "schema,long_val,short_val,neutral_val",
    [
        (LabelSchema.BINARY, 1, None, 0),
        (LabelSchema.SIGNED_TERNARY, 1, -1, 0),
        (LabelSchema.ORDINAL_TERNARY, 2, 0, 1),
    ],
)
def test_signal_strategy_all_label_schemas(schema, long_val, short_val, neutral_val):
    """SignalStrategy executes causally across BINARY, SIGNED_TERNARY, and ORDINAL_TERNARY."""
    ohlcv = _make_trending_ohlcv(30)
    event_rows = {ohlcv.index[4]: long_val}
    if short_val is not None:
        event_rows[ohlcv.index[15]] = short_val

    events = pd.DataFrame(
        {"final_decision": list(event_rows.values())},
        index=pd.DatetimeIndex(list(event_rows.keys())),
    )
    projected = project_signals_to_bars(ohlcv, events, label_schema=schema)

    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(label_schema=schema, long_only=True)
    trades = stats._trades
    assert len(trades) >= 1
    # First entry must execute strictly after signal bar 4 (trade_on_close=False -> bar 5)
    assert trades.iloc[0]["EntryBar"] == 5
    assert (trades["Size"] > 0).all()
    if short_val is not None:
        # Bearish signal at bar 15 closes the long position on bar 16
        assert trades.iloc[0]["ExitBar"] == 16


def test_signal_strategy_short_execution_when_long_only_false():
    """SIGNED_TERNARY -1 opens a short position when long_only=False."""
    ohlcv = _make_trending_ohlcv(25)
    events = pd.DataFrame(
        {"final_decision": [-1]},
        index=pd.DatetimeIndex([ohlcv.index[5]]),
    )
    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.SIGNED_TERNARY
    )

    bt = Backtest(projected, SignalStrategy, cash=10_000.0, finalize_trades=True)
    stats = bt.run(label_schema=LabelSchema.SIGNED_TERNARY, long_only=False)
    trades = stats._trades
    assert len(trades) == 1
    assert trades.iloc[0]["Size"] < 0
    assert trades.iloc[0]["EntryBar"] == 6


def test_signal_strategy_proba_gating_and_horizon_exit():
    """secondary_proba below min_proba blocks entry; max_holding_bars exits causally."""
    ohlcv = _make_trending_ohlcv(30)
    events = pd.DataFrame(
        {
            "final_decision": [1, 1],
            "secondary_proba": [0.35, 0.85],
        },
        index=pd.DatetimeIndex([ohlcv.index[3], ohlcv.index[10]]),
    )
    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    bt = Backtest(projected, SignalStrategy, cash=10_000.0, finalize_trades=True)
    stats = bt.run(
        label_schema=LabelSchema.BINARY,
        min_proba=0.60,
        use_proba_sizing=True,
        max_holding_bars=5,
    )
    trades = stats._trades
    assert len(trades) == 1
    # Signal at bar 3 rejected (proba 0.35 < 0.60); signal at bar 10 accepted -> entry at bar 11
    assert trades.iloc[0]["EntryBar"] == 11
    # Held 5 bars -> close signal at bar 15 -> exit at bar 16
    assert trades.iloc[0]["ExitBar"] <= 16


def test_signal_strategy_triple_barrier_t1_and_tp_sl():
    """Triple-Barrier t1 vertical barrier and TP/SL percentages trigger causally."""
    ohlcv = _make_trending_ohlcv(30)
    t1_ts = ohlcv.index[12]
    events = pd.DataFrame(
        {"final_decision": [1], "t1": [t1_ts]},
        index=pd.DatetimeIndex([ohlcv.index[4]]),
    )
    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.BINARY, t1_col="t1"
    )

    # Vertical barrier exit via t1
    bt = Backtest(projected, SignalStrategy, cash=10_000.0, finalize_trades=True)
    stats = bt.run(label_schema=LabelSchema.BINARY)
    trades = stats._trades
    assert len(trades) == 1
    assert trades.iloc[0]["EntryBar"] == 5
    # t1 is bar 12 -> close triggered at bar 12 -> fills at bar 13
    assert trades.iloc[0]["ExitBar"] == 13

    # Take-profit barrier triggers even earlier on rising ramp
    stats_tp = bt.run(label_schema=LabelSchema.BINARY, tp_pct=0.03, sl_pct=0.05)
    assert len(stats_tp._trades) == 1
    assert stats_tp._trades.iloc[0]["ExitBar"] < 13


@settings(max_examples=15, deadline=None)
@given(
    df=ohlcv_series(min_bars=35, max_bars=70),
    event_offsets=st.lists(
        st.integers(min_value=2, max_value=30), min_size=1, max_size=6, unique=True
    ),
)
def test_property_signal_strategy_causal_non_lookahead(df, event_offsets):
    """Fuzz continuous OHLCV + sparse signals: EntryBar > earliest signal bar, ExitBar >= EntryBar."""
    sorted_offsets = sorted(event_offsets)
    event_idx = pd.DatetimeIndex([df.index[i] for i in sorted_offsets])
    events = pd.DataFrame(
        {
            "final_decision": [1] * len(sorted_offsets),
            "secondary_proba": [0.75] * len(sorted_offsets),
        },
        index=event_idx,
    )

    projected = project_signals_to_bars(df, events, label_schema=LabelSchema.BINARY)
    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(label_schema=LabelSchema.BINARY, max_holding_bars=5)
    assert np.isfinite(stats["Return [%]"])

    trades = stats._trades
    if len(trades) > 0:
        assert (trades["EntryBar"] > sorted_offsets[0]).all()
        assert (trades["ExitBar"] >= trades["EntryBar"]).all()


def test_signal_strategy_reversals_execute_when_long_only_false():
    """LONG -> SHORT and SHORT -> LONG reversals must open the opposing leg."""
    ohlcv = _make_trending_ohlcv(30)
    events = pd.DataFrame(
        {"final_decision": [1, -1, 1]},
        index=pd.DatetimeIndex([ohlcv.index[3], ohlcv.index[10], ohlcv.index[18]]),
    )
    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.SIGNED_TERNARY
    )

    bt = Backtest(projected, SignalStrategy, cash=10_000.0, finalize_trades=True)
    stats = bt.run(label_schema=LabelSchema.SIGNED_TERNARY, long_only=False)
    trades = stats._trades
    assert len(trades) == 3
    assert trades.iloc[0]["Size"] > 0 and trades.iloc[0]["EntryBar"] == 4
    assert trades.iloc[1]["Size"] < 0 and trades.iloc[1]["EntryBar"] == 11
    assert trades.iloc[2]["Size"] > 0 and trades.iloc[2]["EntryBar"] == 19


def test_signal_strategy_min_proba_blocks_nan_entry_without_blocking_exits():
    """NaN secondary_proba blocks new entries under min_proba > 0, never exits."""
    ohlcv = _make_trending_ohlcv(30)
    events = pd.DataFrame(
        {
            "final_decision": [1, 1, -1],
            "secondary_proba": [np.nan, 0.85, np.nan],
        },
        index=pd.DatetimeIndex([ohlcv.index[3], ohlcv.index[8], ohlcv.index[15]]),
    )
    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.SIGNED_TERNARY
    )

    bt = Backtest(projected, SignalStrategy, cash=10_000.0, finalize_trades=True)
    stats_long_only = bt.run(
        label_schema=LabelSchema.SIGNED_TERNARY, long_only=True, min_proba=0.60
    )
    trades_lo = stats_long_only._trades
    assert len(trades_lo) == 1
    # Bar 3 NaN entry blocked; bar 8 accepted (entry bar 9); bar 15 NaN bearish exit still closes (exit bar 16)
    assert trades_lo.iloc[0]["EntryBar"] == 9
    assert trades_lo.iloc[0]["ExitBar"] == 16

    # Under long_only=False, bar 15 closes the long without opening a NaN short
    stats_ls = bt.run(
        label_schema=LabelSchema.SIGNED_TERNARY, long_only=False, min_proba=0.60
    )
    assert len(stats_ls._trades) == 1
    assert stats_ls._trades.iloc[0]["ExitBar"] == 16


def test_project_signals_to_bars_mixed_datetime_resolutions():
    """Non-nanosecond OHLCV indices (datetime64[us, UTC]) align accurately with ns events."""
    ohlcv = _make_trending_ohlcv(20)
    ohlcv.index = ohlcv.index.as_unit("us")
    event_ts = pd.DatetimeIndex([ohlcv.index[5] + pd.Timedelta(hours=6)]).as_unit("ns")
    events = pd.DataFrame(
        {"final_decision": [1], "secondary_proba": [0.8]}, index=event_ts
    )

    projected = project_signals_to_bars(
        ohlcv,
        events,
        label_schema=LabelSchema.BINARY,
        tolerance=pd.Timedelta(hours=18),
    )
    assert projected.loc[ohlcv.index[6], "final_decision"] == 1
    assert np.isclose(projected.loc[ohlcv.index[6], "secondary_proba"], 0.8)


def test_signal_strategy_naive_dataframe_with_t1_column():
    """Direct Backtest(naive_df, SignalStrategy) must handle UTC-normalised t1 without TypeError."""
    ohlcv = _make_trending_ohlcv(25)
    ohlcv.index = ohlcv.index.tz_localize(None)
    ohlcv["final_decision"] = 0
    ohlcv.loc[ohlcv.index[4], "final_decision"] = 1
    ohlcv["t1"] = pd.NaT
    ohlcv.loc[ohlcv.index[4], "t1"] = ohlcv.index[10]

    bt = Backtest(ohlcv, SignalStrategy, cash=10_000.0, finalize_trades=True)
    stats = bt.run(label_schema=LabelSchema.BINARY)
    trades = stats._trades
    assert len(trades) == 1
    assert trades.iloc[0]["EntryBar"] == 5
    assert trades.iloc[0]["ExitBar"] == 11


def test_signal_strategy_next_open_gap_up_anchors_tp_sl_to_fill_price():
    """Under trade_on_close=False, gap-up above bar_t.Close*(1+tp_pct) anchors TP/SL to entry_price."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                110.0,
                111.0,
                113.0,
                115.0,
                115.0,
            ],
            "High": [
                101.0,
                101.0,
                101.0,
                101.0,
                101.0,
                112.0,
                114.0,
                116.5,
                116.0,
                116.0,
            ],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 109.0, 110.0, 112.0, 114.0, 114.0],
            "Close": [
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                111.0,
                113.0,
                116.0,
                115.0,
                115.0,
            ],
            "Volume": np.full(10, 1000.0),
        },
        index=dates,
    )
    events = pd.DataFrame({"final_decision": [1]}, index=pd.DatetimeIndex([dates[4]]))
    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.002,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(label_schema=LabelSchema.BINARY, tp_pct=0.05, sl_pct=0.05)
    trades = stats._trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["EntryBar"] == 5
    assert trade["EntryPrice"] == pytest.approx(110.0)
    # Must NOT exit on entry bar 5 at a commission loss; TP anchored to 110.0 * 1.05 = 115.5 hits on bar 7
    assert trade["ExitBar"] == 7
    assert trade["TP"] == pytest.approx(110.0 * 1.05)
    assert trade["SL"] == pytest.approx(110.0 * 0.95)
    assert trade["ExitPrice"] == pytest.approx(110.0 * 1.05)
    assert trade["PnL"] > 0.0


def test_signal_strategy_next_open_gap_up_anchors_sl_to_fill_price():
    """Under trade_on_close=False, long SL anchors to fill price rather than stale signal Close."""
    dates = pd.date_range("2023-01-01", periods=9, freq="D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 108.0, 107.0, 107.0],
            "High": [101.0, 101.0, 101.0, 101.0, 101.0, 111.0, 108.5, 108.0, 108.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 109.0, 103.0, 106.0, 106.0],
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 104.0, 107.0, 107.0],
            "Volume": np.full(9, 1000.0),
        },
        index=dates,
    )
    events = pd.DataFrame({"final_decision": [1]}, index=pd.DatetimeIndex([dates[4]]))
    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(label_schema=LabelSchema.BINARY, tp_pct=0.10, sl_pct=0.05)
    trades = stats._trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["EntryBar"] == 5
    # Fill SL = 110 * 0.95 = 104.5 (hit on bar 6 Low=103.0), whereas Close[4]*0.95 = 95.0 would not trigger
    assert trade["ExitBar"] == 6
    assert trade["SL"] == pytest.approx(110.0 * 0.95)
    assert trade["ExitPrice"] == pytest.approx(110.0 * 0.95)


def test_signal_strategy_next_open_short_gap_down_anchors_tp_sl_to_fill_price():
    """Under trade_on_close=False, short gap-down below Close*(1-tp_pct) anchors TP/SL to entry_price."""
    dates = pd.date_range("2023-01-01", periods=10, freq="D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0, 90.0, 89.0, 87.0, 86.0, 86.0],
            "High": [101.0, 101.0, 101.0, 101.0, 101.0, 91.0, 90.0, 88.0, 87.0, 87.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 89.0, 86.0, 85.0, 85.5, 85.5],
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 89.5, 87.0, 86.0, 86.0, 86.0],
            "Volume": np.full(10, 1000.0),
        },
        index=dates,
    )
    events = pd.DataFrame({"final_decision": [-1]}, index=pd.DatetimeIndex([dates[4]]))
    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.SIGNED_TERNARY
    )

    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.002,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(
        label_schema=LabelSchema.SIGNED_TERNARY,
        long_only=False,
        tp_pct=0.05,
        sl_pct=0.05,
    )
    trades = stats._trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["Size"] < 0
    assert trade["EntryBar"] == 5
    assert trade["EntryPrice"] == pytest.approx(90.0)
    # Short TP = 90.0 * 0.95 = 85.5 hits on bar 7 (Low=85.0), not immediately on bar 5
    assert trade["ExitBar"] == 7
    assert trade["TP"] == pytest.approx(90.0 * 0.95)
    assert trade["SL"] == pytest.approx(90.0 * 1.05)
    assert trade["ExitPrice"] == pytest.approx(90.0 * 0.95)
    assert trade["PnL"] > 0.0


def test_signal_strategy_next_open_short_gap_down_anchors_sl_to_fill_price():
    """Under trade_on_close=False, short SL anchors to fill price rather than stale signal Close."""
    dates = pd.date_range("2023-01-01", periods=9, freq="D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0, 90.0, 92.0, 93.0, 93.0],
            "High": [101.0, 101.0, 101.0, 101.0, 101.0, 91.0, 95.5, 94.0, 94.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 89.0, 91.5, 92.0, 92.0],
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 90.0, 95.0, 93.0, 93.0],
            "Volume": np.full(9, 1000.0),
        },
        index=dates,
    )
    events = pd.DataFrame({"final_decision": [-1]}, index=pd.DatetimeIndex([dates[4]]))
    projected = project_signals_to_bars(
        ohlcv, events, label_schema=LabelSchema.SIGNED_TERNARY
    )

    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(
        label_schema=LabelSchema.SIGNED_TERNARY,
        long_only=False,
        tp_pct=0.10,
        sl_pct=0.05,
    )
    trades = stats._trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["EntryBar"] == 5
    # Fill SL = 90 * 1.05 = 94.5 (hit on bar 6 High=95.5), whereas Close[4]*1.05 = 105.0 would not trigger
    assert trade["ExitBar"] == 6
    assert trade["SL"] == pytest.approx(90.0 * 1.05)
    assert trade["ExitPrice"] == pytest.approx(90.0 * 1.05)


def test_signal_strategy_trade_on_close_preserves_close_based_tp_sl():
    """trade_on_close=True must preserve Close-based TP/SL targets for both long and short."""
    dates = pd.date_range("2023-01-01", periods=8, freq="D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0, 102.0, 103.0, 103.0],
            "High": [101.0, 101.0, 101.0, 101.0, 101.0, 106.0, 104.0, 104.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 101.0, 102.0, 102.0],
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 104.0, 103.0, 103.0],
            "Volume": np.full(8, 1000.0),
        },
        index=dates,
    )
    events = pd.DataFrame({"final_decision": [1]}, index=pd.DatetimeIndex([dates[4]]))
    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        trade_on_close=True,
        finalize_trades=True,
    )
    stats = bt.run(label_schema=LabelSchema.BINARY, tp_pct=0.05, sl_pct=0.05)
    trades = stats._trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["EntryBar"] == 4
    assert trade["EntryPrice"] == pytest.approx(100.0)
    assert trade["TP"] == pytest.approx(105.0)
    assert trade["SL"] == pytest.approx(95.0)
    assert trade["ExitBar"] == 5
    assert trade["ExitPrice"] == pytest.approx(105.0)

    # Also verify short direction under trade_on_close=True
    ohlcv_short = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0, 98.0, 97.0, 97.0],
            "High": [101.0, 101.0, 101.0, 101.0, 101.0, 99.0, 98.0, 98.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 94.0, 96.0, 96.0],
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 96.0, 97.0, 97.0],
            "Volume": np.full(8, 1000.0),
        },
        index=dates,
    )
    events_short = pd.DataFrame(
        {"final_decision": [-1]}, index=pd.DatetimeIndex([dates[4]])
    )
    projected_short = project_signals_to_bars(
        ohlcv_short, events_short, label_schema=LabelSchema.SIGNED_TERNARY
    )
    bt_short = Backtest(
        projected_short,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        trade_on_close=True,
        finalize_trades=True,
    )
    stats_short = bt_short.run(
        label_schema=LabelSchema.SIGNED_TERNARY,
        long_only=False,
        tp_pct=0.05,
        sl_pct=0.05,
    )
    trades_short = stats_short._trades
    assert len(trades_short) == 1
    trade_s = trades_short.iloc[0]
    assert trade_s["Size"] < 0
    assert trade_s["EntryBar"] == 4
    assert trade_s["EntryPrice"] == pytest.approx(100.0)
    assert trade_s["TP"] == pytest.approx(95.0)
    assert trade_s["SL"] == pytest.approx(105.0)
    assert trade_s["ExitBar"] == 5
    assert trade_s["ExitPrice"] == pytest.approx(95.0)


def test_signal_strategy_next_open_with_spread_anchors_tp_to_adjusted_entry_price():
    """With spread > 0 and trade_on_close=False, TP/SL anchor to spread-adjusted entry_price."""
    dates = pd.date_range("2023-01-01", periods=9, freq="D", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 103.0, 104.5, 106.5],
            "High": [101.0, 101.0, 101.0, 101.0, 101.0, 101.0, 105.5, 107.0, 107.0],
            "Low": [99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 102.0, 104.0, 105.5],
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 100.5, 104.5, 106.5, 106.5],
            "Volume": np.full(9, 1000.0),
        },
        index=dates,
    )
    events = pd.DataFrame({"final_decision": [1]}, index=pd.DatetimeIndex([dates[4]]))
    projected = project_signals_to_bars(ohlcv, events, label_schema=LabelSchema.BINARY)

    spread = 0.01
    bt = Backtest(
        projected,
        SignalStrategy,
        cash=10_000.0,
        commission=0.0,
        spread=spread,
        trade_on_close=False,
        finalize_trades=True,
    )
    stats = bt.run(label_schema=LabelSchema.BINARY, tp_pct=0.05, sl_pct=0.05)
    trades = stats._trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    expected_entry = 100.0 * (1.0 + spread)
    assert trade["EntryPrice"] == pytest.approx(expected_entry)
    assert trade["TP"] == pytest.approx(expected_entry * 1.05)
    assert trade["SL"] == pytest.approx(expected_entry * 0.95)
    # Bar 6 High=105.5 exceeds unadjusted 105.0 but stays below spread-adjusted 106.05
    assert trade["ExitBar"] == 7
    assert trade["ExitPrice"] == pytest.approx(expected_entry * 1.05)
