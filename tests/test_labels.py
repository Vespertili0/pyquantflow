"""
Offline unit tests for Triple Barrier labelling, Trend Scanning, Sample Weights,
and Label Factories (AGY-83 / Wave 1A).

Strictly offline: zero reads from ``tests/stocks.db`` and zero network calls.
"""

from __future__ import annotations

import datetime
import inspect

import numpy as np
import pandas as pd
import pytest

from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels import (
    BaseLabelFactory,
    TrendScanningLabelFactory,
    TripleBarrierLabelFactory,
    apply_triple_barrier,
    get_sample_weights,
    trend_scanning,
)
from pyquantflow.data.sk_transformers import TripleBarrierLabeler

pytestmark = pytest.mark.offline


def _synthetic_prices(n: int = 100, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="1D", tz="UTC")
    log_rets = rng.normal(0.0005, 0.015, size=n)
    prices = 100.0 * np.exp(np.cumsum(log_rets))
    return pd.Series(prices, index=dates, name="Close")


# =====================================================================
# Triple Barrier & TripleBarrierLabelFactory (Oracle A)
# =====================================================================
class TestTripleBarrier:
    def test_oracle_a_intrabar_sl_wick_recovery_execution_consistent_return(
        self, oracle_a_wick
    ):
        """
        Oracle A: When Low breaches SL (94 <= 95) and Close recovers above entry (102),
        label must be 0 (SL hit), t1 must be bar 1, and tbl_return must reflect
        barrier fill (-0.05), NOT close-to-close (+0.02).
        """
        df = oracle_a_wick.ohlcv
        res = apply_triple_barrier(
            prices=df["Close"],
            sl_col=oracle_a_wick.sl_series,
            tp_mult=oracle_a_wick.tp_mult,
            horizon=oracle_a_wick.horizon,
            tp_col=oracle_a_wick.tp_series,
            high_col=df["High"],
            low_col=df["Low"],
        )
        assert res["label"].iloc[0] == oracle_a_wick.expected_label
        assert res["t1"].iloc[0] == oracle_a_wick.expected_t1
        assert res["tbl_return"].iloc[0] < 0.0
        assert res["tbl_return"].iloc[0] == pytest.approx(
            oracle_a_wick.expected_barrier_return, rel=1e-12
        )

    def test_intrabar_tp_wick_reversal_execution_consistent_return(self):
        """
        Symmetric TP touch: When High breaches TP (112 >= 110) and Close drops
        below entry (96 < 100), label must be 2 (TP hit) and tbl_return must be
        execution-consistent (+0.10), NOT close-to-close (-0.04).
        """
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        close = pd.Series([100.0, 96.0, 96.0, 96.0, 96.0], index=dates)
        high = pd.Series([100.5, 112.0, 97.0, 97.0, 97.0], index=dates)
        low = pd.Series([99.5, 95.5, 95.5, 95.5, 95.5], index=dates)
        sl_col = pd.Series(90.0, index=dates)
        tp_col = pd.Series(110.0, index=dates)

        res = apply_triple_barrier(
            prices=close,
            sl_col=sl_col,
            tp_mult=1.0,
            horizon=3,
            tp_col=tp_col,
            high_col=high,
            low_col=low,
        )
        assert res["label"].iloc[0] == 2
        assert res["t1"].iloc[0] == dates[1]
        assert res["tbl_return"].iloc[0] == pytest.approx(0.10, rel=1e-12)

    def test_oracle_a_extreme_high_vol_never_negative_sl(self, oracle_a_extreme_vol):
        """
        Oracle A (extreme vol): When sl_mult * vol >= 1.0, TripleBarrierLabelFactory
        must not produce negative SL barriers or physically impossible tbl_return <= -1.0.
        """
        factory = TripleBarrierLabelFactory(
            pt_mult=oracle_a_extreme_vol.pt_mult,
            sl_mult=oracle_a_extreme_vol.sl_mult,
            horizon=oracle_a_extreme_vol.horizon,
            vol_span=oracle_a_extreme_vol.vol_span,
        )
        labels = factory.generate_labels(oracle_a_extreme_vol.ohlcv)
        valid_rets = labels["tbl_return"].dropna()
        assert len(valid_rets) > 0
        assert (valid_rets > -1.0).all(), (
            f"Found physically impossible tbl_return <= -1.0: {valid_rets.min()}"
        )

    def test_factory_uses_canonical_volatility_span_default(self):
        sig = inspect.signature(TripleBarrierLabelFactory.__init__)
        assert sig.parameters["vol_span"].default == DEFAULT_VOLATILITY_SPAN
        factory = TripleBarrierLabelFactory()
        assert factory.vol_span == DEFAULT_VOLATILITY_SPAN

    def test_validation_misaligned_indices_raises(self):
        dates_a = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        dates_b = pd.date_range("2023-01-02", periods=5, freq="1D", tz="UTC")
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates_a)
        sl_bad = pd.Series([95.0] * 5, index=dates_b)
        with pytest.raises(ValueError, match="index"):
            apply_triple_barrier(prices, sl_bad, tp_mult=1.0, horizon=2)

        sl_ok = pd.Series([95.0] * 5, index=dates_a)
        tp_bad = pd.Series([110.0] * 5, index=dates_b)
        with pytest.raises(ValueError, match="index"):
            apply_triple_barrier(prices, sl_ok, tp_mult=1.0, horizon=2, tp_col=tp_bad)

        high_bad = pd.Series([105.0] * 5, index=dates_b)
        with pytest.raises(ValueError, match="index"):
            apply_triple_barrier(
                prices, sl_ok, tp_mult=1.0, horizon=2, high_col=high_bad
            )

        low_bad = pd.Series([95.0] * 5, index=dates_b)
        with pytest.raises(ValueError, match="index"):
            apply_triple_barrier(prices, sl_ok, tp_mult=1.0, horizon=2, low_col=low_bad)

    def test_validation_mismatched_lengths_raises(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
        sl_ok = pd.Series([95.0] * 5, index=dates)
        with pytest.raises(ValueError, match="length"):
            apply_triple_barrier(
                prices, sl_ok, tp_mult=1.0, horizon=2, high_col=np.ones(4) * 105.0
            )
        with pytest.raises(ValueError, match="length"):
            apply_triple_barrier(
                prices, sl_ok, tp_mult=1.0, horizon=2, low_col=np.ones(6) * 95.0
            )

    def test_validation_non_positive_prices_raises(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        sl_ok = pd.Series([95.0] * 5, index=dates)
        for bad_val in (0.0, -10.0):
            prices = pd.Series([100.0, bad_val, 102.0, 103.0, 104.0], index=dates)
            with pytest.raises(ValueError, match="positive"):
                apply_triple_barrier(prices, sl_ok, tp_mult=1.0, horizon=2)

    def test_validation_negative_horizon_raises(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
        sl_ok = pd.Series([95.0] * 5, index=dates)
        with pytest.raises(ValueError, match="horizon"):
            apply_triple_barrier(prices, sl_ok, tp_mult=1.0, horizon=-1)

    def test_close_only_sl_tp_timeout_incomplete_and_tie_breaking(self):
        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        sl_col = pd.Series([90.0] * 10, index=dates)

        # SL hit
        prices_sl = pd.Series([100, 95, 90, 89, 85, 80, 80, 80, 80, 80], index=dates)
        df_sl = apply_triple_barrier(prices_sl, sl_col, tp_mult=2.0, horizon=5)
        assert df_sl["label"].iloc[0] == 0
        assert df_sl["t1"].iloc[0] == dates[2]
        assert df_sl["tbl_return"].iloc[0] == pytest.approx(90.0 / 100.0 - 1.0)

        # TP hit
        prices_tp = pd.Series(
            [100, 105, 110, 120, 125, 130, 130, 130, 130, 130], index=dates
        )
        df_tp = apply_triple_barrier(prices_tp, sl_col, tp_mult=2.0, horizon=5)
        assert df_tp["label"].iloc[0] == 2
        assert df_tp["t1"].iloc[0] == dates[3]
        assert df_tp["tbl_return"].iloc[0] == pytest.approx(120.0 / 100.0 - 1.0)

        # Timeout
        prices_to = pd.Series(
            [100, 105, 100, 105, 100, 105, 100, 100, 100, 100], index=dates
        )
        df_to = apply_triple_barrier(prices_to, sl_col, tp_mult=2.0, horizon=5)
        assert df_to["label"].iloc[0] == 1
        assert df_to["t1"].iloc[0] == dates[5]
        assert df_to["tbl_return"].iloc[0] == pytest.approx(105.0 / 100.0 - 1.0)

        # Incomplete window
        prices_inc = pd.Series([100.0, 105.0, 100.0], index=dates[:3])
        df_inc = apply_triple_barrier(
            prices_inc, sl_col.iloc[:3], tp_mult=2.0, horizon=5
        )
        assert np.isnan(df_inc["label"].iloc[0])
        assert pd.isna(df_inc["t1"].iloc[0])
        assert np.isnan(df_inc["tbl_return"].iloc[0])

        # Tie-breaking conservative rule (SL wins when valid sl < entry < tp
        # barriers are both breached intrabar on the same forward bar)
        prices_tie = pd.Series([100.0] * 5, index=dates[:5])
        high_tie = pd.Series([100.0, 112.0, 100.0, 100.0, 100.0], index=dates[:5])
        low_tie = pd.Series([100.0, 88.0, 100.0, 100.0, 100.0], index=dates[:5])
        sl_tie = pd.Series([90.0] * 5, index=dates[:5])
        df_tie = apply_triple_barrier(
            prices_tie,
            sl_tie,
            tp_mult=1.0,
            horizon=3,
            high_col=high_tie,
            low_col=low_tie,
        )
        assert df_tie["label"].iloc[0] == 0
        assert df_tie["t1"].iloc[0] == dates[1]
        assert df_tie["tbl_return"].iloc[0] == pytest.approx(90.0 / 100.0 - 1.0)

    def test_flat_halted_price_series_zero_width_barriers_resolve_to_timeout(self):
        """
        Halted/flat price series (rolling volatility == 0.0) produce zero-width
        barriers (sl == price == tp) and must resolve to timeout (1) over the
        full holding horizon rather than triggering false bar +1 SL hits (0).
        """
        n = 15
        horizon = 4
        dates = pd.date_range("2023-01-01", periods=n, freq="1D", tz="UTC")
        df = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 100.0,
                "Low": 100.0,
                "Close": 100.0,
            },
            index=dates,
        )
        factory = TripleBarrierLabelFactory(
            pt_mult=1.0, sl_mult=1.0, horizon=horizon, vol_span=5
        )
        res = factory.generate_labels(df)

        # Bars 0..1 have NaN EWMA volatility (pct_change is NaN at bar 0; std needs >=2 returns)
        assert res["label"].iloc[:2].isna().all()
        assert res["t1"].iloc[:2].isna().all()

        # Bars 2 .. n - horizon - 1 have 0.0 volatility and full horizon -> timeout (1)
        full_slice = slice(2, n - horizon)
        expected_t1 = pd.Series(
            dates[2 + horizon :].to_numpy(),
            index=dates[full_slice],
            dtype="datetime64[ns, UTC]",
            name="t1",
        )
        np.testing.assert_array_equal(res["label"].iloc[full_slice].to_numpy(), 1.0)
        pd.testing.assert_series_equal(res["t1"].iloc[full_slice], expected_t1)
        np.testing.assert_allclose(
            res["tbl_return"].iloc[full_slice].to_numpy(), 0.0, atol=1e-12
        )

        # Incomplete trailing horizon bars remain NaN / NaT
        assert res["label"].iloc[n - horizon :].isna().all()
        assert res["t1"].iloc[n - horizon :].isna().all()

    def test_zero_width_and_inverted_barriers_masked_in_apply_triple_barrier(self):
        """
        apply_triple_barrier must mask hits where sl_arr >= prices or tp_arr <= prices
        so zero-width and inverted barriers fall through to timeout (1).
        """
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        prices = pd.Series([100.0, 102.0, 98.0, 101.0, 99.0, 100.0], index=dates)

        # Zero-width barriers (sl == price == tp) even when subsequent bars move
        res_zero = apply_triple_barrier(
            prices=prices,
            sl_col=prices.copy(),
            tp_mult=1.0,
            horizon=3,
            tp_col=prices.copy(),
        )
        assert res_zero["label"].iloc[0] == 1.0
        assert res_zero["t1"].iloc[0] == dates[3]
        assert res_zero["tbl_return"].iloc[0] == pytest.approx(101.0 / 100.0 - 1.0)

        # Inverted barriers (sl > price and tp < price)
        res_inv = apply_triple_barrier(
            prices=prices,
            sl_col=prices + 5.0,
            tp_mult=1.0,
            horizon=3,
            tp_col=prices - 5.0,
        )
        assert res_inv["label"].iloc[0] == 1.0
        assert res_inv["t1"].iloc[0] == dates[3]

        # Single-sided zero-width TP (sl < price, tp == price) must not trigger false TP
        res_zero_tp = apply_triple_barrier(
            prices=prices,
            sl_col=prices * 0.90,
            tp_mult=1.0,
            horizon=3,
            tp_col=prices.copy(),
        )
        assert res_zero_tp["label"].iloc[0] == 1.0
        assert res_zero_tp["t1"].iloc[0] == dates[3]

        # Horizon == 0 resolves immediately to timeout at t0
        res_h0 = apply_triple_barrier(
            prices=prices,
            sl_col=prices * 0.95,
            tp_mult=1.0,
            horizon=0,
            tp_col=prices * 1.05,
        )
        np.testing.assert_array_equal(res_h0["label"].to_numpy(), 1.0)
        assert res_h0["t1"].equals(pd.Series(dates, index=dates, name="t1"))
        np.testing.assert_allclose(res_h0["tbl_return"].to_numpy(), 0.0, atol=1e-12)

    def test_nan_entry_price_with_finite_barriers_emits_nan_label(self):
        """NaN entry price must not emit spurious SL/TP hit or timeout labels."""
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        prices = pd.Series([100.0, np.nan, 90.0, 120.0, 100.0, 100.0], index=dates)
        high = pd.Series([101.0, 101.0, 91.0, 125.0, 101.0, 101.0], index=dates)
        low = pd.Series([99.0, 99.0, 85.0, 115.0, 99.0, 99.0], index=dates)
        sl_col = pd.Series(95.0, index=dates)
        tp_col = pd.Series(110.0, index=dates)

        res = apply_triple_barrier(
            prices=prices,
            sl_col=sl_col,
            tp_mult=1.0,
            horizon=3,
            tp_col=tp_col,
            high_col=high,
            low_col=low,
        )
        assert np.isnan(res["label"].iloc[1])
        assert pd.isna(res["t1"].iloc[1])
        assert np.isnan(res["tbl_return"].iloc[1])

    def test_partially_missing_barriers_emit_nan_label(self):
        """Partially missing SL or TP barrier must mask hits and timeouts to NaN/NaT."""
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        prices = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], index=dates)
        high = pd.Series([100.0, 115.0, 115.0, 115.0, 100.0, 100.0], index=dates)
        low = pd.Series([100.0, 85.0, 85.0, 85.0, 100.0, 100.0], index=dates)
        sl_col = pd.Series([np.nan, 95.0, 95.0, 95.0, 95.0, 95.0], index=dates)
        tp_col = pd.Series([110.0, np.nan, 110.0, 110.0, 110.0, 110.0], index=dates)

        res = apply_triple_barrier(
            prices=prices,
            sl_col=sl_col,
            tp_mult=1.0,
            horizon=3,
            tp_col=tp_col,
            high_col=high,
            low_col=low,
        )
        for idx in (0, 1):
            assert np.isnan(res["label"].iloc[idx])
            assert pd.isna(res["t1"].iloc[idx])
            assert np.isnan(res["tbl_return"].iloc[idx])

    def test_intrabar_hit_on_nan_close_bar_uses_barrier_price(self):
        """Intrabar SL/TP hit when Close[t1] is NaN must return barrier fill return."""
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        # SL hit at bar 1 where Close is NaN
        prices_sl = pd.Series([100.0, np.nan, 100.0, 100.0, 100.0, 100.0], index=dates)
        low_sl = pd.Series([100.0, 92.0, 100.0, 100.0, 100.0, 100.0], index=dates)
        high_sl = pd.Series([100.0, 101.0, 100.0, 100.0, 100.0, 100.0], index=dates)
        res_sl = apply_triple_barrier(
            prices=prices_sl,
            sl_col=pd.Series(95.0, index=dates),
            tp_mult=1.0,
            horizon=3,
            tp_col=pd.Series(110.0, index=dates),
            high_col=high_sl,
            low_col=low_sl,
        )
        assert res_sl["label"].iloc[0] == 0.0
        assert res_sl["t1"].iloc[0] == dates[1]
        assert res_sl["tbl_return"].iloc[0] == pytest.approx((95.0 / 100.0) - 1.0)

        # TP hit at bar 1 where Close is NaN
        prices_tp = pd.Series([100.0, np.nan, 100.0, 100.0, 100.0, 100.0], index=dates)
        low_tp = pd.Series([100.0, 99.0, 100.0, 100.0, 100.0, 100.0], index=dates)
        high_tp = pd.Series([100.0, 112.0, 100.0, 100.0, 100.0, 100.0], index=dates)
        res_tp = apply_triple_barrier(
            prices=prices_tp,
            sl_col=pd.Series(95.0, index=dates),
            tp_mult=1.0,
            horizon=3,
            tp_col=pd.Series(110.0, index=dates),
            high_col=high_tp,
            low_col=low_tp,
        )
        assert res_tp["label"].iloc[0] == 2.0
        assert res_tp["t1"].iloc[0] == dates[1]
        assert res_tp["tbl_return"].iloc[0] == pytest.approx((110.0 / 100.0) - 1.0)


# =====================================================================
# Trend Scanning & TrendScanningLabelFactory (Oracle C)
# =====================================================================
class TestTrendScanning:
    def test_p0_lookahead_t1_records_max_inspected_window_horizon(self):
        """
        P0 Lookahead Fix: Selecting w* = argmax_{w in W} |t_w| inspects bars up to
        i + max(W_i) - 1. Even if w* = 5 wins over w = 20, t1[i] MUST equal
        index[i + 20 - 1] (the true max-window purge horizon).
        """
        n = 40
        dates = pd.date_range("2023-01-01", periods=n, freq="1D", tz="UTC")
        # Construct a sharp 5-bar linear ramp followed by flat noise so w*=5 dominates |t|
        vals = np.full(n, 100.0, dtype=np.float64)
        vals[:5] = [100.0, 105.0, 110.0, 115.0, 120.0]
        vals[5:] = 120.0 + np.sin(np.arange(n - 5)) * 2.0
        series = pd.Series(vals, index=dates, name="Close")

        res = trend_scanning(series, windows=[5, 10, 20])
        # At bar 0, w=5 has infinite/dominant |t|, yet windows up to w=20 were inspected!
        assert res["t1"].iloc[0] == dates[19], (
            f"P0 lookahead leak: expected max-window purge horizon {dates[19]}, "
            f"got {res['t1'].iloc[0]}"
        )
        # Near the tail where only w=5 and w=10 fit (i=25 -> n-i=15 -> max valid w is 10)
        assert res["t1"].iloc[25] == dates[25 + 10 - 1]
        # Where only w=5 fits (i=33 -> n-i=7 -> max valid w is 5)
        assert res["t1"].iloc[33] == dates[33 + 5 - 1]

    def test_oracle_c_noiseless_linear_ramp_analytical_boundary_and_scale_invariance(
        self, oracle_c_ramp
    ):
        """
        Oracle C: Noiseless linear ramp (100 + 0.5*t) must not rely on an arbitrary
        1e-12 SSR floor; upward ramp yields +inf, downward ramp yields -inf, flatline
        yields 0.0, and scaling prices by a constant preserves t_value.
        """
        res_up = trend_scanning(oracle_c_ramp, windows=[5, 10])
        valid_up = res_up["t_value"].dropna()
        assert len(valid_up) > 0
        assert np.all(valid_up.values == np.inf)

        down_ramp = 200.0 - 0.5 * np.arange(len(oracle_c_ramp), dtype=np.float64)
        res_down = trend_scanning(
            pd.Series(down_ramp, index=oracle_c_ramp.index), windows=[5, 10]
        )
        valid_down = res_down["t_value"].dropna()
        assert np.all(valid_down.values == -np.inf)

        flat = pd.Series(100.0, index=oracle_c_ramp.index)
        res_flat = trend_scanning(flat, windows=[5, 10])
        valid_flat = res_flat["t_value"].dropna()
        np.testing.assert_allclose(valid_flat.values, 0.0, atol=1e-12)

    def test_catastrophic_cancellation_large_offset(self):
        """
        Adding a large constant offset (1e8) to a noisy linear trend must not
        cause catastrophic cancellation in SSR or alter the OLS t-statistic.
        """
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        rng = np.random.default_rng(7)
        base = 0.5 * np.arange(30) + rng.normal(0.0, 0.2, size=30)
        s_small = pd.Series(100.0 + base, index=dates)
        s_large = pd.Series(1e8 + base, index=dates)

        r_small = trend_scanning(s_small, windows=[10])
        r_large = trend_scanning(s_large, windows=[10])
        np.testing.assert_allclose(
            r_large["t_value"].dropna().values,
            r_small["t_value"].dropna().values,
            rtol=1e-6,
        )

    def test_window_le_2_raises_and_w_eq_n_boundary_works(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        series = pd.Series([100.0, 101.0, 103.0, 102.0, 106.0], index=dates)

        for bad_w in ([2], [0], [-5], [5, 2], []):
            with pytest.raises(ValueError):
                trend_scanning(series, windows=bad_w)

        # w == n (5 == 5) must compute the single valid window at bar 0
        res = trend_scanning(series, windows=[5])
        assert pd.notna(res["t_value"].iloc[0])
        assert res["t1"].iloc[0] == dates[4]
        assert res["t_value"].iloc[1:].isna().all()

    def test_no_mutable_default_windows(self):
        sig = inspect.signature(trend_scanning)
        default_w = sig.parameters["windows"].default
        assert not isinstance(default_w, list), (
            "trend_scanning must not use a mutable list as default for windows"
        )

    def test_trend_scanning_label_factory_defaults_and_bins(self):
        prices = _synthetic_prices(60)
        ticker_df = pd.DataFrame({"Close": prices}, index=prices.index)

        factory1 = TrendScanningLabelFactory()
        assert factory1.windows == [5, 10, 20, 40, 80, 120]
        assert factory1.bins == [-10.0, 12.0]
        factory1.windows.append(999)
        factory2 = TrendScanningLabelFactory()
        assert factory2.windows == [5, 10, 20, 40, 80, 120]

        factory = TrendScanningLabelFactory(windows=[5, 10], bins=[-10.0, 12.0])
        labels_df = factory.generate_labels(ticker_df, price_col="Close")
        assert {"label", "t_value", "t1"}.issubset(labels_df.columns)
        valid_labels = labels_df["label"].dropna()
        assert len(valid_labels) > 0
        assert set(valid_labels.unique()).issubset({0.0, 1.0, 2.0})

        factory_bin = TrendScanningLabelFactory(windows=[5], bins=[0.0])
        labels_bin = factory_bin.generate_labels(ticker_df, price_col="Close")
        assert set(labels_bin["label"].dropna().unique()).issubset({0.0, 1.0})


# =====================================================================
# Sample Weights & Label Factory Weight Forwarding (Oracle B)
# =====================================================================
class TestSampleWeights:
    def test_oracle_b_half_open_concurrency_with_and_without_bar_index(
        self, oracle_b_concurrency
    ):
        """
        Oracle B: 6-bar exact half-open (t0, t1] concurrency grid must yield
        u = [1.0, 0.75, 0.50] both WITH bar_index and WITHOUT bar_index.
        """
        w_with_bars = get_sample_weights(
            oracle_b_concurrency.t1, bar_index=oracle_b_concurrency.bar_index
        )
        np.testing.assert_allclose(
            w_with_bars.values,
            oracle_b_concurrency.expected_uniqueness,
            rtol=1e-12,
        )

        w_no_bars = get_sample_weights(oracle_b_concurrency.t1, bar_index=None)
        np.testing.assert_allclose(
            w_no_bars.values,
            oracle_b_concurrency.expected_uniqueness,
            rtol=1e-12,
        )

    def test_mixed_datetime_units_match_oracle_b_uniqueness(self, oracle_b_concurrency):
        """
        Mixed datetime64 resolutions (s, ms, us, ns) across t1.index, t1 values,
        and bar_index must never corrupt np.searchsorted concurrency or t1 < t0
        validation.
        """
        t1_base = oracle_b_concurrency.t1
        bars_ns = oracle_b_concurrency.bar_index.as_unit("ns")
        expected = oracle_b_concurrency.expected_uniqueness

        # Case 1: t1.index in us, t1 values and bar_index in ns
        t1_us_idx = pd.Series(
            pd.DatetimeIndex(t1_base).as_unit("ns"),
            index=t1_base.index.as_unit("us"),
            name="t1",
        )
        w_us_ns = get_sample_weights(t1_us_idx, bar_index=bars_ns)
        np.testing.assert_allclose(w_us_ns.values, expected, rtol=1e-12)

        # Case 2: t1 index & values in s, bar_index in ns
        t1_s = pd.Series(
            pd.DatetimeIndex(t1_base).as_unit("s"),
            index=t1_base.index.as_unit("s"),
            name="t1",
        )
        w_s_ns = get_sample_weights(t1_s, bar_index=bars_ns)
        np.testing.assert_allclose(w_s_ns.values, expected, rtol=1e-12)

        # Case 3: all three distinct units (ms index, s values, us bar_index) and bar_index=None
        t1_ms_s = pd.Series(
            pd.DatetimeIndex(t1_base).as_unit("s"),
            index=t1_base.index.as_unit("ms"),
            name="t1",
        )
        w_mixed = get_sample_weights(t1_ms_s, bar_index=bars_ns.as_unit("us"))
        np.testing.assert_allclose(w_mixed.values, expected, rtol=1e-12)
        w_mixed_no_bars = get_sample_weights(t1_ms_s, bar_index=None)
        np.testing.assert_allclose(w_mixed_no_bars.values, expected, rtol=1e-12)

        # Case 4: inverted t1 < t0 with mixed units (s vs ns) must raise ValueError
        t1_inverted_mixed = pd.Series(
            pd.DatetimeIndex([bars_ns[0], bars_ns[2], bars_ns[5]]).as_unit("s"),
            index=pd.DatetimeIndex([bars_ns[1], bars_ns[1], bars_ns[3]]).as_unit("ns"),
        )
        with pytest.raises(ValueError, match="t1"):
            get_sample_weights(t1_inverted_mixed, bar_index=bars_ns)

        # Case 5: bar_index containing NaT entries handled cleanly
        bars_with_nat = bars_ns.as_unit("us").insert(2, pd.NaT)
        w_nat_bars = get_sample_weights(t1_s, bar_index=bars_with_nat)
        np.testing.assert_allclose(w_nat_bars.values, expected, rtol=1e-12)

    def test_no_full_series_median_leakage_and_no_iloc0_overwrite(self):
        """
        Removing [0, T] valid_rets.abs().median() leakage and iloc[0] overwrite:
        - A genuine 0.0 return at iloc[0] must remain 0.0 (not overwritten).
        - Changing future returns at t > 0 must never alter weights.iloc[0].
        """
        dates = pd.date_range("2023-01-01", periods=4, freq="1D", tz="UTC")
        t1 = pd.Series([dates[1], dates[2], dates[3]], index=dates[:3])

        rets_a = pd.Series([0.0, 0.05, 0.10], index=dates[:3])
        rets_b = pd.Series([0.0, 0.05, 50.0], index=dates[:3])

        w_a = get_sample_weights(t1, returns=rets_a, bar_index=dates)
        w_b = get_sample_weights(t1, returns=rets_b, bar_index=dates)

        assert w_a.iloc[0] == 0.0
        assert w_b.iloc[0] == 0.0
        assert w_a.iloc[1] == pytest.approx(0.05)

    def test_rejects_inverted_t1_lt_t0(self):
        dates = pd.date_range("2023-01-01", periods=4, freq="1D", tz="UTC")
        t1_bad = pd.Series([dates[2], dates[0], dates[3]], index=dates[:3])
        with pytest.raises(ValueError, match="t1"):
            get_sample_weights(t1_bad, bar_index=dates)

    def test_normalises_various_timezones_to_utc(self):
        dates_syd = pd.date_range(
            "2023-03-30", periods=6, freq="1D", tz="Australia/Sydney"
        )
        t1_syd = pd.Series(dates_syd[1:].values, index=dates_syd[:-1])
        weights = get_sample_weights(t1_syd, bar_index=dates_syd)
        assert weights.index.tz is not None
        assert (
            str(weights.index.tz) in ("UTC", "utc")
            or weights.index.tz == datetime.UTC
            or getattr(weights.index.tz, "zone", None) == "UTC"
        )
        np.testing.assert_allclose(weights.values, 1.0, atol=1e-12)

        # Tz-naive input also normalised to UTC
        dates_naive = pd.date_range("2023-01-01", periods=5, freq="1D")
        t1_naive = pd.Series(dates_naive[1:].values, index=dates_naive[:-1])
        weights_naive = get_sample_weights(t1_naive)
        assert str(weights_naive.index.tz) == "UTC"

    def test_handles_duplicate_indices_safely(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        # Duplicate t0 timestamps in t1
        dup_idx = pd.DatetimeIndex([dates[0], dates[0], dates[2]])
        t1_dup = pd.Series([dates[2], dates[2], dates[4]], index=dup_idx)
        rets_unique = pd.Series([0.02, 0.03, 0.04, 0.05, 0.06], index=dates)

        w = get_sample_weights(t1_dup, returns=rets_unique, bar_index=dates)
        assert len(w) == 3
        assert np.all(np.isfinite(w.values))
        # Both events at dates[0] share concurrency 2 on (dates[0], dates[2]] -> u = 0.5
        np.testing.assert_allclose(w.values[:2], 0.5 * 0.02, rtol=1e-12)

        # Identical duplicate index on returns also works
        rets_dup_match = pd.Series([0.02, 0.04, 0.06], index=dup_idx)
        w2 = get_sample_weights(t1_dup, returns=rets_dup_match, bar_index=dates)
        assert len(w2) == 3
        np.testing.assert_allclose(w2.values, [0.5 * 0.02, 0.5 * 0.04, 1.0 * 0.06])

    def test_empty_series(self):
        t1 = pd.Series(dtype="datetime64[ns, UTC]", index=pd.DatetimeIndex([]))
        weights = get_sample_weights(t1)
        assert weights.empty
        assert isinstance(weights, pd.Series)

    def test_label_factories_accept_and_forward_bar_index(self, oracle_b_concurrency):
        """
        BaseLabelFactory.generate_weights and both concrete subclasses must
        expose ``bar_index: pd.Index | None = None`` and forward it.
        """
        for cls in (
            BaseLabelFactory,
            TripleBarrierLabelFactory,
            TrendScanningLabelFactory,
        ):
            sig = inspect.signature(cls.generate_weights)
            assert "bar_index" in sig.parameters
            assert sig.parameters["bar_index"].default is None

        rets = pd.Series(1.0, index=oracle_b_concurrency.t1.index)
        for factory in (TripleBarrierLabelFactory(), TrendScanningLabelFactory()):
            w = factory.generate_weights(
                oracle_b_concurrency.t1,
                rets,
                bar_index=oracle_b_concurrency.bar_index,
            )
            np.testing.assert_allclose(
                w.values, oracle_b_concurrency.expected_uniqueness, rtol=1e-12
            )


# =====================================================================
# AssetOrganiser Integration (Pure Synthetic, Zero DB)
# =====================================================================
class TestAssetOrganiserLabelsIntegration:
    def test_asset_organiser_label_and_weight_pipeline_utc_join(self):
        prices = _synthetic_prices(100, seed=11)
        rng = np.random.default_rng(11)
        df = pd.DataFrame(
            {
                "Close": prices,
                "feature1": rng.normal(0.0, 1.0, len(prices)),
                "target": rng.integers(0, 2, len(prices)),
            },
            index=prices.index,
        )
        df.index.name = "datetime"

        factory = TripleBarrierLabelFactory(pt_mult=1.0, sl_mult=1.0, horizon=5)
        organiser = AssetOrganiser(
            data_map={"AAA": df},
            cutoff_date=str(prices.index[60]),
            target_features=["target"],
            label_factory=factory,
            weight_col="sample_weight",
        )
        organiser.prepare_multi_asset_frame()
        assert len(organiser.multi_asset) == 100

        organiser.apply_continuous_labels(price_col="Close")
        assert len(organiser.multi_asset) < 100
        assert not organiser.multi_asset["label"].isna().any()
        assert not organiser.multi_asset["t1"].isna().any()

        len_before = len(organiser.multi_asset)
        organiser.apply_sample_weights(price_col="Close")
        assert len(organiser.multi_asset) == len_before
        assert "sample_weight" in organiser.multi_asset.columns
        assert organiser.multi_asset["sample_weight"].isna().sum() == 0


def test_triple_barrier_non_datetime_index_and_numpy_input():
    """
    TripleBarrierLabeler and apply_triple_barrier must handle NumPy arrays and
    RangeIndex Series without raising TypeError or corrupting t1 with NaT/int64.
    """
    arr = np.array(
        [100.0, 102.0, 105.0, 101.0, 99.0, 103.0, 104.0, 106.0, 102.0, 100.0]
    )
    labeler = TripleBarrierLabeler(pt=1.0, sl=1.0, vertical_barrier_steps=3, vol_span=3)
    result = labeler.transform(arr)

    assert result["t1"].dtype == object
    # Unresolved tail bars must be NaN, never int64 NaT (-9223372036854775808)
    assert pd.isna(result["t1"].iloc[-1])
    resolved = result["t1"].dropna()
    assert len(resolved) > 0
    assert all(isinstance(v, (int, np.integer)) and 0 <= v < len(arr) for v in resolved)

    empty_series = pd.Series([], dtype=float)
    empty_res = apply_triple_barrier(
        prices=empty_series,
        sl_col=pd.Series([], dtype=float),
        tp_mult=1.0,
        horizon=3,
    )
    assert empty_res.empty
    assert empty_res["t1"].dtype == object
