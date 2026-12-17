"""
Offline TDD tests for scikit-learn feature transformers and forward-looking
labelling wrappers in ``pyquantflow.data.sk_transformers``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from sklearn.base import BaseEstimator, TransformerMixin

from pyquantflow.data.sk_transformers import (
    FractionalDiffTransformer,
    GSADFTransformer,
    TrendScanningTransformer,
    TripleBarrierLabeler,
)
from tests.oracles import oracle_c_short_t200_series
from tests.strategies import multi_asset_panel, non_unique_index_frame

pytestmark = pytest.mark.offline


class TestFeatureTransformersMultiIndexAndParams:
    """Tests for causal feature transformers (FractionalDiffTransformer, GSADFTransformer)."""

    def test_fractional_diff_transformer_multiindex_isolation(self):
        """MultiIndex panels must be transformed per ticker with zero cross-ticker bleed."""
        dates = pd.date_range("2023-01-01", periods=60, freq="1D", tz="UTC")
        rng = np.random.default_rng(42)
        s_a = pd.Series(
            100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 60))), index=dates
        )
        s_b = pd.Series(
            500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 60))), index=dates
        )

        midx = pd.MultiIndex.from_arrays(
            [
                np.concatenate([dates, dates]),
                ["AAA"] * 60 + ["BBB"] * 60,
            ],
            names=["datetime", "ticker"],
        )
        panel_df = pd.DataFrame(
            {"Close": np.concatenate([s_a.values, s_b.values])}, index=midx
        )
        panel_s = panel_df["Close"]

        t = FractionalDiffTransformer(d=0.4, thres=1e-3)
        out_df = t.fit_transform(panel_df)
        out_s = t.fit_transform(panel_s)

        expected_a = t.transform(s_a)
        expected_b = t.transform(s_b)

        np.testing.assert_allclose(
            out_df.xs("AAA", level="ticker")["Close"].to_numpy(),
            expected_a.to_numpy(),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            out_df.xs("BBB", level="ticker")["Close"].to_numpy(),
            expected_b.to_numpy(),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            out_s.xs("BBB", level="ticker").to_numpy(),
            expected_b.to_numpy(),
            equal_nan=True,
        )

    def test_gsadf_transformer_honours_add_trend(self):
        """add_trend=True must include a trend term and differ from add_trend=False."""
        df = oracle_c_short_t200_series(seed=17)
        log_close = np.log(df["Close"].iloc[:80])

        res_no_trend = GSADFTransformer(
            min_length=20, add_trend=False, lags=1
        ).fit_transform(log_close)
        res_with_trend = GSADFTransformer(
            min_length=20, add_trend=True, lags=1
        ).fit_transform(log_close)

        assert len(res_no_trend) == len(log_close)
        assert len(res_with_trend) == len(log_close)
        valid = res_no_trend.notna() & res_with_trend.notna()
        assert valid.any()
        assert not np.allclose(
            res_no_trend.loc[valid].to_numpy(),
            res_with_trend.loc[valid].to_numpy(),
        )

    def test_gsadf_transformer_multiindex_isolation(self):
        """GSADFTransformer must isolate tickers on MultiIndex panels."""
        dates = pd.date_range("2023-01-01", periods=50, freq="1D", tz="UTC")
        rng = np.random.default_rng(7)
        s_a = pd.Series(
            np.log(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 50)))), index=dates
        )
        s_b = pd.Series(
            np.log(500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 50)))), index=dates
        )

        midx = pd.MultiIndex.from_arrays(
            [np.concatenate([dates, dates]), ["AAA"] * 50 + ["BBB"] * 50],
            names=["datetime", "ticker"],
        )
        panel_s = pd.Series(
            np.concatenate([s_a.values, s_b.values]), index=midx, name="Close"
        )

        t = GSADFTransformer(min_length=15, add_trend=False, lags=1)
        out_panel = t.fit_transform(panel_s)
        expected_b = t.transform(s_b)

        np.testing.assert_allclose(
            out_panel.xs("BBB", level="ticker").to_numpy(),
            expected_b.to_numpy(),
            equal_nan=True,
        )

    @settings(max_examples=10, deadline=None)
    @given(panel=multi_asset_panel(tickers=("AAA", "BBB"), min_bars=35, max_bars=55))
    def test_hypothesis_fractional_diff_multiindex_preserves_index(self, panel):
        t = FractionalDiffTransformer(d=0.5, thres=1e-2)
        out = t.transform(panel[["Close"]])
        assert isinstance(out, pd.DataFrame)
        assert out.index.equals(panel.index)
        assert out.shape == (len(panel), 1)


class TestForwardLookingLabellersAntiLeakage:
    """Tests for TripleBarrierLabeler and TrendScanningTransformer contracts."""

    def test_forward_looking_labellers_do_not_inherit_transformer_mixin(self):
        """
        Forward-looking labellers must inherit BaseEstimator only (NOT TransformerMixin)
        to prevent accidental inclusion in sklearn feature Pipelines via fit_transform.
        """
        tb = TripleBarrierLabeler()
        ts = TrendScanningTransformer()

        assert isinstance(tb, BaseEstimator)
        assert isinstance(ts, BaseEstimator)
        assert not isinstance(tb, TransformerMixin)
        assert not isinstance(ts, TransformerMixin)
        assert not hasattr(tb, "fit_transform")
        assert not hasattr(ts, "fit_transform")

    def test_triple_barrier_labeler_default_price_col_and_no_silent_fallback(self):
        df = oracle_c_short_t200_series(seed=5).iloc[:40]
        tb = TripleBarrierLabeler(vertical_barrier_steps=5)
        assert tb.price_col == "Close"

        out = tb.fit(df).transform(df)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["label", "t1", "tbl_return"]
        assert len(out) == len(df)

        # Missing price_col must raise ValueError rather than silently falling back to iloc[:, 0]
        df_missing = df.rename(columns={"Close": "AdjClose"})
        with pytest.raises(ValueError, match="Close"):
            tb.transform(df_missing)

    def test_triple_barrier_labeler_dynamic_ewma_vol_not_hardcoded_constant(self):
        """
        When vol_col is None, TripleBarrierLabeler must estimate dynamic EWMA
        volatility rather than using a hardcoded 0.01 constant.
        """
        dates = pd.date_range("2023-01-01", periods=60, freq="1D", tz="UTC")
        rng = np.random.default_rng(101)
        # High-volatility asset (~5% daily moves) where 1% constant barriers differ drastically
        close = pd.Series(
            100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.05, 60))), index=dates
        )
        df = pd.DataFrame({"Close": close, "fixed_vol": 0.01}, index=dates)

        out_dynamic = TripleBarrierLabeler(
            price_col="Close", vol_col=None, vertical_barrier_steps=5
        ).transform(df)
        out_fixed = TripleBarrierLabeler(
            price_col="Close", vol_col="fixed_vol", vertical_barrier_steps=5
        ).transform(df)

        # Dynamic volatility barriers should not be identical to hardcoded 0.01 barriers
        assert not out_dynamic["label"].equals(out_fixed["label"])

    def test_trend_scanning_transformer_no_mutable_default_windows(self):
        t1 = TrendScanningTransformer()
        t2 = TrendScanningTransformer()
        assert t1.windows is None
        assert t2.windows is None

    def test_trend_scanning_transformer_preserves_t1_on_multi_column_df(self):
        df = oracle_c_short_t200_series(seed=3).iloc[:40][["Open", "Close"]]
        ts = TrendScanningTransformer(windows=[5, 10])
        out = ts.fit(df).transform(df)

        assert isinstance(out, pd.DataFrame)
        assert len(out) == len(df)
        assert "Open_t_value" in out.columns
        assert "Open_t1" in out.columns
        assert "Close_t_value" in out.columns
        assert "Close_t1" in out.columns

    @settings(max_examples=10, deadline=None)
    @given(df=non_unique_index_frame(min_rows=15, max_rows=30, multi_index=False))
    def test_hypothesis_trend_scanning_duplicate_index_no_crash(self, df):
        ts = TrendScanningTransformer(windows=[5, 8])
        out = ts.transform(df[["f1", "Close"]])
        assert len(out) == len(df)
        assert out.index.equals(df.index)

    def test_trend_scanning_transformer_rejects_duplicate_multiindex(self):
        """Duplicate MultiIndex keys must fail fast via apply_by_ticker instead of bleeding across tickers."""
        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        dup_dates = dates.insert(2, dates[2])
        midx = pd.MultiIndex.from_arrays(
            [
                np.concatenate([dup_dates, dates]),
                ["AAA"] * len(dup_dates) + ["BBB"] * len(dates),
            ],
            names=["datetime", "ticker"],
        )
        panel = pd.DataFrame(
            {"Close": np.linspace(100.0, 120.0, len(midx))}, index=midx
        )
        ts = TrendScanningTransformer(windows=[3, 5])
        with pytest.raises(ValueError, match="Duplicate"):
            ts.transform(panel)

    def test_trend_scanning_transformer_multiindex_isolation(self):
        """Unique MultiIndex panels must be scanned per ticker with zero cross-ticker t1/t_value bleed."""
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        s_a = pd.Series(np.linspace(100.0, 130.0, 30), index=dates, name="Close")
        s_b = pd.Series(np.linspace(500.0, 470.0, 30), index=dates, name="Close")
        midx = pd.MultiIndex.from_arrays(
            [np.concatenate([dates, dates]), ["AAA"] * 30 + ["BBB"] * 30],
            names=["datetime", "ticker"],
        )
        panel = pd.DataFrame(
            {"Close": np.concatenate([s_a.to_numpy(), s_b.to_numpy()])}, index=midx
        )

        ts = TrendScanningTransformer(windows=[3, 5])
        out_panel = ts.transform(panel)
        out_a = ts.transform(s_a)

        np.testing.assert_allclose(
            out_panel.xs("AAA", level="ticker")["t_value"].to_numpy(),
            out_a["t_value"].to_numpy(),
            equal_nan=True,
        )
        aaa_t1 = out_panel.xs("AAA", level="ticker")["t1"].dropna()
        assert all(not isinstance(val, tuple) for val in aaa_t1), (
            "AAA t1 values must not contain cross-ticker MultiIndex tuples."
        )

    def test_triple_barrier_labeler_uses_geometric_barriers_matching_factory(
        self, oracle_a_extreme_vol
    ):
        """TripleBarrierLabeler must use geometric barriers matching TripleBarrierLabelFactory."""
        from pyquantflow.data.labels.factory import TripleBarrierLabelFactory

        df = oracle_a_extreme_vol.ohlcv.copy()
        tb = TripleBarrierLabeler(
            price_col="Close",
            vertical_barrier_steps=oracle_a_extreme_vol.horizon,
            pt=oracle_a_extreme_vol.pt_mult,
            sl=oracle_a_extreme_vol.sl_mult,
            vol_span=oracle_a_extreme_vol.vol_span,
        )
        factory = TripleBarrierLabelFactory(
            pt_mult=oracle_a_extreme_vol.pt_mult,
            sl_mult=oracle_a_extreme_vol.sl_mult,
            horizon=oracle_a_extreme_vol.horizon,
            vol_span=oracle_a_extreme_vol.vol_span,
        )

        res_labeler = tb.transform(df)
        res_factory = factory.generate_labels(df)

        pd.testing.assert_frame_equal(res_labeler, res_factory)
        valid_rets = res_labeler["tbl_return"].dropna()
        assert (valid_rets > -1.0).all()

    def test_triple_barrier_labeler_matches_factory_intrabar_ohlcv_parity(
        self, oracle_a_wick
    ):
        """
        Given identical OHLCV DataFrames and barrier multipliers, TripleBarrierLabeler
        and TripleBarrierLabelFactory must emit identical labels, t1 timestamps, and
        tbl_return values, including intrabar High/Low touches and wick stop-outs.
        """
        from pyquantflow.data.labels.factory import TripleBarrierLabelFactory

        dates = pd.date_range("2023-01-01", periods=25, freq="1D", tz="UTC")
        close = pd.Series(
            [100.0, 101.0, 99.0, 100.5, 100.0, 102.0, 100.2] + [100.0] * 18,
            index=dates,
        )
        high = close + 0.3
        low = close - 0.3
        # Bar 7: Low wicks down sharply (intrabar SL touch), Close recovers above entry
        low.iloc[7] = 85.0
        close.iloc[7] = 101.5
        # Bar 12: High wicks up sharply (intrabar TP touch), Close drops below entry
        high.iloc[12] = 115.0
        close.iloc[12] = 99.0

        df = pd.DataFrame(
            {"Open": close, "High": high, "Low": low, "Close": close}, index=dates
        )

        tb = TripleBarrierLabeler(
            price_col="Close",
            vertical_barrier_steps=4,
            pt=1.5,
            sl=1.0,
            vol_span=5,
        )
        factory = TripleBarrierLabelFactory(
            pt_mult=1.5, sl_mult=1.0, horizon=4, vol_span=5
        )

        res_labeler = tb.transform(df)
        res_factory = factory.generate_labels(df)
        pd.testing.assert_frame_equal(res_labeler, res_factory)

        # Intrabar SL stop-out at bar 7 must trigger label=0 for bar 6 even though Close=101.5
        assert res_labeler["label"].iloc[6] == 0.0
        assert res_labeler["t1"].iloc[6] == dates[7]
        assert res_labeler["tbl_return"].iloc[6] < 0.0

        # Lowercase OHLCV column parity
        df_lower = df.rename(columns=str.lower)
        tb_lower = TripleBarrierLabeler(
            price_col="close",
            vertical_barrier_steps=4,
            pt=1.5,
            sl=1.0,
            vol_span=5,
        )
        pd.testing.assert_frame_equal(
            tb_lower.transform(df_lower),
            factory.generate_labels(df_lower, price_col="close"),
        )

        # Oracle A wick OHLCV parity
        res_oracle_labeler = TripleBarrierLabeler(
            vertical_barrier_steps=oracle_a_wick.horizon,
            pt=oracle_a_wick.tp_mult,
            sl=1.0,
            vol_span=5,
        ).transform(oracle_a_wick.ohlcv)
        res_oracle_factory = TripleBarrierLabelFactory(
            pt_mult=oracle_a_wick.tp_mult,
            sl_mult=1.0,
            horizon=oracle_a_wick.horizon,
            vol_span=5,
        ).generate_labels(oracle_a_wick.ohlcv)
        pd.testing.assert_frame_equal(res_oracle_labeler, res_oracle_factory)

    def test_triple_barrier_labeler_flat_bars_and_multiindex_parity(self):
        """
        Flat/halted price bars (0.0 volatility) must resolve to timeout (1) in
        TripleBarrierLabeler, and MultiIndex panels must match per-ticker
        TripleBarrierLabelFactory outputs without cross-ticker bleed.
        """
        from pyquantflow.data.labels.factory import TripleBarrierLabelFactory

        n = 20
        dates = pd.date_range(
            "2023-01-01", periods=n, freq="1D", tz="UTC", name="datetime"
        )
        df_flat = pd.DataFrame(
            {"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0},
            index=dates,
        )
        close_wick = pd.Series(
            [100.0, 101.0, 99.5, 100.5, 100.0, 100.0, 102.0] + [100.0] * (n - 7),
            index=dates,
        )
        high_wick = close_wick + 0.2
        low_wick = close_wick - 0.2
        low_wick.iloc[7] = 80.0
        df_wick = pd.DataFrame(
            {
                "Open": close_wick,
                "High": high_wick,
                "Low": low_wick,
                "Close": close_wick,
            },
            index=dates,
        )

        midx = pd.MultiIndex.from_arrays(
            [np.concatenate([dates, dates]), ["AAA"] * n + ["BBB"] * n],
            names=["datetime", "ticker"],
        )
        panel = pd.DataFrame(
            {
                col: np.concatenate([df_wick[col].to_numpy(), df_flat[col].to_numpy()])
                for col in ("Open", "High", "Low", "Close")
            },
            index=midx,
        )

        tb = TripleBarrierLabeler(
            price_col="Close", vertical_barrier_steps=4, pt=1.0, sl=1.0, vol_span=5
        )
        factory = TripleBarrierLabelFactory(
            pt_mult=1.0, sl_mult=1.0, horizon=4, vol_span=5
        )

        res_panel = tb.transform(panel)
        res_aaa = factory.generate_labels(df_wick)
        res_bbb = factory.generate_labels(df_flat)

        pd.testing.assert_frame_equal(
            res_panel.xs("AAA", level="ticker"), res_aaa, check_freq=False
        )
        pd.testing.assert_frame_equal(
            res_panel.xs("BBB", level="ticker"), res_bbb, check_freq=False
        )
        # Flat ticker BBB full-horizon bars (indices 2..15) must all be timeout (1)
        np.testing.assert_array_equal(
            res_panel.xs("BBB", level="ticker")["label"].iloc[2 : n - 4].to_numpy(), 1.0
        )
