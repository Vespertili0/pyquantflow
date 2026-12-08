"""
Hypothesis property-based invariant tests for AGY-83 (Wave 1A):
Triple Barrier labelling, CUSUM filtering, Trend Scanning, and Sample Weights.

Strictly offline: uses Wave 0 ``tests/strategies.py`` generators with zero disk
DB or network access.
"""

from __future__ import annotations

import jax
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.data.labels.cusum import _run_cusum_for_alphas, get_cusum_events
from pyquantflow.data.labels.factory import TripleBarrierLabelFactory
from pyquantflow.data.labels.sample_weights import get_sample_weights
from pyquantflow.data.labels.trend_scanning import trend_scanning
from pyquantflow.data.labels.triple_barrier import apply_triple_barrier
from tests.strategies import (
    event_horizon_series,
    extreme_vol_ohlcv,
    interior_nan_ohlcv,
    ohlcv_series,
)

pytestmark = pytest.mark.offline


class TestTripleBarrierInvariants:
    @settings(max_examples=20, deadline=None)
    @given(df=ohlcv_series(min_bars=35, max_bars=75))
    def test_triple_barrier_execution_sign_and_horizon_bounds(self, df):
        """
        Across arbitrary OHLCV regimes, valid labels lie in {0, 1, 2}, t1 >= t0,
        SL hits with sl < entry always have tbl_return < 0 (even on wick recovery),
        and TP hits with tp > entry always have tbl_return > 0.
        """
        prices = df["Close"]
        sl_col = prices * 0.97
        tp_col = prices * 1.03

        res = apply_triple_barrier(
            prices=prices,
            sl_col=sl_col,
            tp_mult=1.0,
            horizon=5,
            tp_col=tp_col,
            high_col=df["High"],
            low_col=df["Low"],
        )
        valid = res.dropna(subset=["label", "t1"])
        if len(valid) > 0:
            assert set(valid["label"].values).issubset({0.0, 1.0, 2.0})
            assert (valid["t1"].values >= valid.index.values).all()

            sl_hits = valid[valid["label"] == 0.0]
            if len(sl_hits) > 0:
                assert (sl_hits["tbl_return"].values < 0.0).all()

            tp_hits = valid[valid["label"] == 2.0]
            if len(tp_hits) > 0:
                assert (tp_hits["tbl_return"].values > 0.0).all()

    @settings(max_examples=15, deadline=None)
    @given(df=extreme_vol_ohlcv(min_bars=30, max_bars=60))
    def test_factory_extreme_vol_never_produces_negative_sl_return(self, df):
        """
        Even under extreme volatility shocks where sl_mult * vol >= 1.0,
        TripleBarrierLabelFactory must always produce tbl_return > -1.0.
        """
        factory = TripleBarrierLabelFactory(
            pt_mult=1.5, sl_mult=1.5, horizon=5, vol_span=5
        )
        res = factory.generate_labels(df)
        valid_rets = res["tbl_return"].dropna()
        if len(valid_rets) > 0:
            assert (valid_rets.values > -1.0).all()


class TestCusumInvariants:
    @settings(max_examples=15, deadline=None)
    @given(df=ohlcv_series(min_bars=35, max_bars=75))
    def test_cusum_ordering_and_cpu_jax_bit_parity(self, df):
        """
        CUSUM events must be strictly increasing, unique, a subset of the input
        index, and identical bit-for-bit between CPU and JAX kernels even with
        jax_enable_x64=False.
        """
        returns = df["Close"].pct_change()
        threshold = 0.015

        events = get_cusum_events(returns, threshold=threshold)
        assert events.is_monotonic_increasing
        assert events.is_unique
        assert set(events).issubset(set(df.index))

        cpu_mask = [ts in events for ts in returns.index]
        vals = returns.to_numpy(dtype=np.float64)
        vol = np.full_like(vals, threshold)
        prev_x64 = bool(getattr(jax.config, "jax_enable_x64", False))
        try:
            jax.config.update("jax_enable_x64", False)
            jax_mask = np.asarray(
                _run_cusum_for_alphas(vals, vol, np.array([1.0], dtype=np.float64))[0],
                dtype=bool,
            ).tolist()
        finally:
            jax.config.update("jax_enable_x64", prev_x64)

        assert jax_mask == cpu_mask

    @settings(max_examples=15, deadline=None)
    @given(df=ohlcv_series(min_bars=30, max_bars=60, regime="flatline"))
    def test_cusum_flatline_zero_events(self, df):
        returns = df["Close"].pct_change()
        vol = returns.ewm(span=10).std()
        assert len(get_cusum_events(returns, threshold=vol)) == 0

    @settings(max_examples=15, deadline=None)
    @given(df=interior_nan_ohlcv(min_bars=30, max_bars=60))
    def test_cusum_interior_nan_cpu_jax_parity(self, df):
        returns = df["Close"].pct_change(fill_method=None)
        threshold = 0.02
        cpu_events = get_cusum_events(returns, threshold=threshold)
        cpu_mask = [ts in cpu_events for ts in returns.index]

        vals = returns.to_numpy(dtype=np.float64)
        vol = np.full_like(vals, threshold)
        jax_mask = np.asarray(
            _run_cusum_for_alphas(vals, vol, np.array([1.0], dtype=np.float64))[0],
            dtype=bool,
        ).tolist()
        assert jax_mask == cpu_mask


class TestTrendScanningInvariants:
    @settings(max_examples=15, deadline=None)
    @given(
        df=ohlcv_series(min_bars=35, max_bars=60, regime="drift"),
        scale=st.floats(min_value=0.01, max_value=1000.0),
    )
    def test_trend_scanning_no_lookahead_horizon_and_scale_invariance(self, df, scale):
        """
        For every interior row i where i + max(W) - 1 < n, t1[i] must equal
        index[i + max(W) - 1] (no P0 lookahead). Multiplying prices by any
        positive scale factor must leave t_value invariant.
        """
        windows = [5, 10, 15]
        prices = df["Close"]
        res = trend_scanning(prices, windows=windows)
        res_scaled = trend_scanning(prices * scale, windows=windows)

        max_w = max(windows)
        n = len(prices)
        for i in range(n - max_w + 1):
            assert res["t1"].iloc[i] == prices.index[i + max_w - 1]

        np.testing.assert_allclose(
            res_scaled["t_value"].dropna().values,
            res["t_value"].dropna().values,
            rtol=1e-6,
            atol=1e-8,
        )


class TestSampleWeightsInvariants:
    @settings(max_examples=20, deadline=None)
    @given(event_data=event_horizon_series())
    def test_sample_weights_bounds_and_utc_with_and_without_bar_index(self, event_data):
        t1, bar_index = event_data
        for bars in (bar_index, None):
            w = get_sample_weights(t1, bar_index=bars)
            assert len(w) == len(t1)
            assert (w.values > 0.0).all()
            assert (w.values <= 1.0 + 1e-12).all()
            assert str(w.index.tz) == "UTC"

    @settings(max_examples=20, deadline=None)
    @given(event_data=event_horizon_series(pattern="back_to_back"))
    def test_back_to_back_disjoint_events_unity_without_bar_index(self, event_data):
        t1, _ = event_data
        w = get_sample_weights(t1, bar_index=None)
        np.testing.assert_allclose(w.values, 1.0, atol=1e-12)

    @settings(max_examples=20, deadline=None)
    @given(event_data=event_horizon_series(pattern="instantaneous"))
    def test_instantaneous_events_positive_without_bar_index(self, event_data):
        t1, _ = event_data
        w = get_sample_weights(t1, bar_index=None)
        assert (w.values > 0.0).all()

    @settings(max_examples=15, deadline=None)
    @given(
        event_data=event_horizon_series(min_events=4, max_events=12),
        future_shock=st.floats(min_value=0.01, max_value=100.0),
    )
    def test_sample_weights_causal_no_future_return_leakage(
        self, event_data, future_shock
    ):
        """
        Mutating the final return must never alter weights.iloc[0] (no [0, T]
        median leakage).
        """
        t1, bar_index = event_data
        rets_a = pd.Series(np.linspace(0.0, 0.05, len(t1)), index=t1.index)
        rets_b = rets_a.copy()
        rets_b.iloc[-1] = future_shock

        w_a = get_sample_weights(t1, returns=rets_a, bar_index=bar_index)
        w_b = get_sample_weights(t1, returns=rets_b, bar_index=bar_index)
        assert w_a.iloc[0] == pytest.approx(w_b.iloc[0], rel=1e-12, abs=1e-12)
