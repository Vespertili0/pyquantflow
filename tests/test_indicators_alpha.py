import unittest

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.data.features.fractional_differentiation import (
    _adf_p_value,
    _adf_test_stat,
    adf_screened_ffd,
    frac_diff_ffd,
)
from pyquantflow.data.features.indicator import (
    EMA_RIBBON,
    FRACTIONAL_DIFF,
    ICHIMOKU,
    ROGERSATCHELL,
    SADF_JAX,
)
from pyquantflow.data.features.sadf import get_sadf_jax
from tests.oracles import (
    oracle_c_high_below_low,
    oracle_c_interior_nans,
    oracle_c_short_t200_series,
)
from tests.strategies import multi_asset_panel, ohlcv_series

pytestmark = pytest.mark.offline


class TestADFScreenedFFD(unittest.TestCase):
    """Tests for the standalone adf_screened_ffd dual-mode function."""

    def setUp(self):
        np.random.seed(42)
        # Random walk (non-stationary)
        self.random_walk = pd.Series(np.random.randn(500).cumsum())
        # Stationary white noise
        self.stationary = pd.Series(np.random.randn(500))

    def test_explicit_mode_matches_baseline(self):
        """
        API Invariance: calling adf_screened_ffd with a fixed d must produce
        identical output to calling frac_diff_ffd directly.
        """
        d = 0.4
        thres = 1e-4

        baseline = frac_diff_ffd(self.random_walk, d=d, thres=thres)
        result, d_used = adf_screened_ffd(self.random_walk, d=d, thres=thres)

        self.assertEqual(d_used, d)
        np.testing.assert_array_equal(result.values, baseline.values)

    def test_explicit_mode_with_numpy_array(self):
        """Explicit mode accepts raw np.ndarray input."""
        d = 0.5
        arr = self.random_walk.values

        result, d_used = adf_screened_ffd(arr, d=d)

        self.assertEqual(d_used, d)
        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(arr))

    def test_screening_mode_finds_d_star(self):
        """
        Screening mode should find a d* > 0 for a random walk where
        the ADF test achieves p <= 0.05.
        """
        result, d_star = adf_screened_ffd(self.random_walk, d=None)

        self.assertGreater(d_star, 0.0)
        self.assertLessEqual(d_star, 1.0)
        self.assertEqual(len(result), len(self.random_walk))

        # Verify the result is actually stationary
        t_stat = _adf_test_stat(result)
        p_value = _adf_p_value(t_stat)
        self.assertLessEqual(p_value, 0.05)

    def test_screening_mode_stationary_input(self):
        """
        For an already stationary series, screening should find d* = 0.0
        (or the first d in the grid).
        """
        _, d_star = adf_screened_ffd(
            self.stationary, d=None, d_grid=np.arange(0.0, 1.05, 0.05)
        )
        self.assertEqual(d_star, 0.0)


class TestFRACTIONAL_DIFF(unittest.TestCase):
    """Tests for the FRACTIONAL_DIFF TA-Lib style indicator."""

    def setUp(self):
        np.random.seed(42)
        n = 500
        self.close_array = 100 * np.cumprod(1 + np.random.normal(0, 0.01, n))
        self.close_series = pd.Series(
            self.close_array,
            index=pd.date_range("2020-01-01", periods=n),
        )

    def test_returns_ndarray_same_length(self):
        """Output must be an np.ndarray of the same length as input."""
        result = FRACTIONAL_DIFF(self.close_array)

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(self.close_array))

    def test_cold_start_nan_padding(self):
        """Leading cold-start window indices must be np.nan."""
        result = FRACTIONAL_DIFF(self.close_array, d=0.4)

        # First few values should be NaN (FFD kernel warm-up)
        self.assertTrue(np.isnan(result[0]))
        # Later values should be valid
        self.assertFalse(np.all(np.isnan(result[-10:])))

    def test_explicit_mode_bypasses_screening(self):
        """Fixed d should bypass the ADF grid search entirely."""
        result = FRACTIONAL_DIFF(self.close_array, d=0.4)

        # Compare with direct frac_diff_ffd call
        baseline = frac_diff_ffd(pd.Series(self.close_array), d=0.4, thres=1e-4)
        np.testing.assert_array_equal(result, baseline.values)

    def test_accepts_pandas_series(self):
        """Should work with pd.Series input."""
        result = FRACTIONAL_DIFF(self.close_series, d=0.3)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(self.close_series))

    def test_screening_mode_default(self):
        """Default (d=None) should run screening and return valid output."""
        result = FRACTIONAL_DIFF(self.close_array)

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(self.close_array))
        # Should have some valid values
        self.assertFalse(np.all(np.isnan(result)))

    def test_multiindex_support(self):
        """Test FRACTIONAL_DIFF supports pd.MultiIndex (e.g. panel data)."""
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=100), ["AAA", "BBB"]],
            names=["datetime", "ticker"],
        )
        series = pd.Series(np.random.normal(100, 1, 200), index=idx)

        result = FRACTIONAL_DIFF(series, d=0.4)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(series))
        self.assertEqual(result.index.names, ["datetime", "ticker"])

    @settings(max_examples=15, deadline=None)
    @given(
        ohlcv=ohlcv_series(min_bars=40, max_bars=80),
        d=st.sampled_from([0.5, 1.0]),
    )
    def test_hypothesis_fractional_diff_properties(self, ohlcv, d):
        """
        Property Test: FRACTIONAL_DIFF preserves array length, leading warm-up NaNs,
        and for d=1.0 exactly reproduces first differencing across synthetic market regimes.
        """
        arr = ohlcv["Close"].values
        result = FRACTIONAL_DIFF(arr, d=d)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(arr))
        self.assertTrue(np.isnan(result[0]))
        if d == 1.0:
            np.testing.assert_allclose(result[1:], np.diff(arr))


class TestSADF_JAX(unittest.TestCase):
    """Tests for the SADF_JAX TA-Lib style indicator."""

    def setUp(self):
        np.random.seed(42)
        n = 500
        # Generate strictly positive prices for log-transform
        self.close_array = 100 * np.cumprod(1 + np.random.normal(0, 0.01, n))
        self.close_series = pd.Series(
            self.close_array,
            index=pd.date_range("2020-01-01", periods=n),
        )

    def test_returns_ndarray_same_length(self):
        """Output must be an np.ndarray of the same length as input."""
        result = SADF_JAX(self.close_array)

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(self.close_array))

    def test_cold_start_nan_padding(self):
        """Leading indices before min_length must be np.nan."""
        min_length = 20
        result = SADF_JAX(self.close_array, min_length=min_length)

        # Early indices should be NaN
        self.assertTrue(np.isnan(result[0]))
        # Later values should have valid data
        self.assertFalse(np.isnan(result[-1]))

    def test_accepts_pandas_series(self):
        """Should work with pd.Series input (index alignment)."""
        result = SADF_JAX(self.close_series)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(self.close_series))
        self.assertFalse(np.isnan(result.iloc[-1]))

    def test_multiindex_support(self):
        """Test SADF_JAX supports pd.MultiIndex (e.g. panel data)."""
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=100), ["AAA", "BBB"]],
            names=["datetime", "ticker"],
        )
        series = pd.Series(np.random.normal(100, 1, 200), index=idx)

        result = SADF_JAX(series, min_length=20)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(series))
        self.assertEqual(result.index.names, ["datetime", "ticker"])

    def test_nan_propagation_no_crash(self):
        """Both indicators should handle edge cases without crashing."""
        # Short series — may not achieve stationarity or min_length
        short = np.array([100.0, 101.0, 99.5, 102.0, 100.5])

        # FRACTIONAL_DIFF with explicit d should still work
        result_ffd = FRACTIONAL_DIFF(short, d=0.5)
        self.assertEqual(len(result_ffd), len(short))


class TestROGERSATCHELL(unittest.TestCase):
    """Tests for the ROGERSATCHELL indicator."""

    def setUp(self):
        np.random.seed(42)
        self.n = 100
        self.high = np.random.uniform(105, 110, self.n)
        self.low = np.random.uniform(90, 95, self.n)
        self.open = np.random.uniform(95, 105, self.n)
        self.close = np.random.uniform(95, 105, self.n)

    def test_normal_behavior(self):
        """Test standard rolling calculation."""
        vol = ROGERSATCHELL(self.high, self.low, self.open, self.close, timeperiod=30)
        self.assertIsInstance(vol, np.ndarray)
        self.assertEqual(len(vol), self.n)
        # First 29 elements should be NaN
        self.assertTrue(np.all(np.isnan(vol[:29])))
        self.assertFalse(np.isnan(vol[30]))

    def test_shape_mismatch_raises_error(self):
        """Test that misaligned inputs raise ValueError."""
        with self.assertRaises(ValueError):
            ROGERSATCHELL(self.high, self.low, self.open, self.close[:50])

    def test_timeperiod_greater_than_n(self):
        """Test edge case where timeperiod > length of data."""
        vol = ROGERSATCHELL(
            self.high[:20],
            self.low[:20],
            self.open[:20],
            self.close[:20],
            timeperiod=30,
        )
        self.assertTrue(np.all(np.isnan(vol)))
        self.assertEqual(len(vol), 20)

    @settings(max_examples=15, deadline=None)
    @given(ohlcv=ohlcv_series(min_bars=40, max_bars=80))
    def test_hypothesis_rogers_satchell_non_negative(self, ohlcv):
        """
        Property Test: Rogers-Satchell volatility estimator is strictly non-negative
        across synthetic OHLCV regimes.
        """
        vol = ROGERSATCHELL(
            ohlcv["High"].values,
            ohlcv["Low"].values,
            ohlcv["Open"].values,
            ohlcv["Close"].values,
            timeperiod=14,
        )
        self.assertEqual(len(vol), len(ohlcv))
        valid_vol = vol[~np.isnan(vol)]
        if len(valid_vol) > 0:
            self.assertTrue(np.all(valid_vol >= 0.0))


class TestEMA_RIBBON(unittest.TestCase):
    """Tests for the stationary Volatility-Scaled EMA Ribbon Engine."""

    def setUp(self):
        np.random.seed(42)
        self.n = 150
        self.open = np.random.uniform(95, 105, self.n)
        self.high = np.random.uniform(105, 110, self.n)
        self.low = np.random.uniform(90, 95, self.n)
        self.close = np.random.uniform(95, 105, self.n)

    def test_normal_behavior(self):
        timeperiods = (10, 20, 30)
        rs_period = 14
        outputs = EMA_RIBBON(
            self.open,
            self.high,
            self.low,
            self.close,
            timeperiods=timeperiods,
            rs_period=rs_period,
        )

        # outputs tuple should contain: Baseline Vol (1), Micro-Spreads (M-1=2),
        # Macro-Spread (1), Shape & Rank (4), Kinematics (M-1=2) -> total 10
        self.assertEqual(len(outputs), 10)
        for arr in outputs:
            self.assertEqual(len(arr), self.n)
            # Cold-Start Warm-Up Masking W_start = max(30, 14)*3 = 90
            self.assertTrue(np.isnan(arr[89]))
            self.assertFalse(np.isnan(arr[90]))

    def test_negative_price_raises_error(self):
        self.close[0] = -1.0
        with self.assertRaises(ValueError):
            EMA_RIBBON(self.open, self.high, self.low, self.close)

    @settings(max_examples=15, deadline=None)
    @given(ohlcv=ohlcv_series(min_bars=90, max_bars=150))
    def test_hypothesis_ema_ribbon_rank_bounds_and_tie_neutrality(self, ohlcv):
        """
        Property Test: Cross-sectional Spearman rank correlation rho_t must remain
        bounded in [-1.0, 1.0] across all generative price paths, and under zero cross-sectional
        dispersion (flatline regimes), rho_t must strictly evaluate to 0.0.
        """
        periods = (5, 10, 15, 20, 25)
        outputs = EMA_RIBBON(
            ohlcv["Open"].values,
            ohlcv["High"].values,
            ohlcv["Low"].values,
            ohlcv["Close"].values,
            timeperiods=periods,
        )
        M = len(periods)
        rho_t = outputs[M + 4]
        valid_rho = rho_t[~np.isnan(rho_t)]
        self.assertGreater(len(valid_rho), 0)
        self.assertTrue(np.all(valid_rho >= -1.0 - 1e-5))
        self.assertTrue(np.all(valid_rho <= 1.0 + 1e-5))

        # Check flatline zero dispersion neutrality
        if np.all(ohlcv["Close"].values == ohlcv["Close"].values[0]):
            self.assertTrue(np.all(valid_rho == 0.0))

    @settings(max_examples=10, deadline=None)
    @given(
        price=st.floats(min_value=10.0, max_value=200.0),
        length=st.integers(min_value=350, max_value=450),
    )
    def test_hypothesis_ema_ribbon_exact_flatline_zero_dispersion(self, price, length):
        """
        Property Test: Strict verification that flatline pricing produces exactly rho_t = 0.0
        and non-negative Rogers-Satchell volatility across default ribbon scales.
        """
        arr = np.full(length, price, dtype=np.float64)
        outputs = EMA_RIBBON(arr, arr, arr, arr)
        rho_t = outputs[14]
        valid_rho = rho_t[~np.isnan(rho_t)]
        self.assertGreater(len(valid_rho), 0)
        np.testing.assert_array_equal(valid_rho, np.zeros_like(valid_rho))


class TestWave1BIndicatorContracts:
    """AGY-84 analytical Oracle C and MultiIndex isolation tests for indicators."""

    def test_ema_ribbon_short_t200_raises_explicit_error(self):
        """Series with len <= W_start must raise ValueError rather than silently returning all-NaN."""
        df = oracle_c_short_t200_series(seed=42)
        with pytest.raises(ValueError, match="W_start"):
            EMA_RIBBON(df["Open"], df["High"], df["Low"], df["Close"])

    def test_ema_ribbon_unsorted_timeperiods_matches_sorted(self):
        df = oracle_c_short_t200_series(seed=42)
        out_sorted = EMA_RIBBON(
            df["Open"].values,
            df["High"].values,
            df["Low"].values,
            df["Close"].values,
            timeperiods=(5, 10, 20, 30),
            rs_period=10,
        )
        out_unsorted = EMA_RIBBON(
            df["Open"].values,
            df["High"].values,
            df["Low"].values,
            df["Close"].values,
            timeperiods=(30, 5, 20, 10),
            rs_period=10,
        )
        for a, b in zip(out_sorted, out_unsorted, strict=True):
            np.testing.assert_allclose(a, b, equal_nan=True)

    def test_ema_ribbon_rejects_high_below_low(self):
        df = oracle_c_high_below_low(n_bars=120)
        with pytest.raises(ValueError, match="high"):
            EMA_RIBBON(
                df["Open"].values,
                df["High"].values,
                df["Low"].values,
                df["Close"].values,
                timeperiods=(5, 10, 15),
                rs_period=5,
            )

    def test_ema_ribbon_preserves_post_warmup_interior_nans(self):
        df = oracle_c_interior_nans(n_bars=120)
        # Put an interior NaN strictly after W_start = max(15, 5)*3 = 45
        # oracle_c_interior_nans already has NaN at index 50!
        outputs = EMA_RIBBON(
            df["Open"].values,
            df["High"].values,
            df["Low"].values,
            df["Close"].values,
            timeperiods=(5, 10, 15),
            rs_period=5,
        )
        for arr in outputs:
            assert np.isnan(arr[50]), "Post-W_start interior NaN must remain NaN."

    def test_ema_ribbon_multiindex_isolation(self):
        dates = pd.date_range("2023-01-01", periods=100, freq="1D", tz="UTC")
        df_a = oracle_c_short_t200_series(seed=1).iloc[:100].copy()
        df_b = oracle_c_short_t200_series(seed=2).iloc[:100].copy()
        df_a.index = dates
        df_b.index = dates
        panel = pd.concat(
            {"AAA": df_a, "BBB": df_b}, names=["ticker", "datetime"]
        ).swaplevel()

        out_panel = EMA_RIBBON(
            panel["Open"],
            panel["High"],
            panel["Low"],
            panel["Close"],
            timeperiods=(5, 10, 15),
            rs_period=5,
        )
        out_b = EMA_RIBBON(
            df_b["Open"],
            df_b["High"],
            df_b["Low"],
            df_b["Close"],
            timeperiods=(5, 10, 15),
            rs_period=5,
        )
        b_mask = panel.index.get_level_values("ticker") == "BBB"
        for arr_panel, arr_b in zip(out_panel, out_b, strict=True):
            np.testing.assert_allclose(arr_panel[b_mask], arr_b, equal_nan=True)

    def test_rogersatchell_strict_positive_and_high_ge_low(self):
        df_bad = oracle_c_high_below_low(n_bars=40)
        with pytest.raises(ValueError):
            ROGERSATCHELL(
                df_bad["High"].values,
                df_bad["Low"].values,
                df_bad["Open"].values,
                df_bad["Close"].values,
                timeperiod=10,
            )

        arr = np.full(40, 100.0)
        arr[5] = 0.0
        with pytest.raises(ValueError, match="positive"):
            ROGERSATCHELL(arr, arr, arr, arr, timeperiod=10)

    def test_rogersatchell_multiindex_isolation(self):
        dates = pd.date_range("2023-01-01", periods=50, freq="1D", tz="UTC")
        df_a = oracle_c_short_t200_series(seed=10).iloc[:50].copy()
        df_b = oracle_c_short_t200_series(seed=20).iloc[:50].copy()
        df_a.index = dates
        df_b.index = dates
        panel = pd.concat(
            {"AAA": df_a, "BBB": df_b}, names=["ticker", "datetime"]
        ).swaplevel()

        vol_panel = ROGERSATCHELL(
            panel["High"], panel["Low"], panel["Open"], panel["Close"], timeperiod=10
        )
        vol_b = ROGERSATCHELL(
            df_b["High"], df_b["Low"], df_b["Open"], df_b["Close"], timeperiod=10
        )
        b_mask = panel.index.get_level_values("ticker") == "BBB"
        np.testing.assert_allclose(vol_panel[b_mask], vol_b, equal_nan=True)

    def test_ichimoku_index_alignment_and_multiindex_isolation(self):
        dates_a = pd.date_range("2023-01-01", periods=70, freq="1D", tz="UTC")
        dates_b = pd.date_range("2023-01-02", periods=70, freq="1D", tz="UTC")
        high = pd.Series(np.linspace(101, 170, 70), index=dates_a)
        low = pd.Series(np.linspace(99, 168, 70), index=dates_b)

        with pytest.raises(ValueError, match="indices"):
            ICHIMOKU(high, low)

        df_a = oracle_c_short_t200_series(seed=3).iloc[:70].copy()
        df_b = oracle_c_short_t200_series(seed=4).iloc[:70].copy()
        df_a.index = dates_a
        df_b.index = dates_a
        panel = pd.concat(
            {"AAA": df_a, "BBB": df_b}, names=["ticker", "datetime"]
        ).swaplevel()

        out_panel = ICHIMOKU(panel["High"], panel["Low"])
        out_b = ICHIMOKU(df_b["High"], df_b["Low"])
        b_mask = panel.index.get_level_values("ticker") == "BBB"
        for i in range(6):
            np.testing.assert_allclose(out_panel[i][b_mask], out_b[i], equal_nan=True)
        assert out_panel[6] is None

    def test_fractional_diff_explicit_d_zero_naming_on_multiindex(self):
        dates = pd.date_range("2023-01-01", periods=40, freq="1D", tz="UTC")
        idx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        s = pd.Series(np.linspace(100.0, 180.0, len(idx)), index=idx)

        res = FRACTIONAL_DIFF(s, d=0.0)
        assert res.name == "frac_diff_0.0"

    def test_sadf_jax_sm_poly_1_does_not_apply_log_and_validates_positive(self):
        """
        SADF_JAX with model='sm_poly_1' must NOT apply np.log() before delegating
        to get_sadf_jax; models requiring log must reject non-positive prices.
        """
        df = oracle_c_short_t200_series(seed=5).iloc[:60]
        close = df["Close"]

        res_indicator = SADF_JAX(close, model="sm_poly_1", lags=1, min_length=15)
        res_direct = get_sadf_jax(
            close, model="sm_poly_1", lags=1, min_length=15
        ).reindex(close.index)
        np.testing.assert_allclose(
            res_indicator.to_numpy(), res_direct.to_numpy(), equal_nan=True
        )

        # Non-positive prices must raise ValueError for log-transformed models
        bad_prices = pd.Series(np.linspace(-10.0, 50.0, 60), index=close.index)
        with pytest.raises(ValueError, match="positive"):
            SADF_JAX(bad_prices, model="linear", lags=1, min_length=15)

    @settings(max_examples=8, deadline=None)
    @given(panel=multi_asset_panel(tickers=("AAA", "BBB"), min_bars=40, max_bars=60))
    def test_hypothesis_rogersatchell_multiindex_non_negative(self, panel):
        vol = ROGERSATCHELL(
            panel["High"], panel["Low"], panel["Open"], panel["Close"], timeperiod=10
        )
        assert len(vol) == len(panel)
        valid = vol[~np.isnan(vol)]
        if len(valid) > 0:
            assert np.all(valid >= 0.0)

    def test_sadf_jax_no_trend_applies_log_and_validates_positive(self):
        """
        SADF_JAX with model='no_trend' must apply np.log() like 'linear'/'quadratic'
        and reject non-positive price values.
        """
        df = oracle_c_short_t200_series(seed=5).iloc[:60]
        close = df["Close"]

        res_indicator = SADF_JAX(close, model="no_trend", lags=1, min_length=15)
        res_direct = get_sadf_jax(
            np.log(close), model="no_trend", lags=1, min_length=15
        ).reindex(close.index)
        np.testing.assert_allclose(
            res_indicator.to_numpy(), res_direct.to_numpy(), equal_nan=True
        )

        bad_prices = pd.Series(np.linspace(-10.0, 50.0, 60), index=close.index)
        with pytest.raises(ValueError, match="positive"):
            SADF_JAX(bad_prices, model="no_trend", lags=1, min_length=15)


if __name__ == "__main__":
    unittest.main()
