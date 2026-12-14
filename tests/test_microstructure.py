"""
Unit tests for the Market Microstructure feature estimators.

Tests construct synthetic price series with known, analytically deterministic
bid-ask spreads so the estimators can be verified for approximate recovery.
"""

import unittest

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from pyquantflow.data.features.microstructure import CORWIN_SCHULTZ, ROLL_MEASURE
from tests.oracles import (
    oracle_c_bid_ask_bounce,
    oracle_c_high_below_low,
    oracle_c_interior_nans,
)
from tests.strategies import multi_asset_panel, ohlcv_series

pytestmark = pytest.mark.offline


class TestRollMeasure(unittest.TestCase):
    """Tests for the Roll (1984) effective spread estimator."""

    def _alternating_series(self, n: int, mid: float, half_spread: float) -> np.ndarray:
        """
        Constructs a price series that *perfectly* alternates between
        ``mid + half_spread`` and ``mid - half_spread``.

        Used only for structural tests (NaN padding, length checks).
        Do NOT use for spread-value recovery tests: a perfectly alternating
        series violates Roll's iid ``q_t`` assumption (``q_t`` alternates
        deterministically), causing the serial covariance to equal ``-s²``
        rather than ``-(s/2)²`` and producing a 2× overestimate.
        """
        prices = np.empty(n)
        for i in range(n):
            prices[i] = mid + half_spread if i % 2 == 0 else mid - half_spread
        return prices

    def _stochastic_bid_ask_series(
        self, n: int, mid: float, half_spread: float, seed: int = 42
    ) -> np.ndarray:
        """
        Constructs a price series with random (iid) bid-ask bounce:

        .. code-block:: text

            P_t = mid + half_spread * q_t,   q_t \u223c iid Uniform({-1, +1})

        Under Roll's model (iid ``q_t``):

        .. math::

            \\text{Cov}(\\Delta P_t, \\Delta P_{t-1})
            = -\\text{half\\_spread}^2

        so Roll's formula recovers
        ``spread = 2 * half_spread`` exactly in expectation.
        """
        rng = np.random.default_rng(seed)
        q = rng.choice([-1, 1], n)
        return (mid + half_spread * q).astype(np.float64)

    def test_deterministic_small_array(self):
        """Test exact expected values on a small known array from the docstring."""
        close = np.array([100.0, 100.5, 99.5, 100.5, 99.5, 100.5])
        result = ROLL_MEASURE(close, window=3)
        expected = np.array([np.nan, np.nan, np.nan, np.nan, 2.1602469, 2.30940108])
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)

    def test_output_length_matches_input(self):
        """Output array must be the same length as the input."""
        close = np.random.randn(50).cumsum() + 100
        result = ROLL_MEASURE(close, window=10)
        self.assertEqual(len(result), len(close))

    def test_leading_nans_for_cold_start(self):
        """First window+1 values must be NaN (cold-start padding)."""
        close = self._alternating_series(60, mid=100.0, half_spread=0.5)
        window = 15
        result = ROLL_MEASURE(close, window=window)
        nan_count = np.sum(np.isnan(result))
        # At minimum, the first window+1 positions must be NaN
        self.assertGreaterEqual(nan_count, window + 1)
        # Sanity: there should be some non-NaN values after the warm-up
        self.assertTrue(np.any(~np.isnan(result)))

    def test_spread_recovery_on_stochastic_series(self):
        """
        On a long stochastic bid-ask bounce series (iid q_t \u223c \u00b11), Roll's
        estimator should recover approximately ``2 * half_spread``.

        The stochastic series satisfies Roll's model assumption::

            Cov(\u0394P_t, \u0394P_{t-1}) = -(half_spread)\u00b2

        so Roll's formula gives ``spread = 2 * sqrt(half_spread\u00b2) = 2 * half_spread``.

        A 30 % relative tolerance accounts for finite-sample bias in the
        rolling covariance estimator.
        """
        half_spread = 0.25
        true_spread = 2.0 * half_spread
        n = 1000
        window = 100

        close = self._stochastic_bid_ask_series(n, mid=100.0, half_spread=half_spread)
        result = ROLL_MEASURE(close, window=window)

        # Evaluate on the non-NaN tail only
        valid = result[~np.isnan(result)]
        self.assertGreater(len(valid), 0, "No valid (non-NaN) outputs produced.")

        estimated_spread = np.nanmedian(valid)
        rel_error = abs(estimated_spread - true_spread) / true_spread
        self.assertLess(
            rel_error,
            0.30,
            f"Roll spread recovery error too large: estimated={estimated_spread:.4f}, "
            f"true={true_spread:.4f}, rel_error={rel_error:.2%}",
        )

    def test_nonnegative_outputs(self):
        """Roll spread estimates must be non-negative (clamped at 0)."""
        np.random.seed(7)
        close = np.random.randn(200).cumsum() + 100
        result = ROLL_MEASURE(close, window=20)
        valid = result[~np.isnan(result)]
        self.assertTrue(
            np.all(valid >= 0),
            f"Found negative Roll Measure values: {valid[valid < 0]}",
        )

    def test_accepts_pd_series(self):
        """Function must accept a pd.Series as well as np.ndarray."""
        import pandas as pd

        close = pd.Series(np.random.randn(50).cumsum() + 100)
        result = ROLL_MEASURE(close, window=10)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(close))

    def test_invalid_window_raises(self):
        """Window < 2 must raise a ValueError."""
        close = np.random.randn(30).cumsum() + 100
        with self.assertRaises(ValueError):
            ROLL_MEASURE(close, window=1)

    def test_short_series_returns_all_nans(self):
        """Series shorter than window+1 must return all NaN."""
        close = np.array([100.0, 101.0, 99.0])
        result = ROLL_MEASURE(close, window=10)
        self.assertTrue(np.all(np.isnan(result)))


class TestCorwinSchultz(unittest.TestCase):
    """Tests for the Corwin-Schultz (2012) high-low spread estimator."""

    def _synthetic_ohlc(self, n: int, mid: float, half_spread: float) -> tuple:
        """
        Constructs synthetic high/low arrays where the intraday range is
        entirely driven by the spread:
            H_t = mid * (1 + half_spread)
            L_t = mid * (1 - half_spread)

        This is a highly stylised setup; in practice the range also reflects
        volatility. The resulting spread should be non-trivially positive.
        """
        high = np.full(n, mid * (1.0 + half_spread))
        low = np.full(n, mid * (1.0 - half_spread))
        return high, low

    def test_output_length_matches_input(self):
        """Output array must be the same length as the inputs."""
        n = 80
        high = np.random.uniform(101, 105, n)
        low = np.random.uniform(95, 100, n)
        result = CORWIN_SCHULTZ(high, low, window=10)
        self.assertEqual(len(result), n)

    def test_leading_nans_for_cold_start(self):
        """First window values must be NaN (cold-start padding for 1-day diff + rolling window)."""
        n = 60
        window = 15
        high, low = self._synthetic_ohlc(n, mid=100.0, half_spread=0.005)
        result = CORWIN_SCHULTZ(high, low, window=window)
        nan_count = np.sum(np.isnan(result))
        self.assertGreaterEqual(nan_count, window)
        self.assertTrue(np.any(~np.isnan(result)))

    def test_spread_is_in_unit_interval(self):
        """Corwin-Schultz spread estimates must lie in [0, 1]."""
        np.random.seed(12)
        n = 200
        window = 20
        close = np.random.randn(n).cumsum() + 100
        high = close + np.abs(np.random.normal(0, 0.5, n))
        low = close - np.abs(np.random.normal(0, 0.5, n))
        # Ensure H > L
        high = np.maximum(high, low + 1e-6)

        result = CORWIN_SCHULTZ(high, low, window=window)
        valid = result[~np.isnan(result)]
        self.assertGreater(len(valid), 0)
        self.assertTrue(
            np.all(valid >= 0) and np.all(valid <= 1),
            f"Corwin-Schultz values outside [0,1]: min={valid.min():.4f}, max={valid.max():.4f}",
        )

    def test_positive_spread_for_synthetic_data(self):
        """Corwin-Schultz should return positive estimates for realistic OHLC data."""
        np.random.seed(99)
        n = 200
        window = 20
        high, low = self._synthetic_ohlc(n, mid=100.0, half_spread=0.01)
        result = CORWIN_SCHULTZ(high, low, window=window)
        valid = result[~np.isnan(result)]
        self.assertGreater(len(valid), 0)
        # At least some estimates should be > 0 for a spread-driven series
        self.assertTrue(
            np.any(valid > 0),
            "Expected positive spread estimates but all were zero.",
        )

    def test_accepts_pd_series(self):
        """Function must accept pd.Series inputs as well as np.ndarray."""
        import pandas as pd

        n = 60
        high = pd.Series(np.random.uniform(101, 105, n))
        low = pd.Series(np.random.uniform(95, 100, n))
        result = CORWIN_SCHULTZ(high, low, window=10)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), n)

    def test_mismatched_lengths_raises(self):
        """Mismatched high/low lengths must raise a ValueError."""
        high = np.ones(50)
        low = np.ones(40)
        with self.assertRaises(ValueError):
            CORWIN_SCHULTZ(high, low, window=10)

    def test_non_positive_prices_raises(self):
        """Non-positive prices must raise a ValueError."""
        high = np.array([101.0, 102.0, -1.0, 103.0])
        low = np.array([99.0, 98.0, -2.0, 97.0])
        with self.assertRaises(ValueError):
            CORWIN_SCHULTZ(high, low, window=2)

    def test_short_series_returns_all_nans(self):
        """Series shorter than window+2 must return all NaN."""
        high = np.array([101.0, 102.0])
        low = np.array([99.0, 98.0])
        result = CORWIN_SCHULTZ(high, low, window=10)
        self.assertTrue(np.all(np.isnan(result)))

    def test_exact_spread_calculation(self):
        """
        Test with small known inputs to ensure deterministic calculation output.

        Mathematically reconciled:
        Corwin & Schultz (2012) spread estimator computes daily alpha and daily spread
        S_t = max(0, 2(e^alpha - 1)/(1 + e^alpha)) prior to rolling window averaging:
        S_{window} = (1/W) * sum_{tau=0}^{W-1} S_{t-tau}.
        This satisfies Jensen's inequality (E[g(X)] != g(E[X])) and prevents spread
        collapse after volatile periods.
        For inputs with window=3:
        Indices 0..2 are cold-start NaNs.
        Indices 3..5 are rolling means of daily spreads:
        Index 3: 0.01014864
        Index 4: 0.01609489
        Index 5: 0.02087844
        """
        high = np.array([101.0, 102.0, 101.5, 103.0, 102.0, 103.5])
        low = np.array([99.0, 98.0, 99.5, 97.0, 98.0, 96.5])
        expected = np.array(
            [np.nan, np.nan, np.nan, 0.01014864, 0.01609489, 0.02087844]
        )

        result = CORWIN_SCHULTZ(high, low, window=3)
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-8)


class TestWave1BMicrostructureContracts:
    """AGY-84 Oracle C and Hypothesis contract tests for microstructure estimators."""

    def test_corwin_schultz_rejects_high_below_low(self):
        df = oracle_c_high_below_low(n_bars=40)
        with pytest.raises(ValueError, match="high"):
            CORWIN_SCHULTZ(df["High"], df["Low"], window=5)

    def test_corwin_schultz_propagates_interior_nans_via_maximum_minimum(self):
        """
        Interior NaNs must propagate through 2-day composite high/low (np.maximum/np.minimum)
        rather than being silently ignored by np.fmax/np.fmin.
        """
        df = oracle_c_interior_nans(n_bars=60)
        # Index 20 has High=NaN, Low=valid; Index 21 has High=valid, Low=NaN
        res = CORWIN_SCHULTZ(df["High"], df["Low"], window=3)
        # Bar 20 is NaN -> daily spread at 20 and 21 is NaN -> rolling(3) at 20, 21, 22, 23 is NaN
        assert np.isnan(res[20])
        assert np.isnan(res[21])
        assert np.isnan(res[22])

        # Specifically verify single-bar High=NaN (while Low is valid) produces NaN at t and t+1
        high = pd.Series(np.full(20, 102.0))
        low = pd.Series(np.full(20, 98.0))
        high.iloc[8] = np.nan
        res_single = CORWIN_SCHULTZ(high, low, window=2)
        # Because bar 8 High is NaN, 2-day composite at bar 8 and bar 9 must be NaN -> rolling(2) at 8, 9, 10 is NaN
        assert np.isnan(res_single[8])
        assert np.isnan(res_single[9])
        assert np.isnan(res_single[10])

    def test_corwin_schultz_rejects_misaligned_series_indices(self):
        d1 = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        d2 = pd.date_range("2023-01-02", periods=30, freq="1D", tz="UTC")
        high = pd.Series(np.full(30, 102.0), index=d1)
        low = pd.Series(np.full(30, 98.0), index=d2)
        with pytest.raises(ValueError, match="indices"):
            CORWIN_SCHULTZ(high, low, window=5)

    def test_corwin_schultz_multiindex_checks_low_index_and_isolates_tickers(self):
        dates = pd.date_range("2023-01-01", periods=40, freq="1D", tz="UTC")
        midx_a = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        midx_b = pd.MultiIndex.from_product(
            [dates, ["AAA", "CCC"]], names=["datetime", "ticker"]
        )
        h = pd.Series(np.full(len(midx_a), 102.0), index=midx_a)
        l_bad = pd.Series(np.full(len(midx_b), 98.0), index=midx_b)
        with pytest.raises(ValueError, match="indices"):
            CORWIN_SCHULTZ(h, l_bad, window=5)

    def test_roll_measure_bid_ask_bounce_oracle_and_warmup_parity(self):
        df = oracle_c_bid_ask_bounce(n_bars=60)
        window = 10
        res = ROLL_MEASURE(df["Close"], window=window)
        assert np.all(np.isnan(res[: window + 1]))
        assert np.all(res[window + 1 :] > 0.0)
        # Docstring warm-up parity check
        assert "window + 1" in (ROLL_MEASURE.__doc__ or "")

    @settings(max_examples=8, deadline=None)
    @given(panel=multi_asset_panel(tickers=("AAA", "BBB"), min_bars=35, max_bars=55))
    def test_hypothesis_microstructure_multiindex_isolation(self, panel):
        cs_panel = CORWIN_SCHULTZ(panel["High"], panel["Low"], window=5)
        roll_panel = ROLL_MEASURE(panel["Close"], window=5)
        assert len(cs_panel) == len(panel)
        assert len(roll_panel) == len(panel)

        # Verify BBB slice matches standalone calculation identically
        bbb = panel.xs("BBB", level="ticker")
        b_mask = panel.index.get_level_values("ticker") == "BBB"
        np.testing.assert_allclose(
            cs_panel[b_mask],
            CORWIN_SCHULTZ(bbb["High"], bbb["Low"], window=5),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            roll_panel[b_mask],
            ROLL_MEASURE(bbb["Close"], window=5),
            equal_nan=True,
        )

    @settings(max_examples=10, deadline=None)
    @given(ohlcv=ohlcv_series(min_bars=30, max_bars=60))
    def test_hypothesis_corwin_schultz_unit_interval(self, ohlcv):
        res = CORWIN_SCHULTZ(ohlcv["High"], ohlcv["Low"], window=5)
        valid = res[~np.isnan(res)]
        if len(valid) > 0:
            assert np.all((valid >= 0.0) & (valid <= 1.0))


if __name__ == "__main__":
    unittest.main()
