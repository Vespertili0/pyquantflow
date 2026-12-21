"""
Offline TDD tests for Fractional Differentiation (FFD), native ADF estimation,
and JAX-accelerated SADF/GSADF econometric kernels.

Zero disk SQLite or network access: all fixtures derive from Wave 0 analytical
Oracles (Oracle C) and Hypothesis property strategies.
"""

from __future__ import annotations

import inspect
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.core.defaults import (
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
    default_ffd_d_grid,
)
from pyquantflow.data.features.fractional_differentiation import (
    _adf_p_value,
    _adf_test_stat,
    adf_screened_ffd,
    frac_diff_ffd,
)
from pyquantflow.data.features.sadf import _get_y_x, get_sadf_jax
from tests.oracles import (
    oracle_c_binomial_ffd_identity,
    oracle_c_interior_nans,
    oracle_c_linear_ramp,
    oracle_c_short_t200_series,
)
from tests.strategies import interior_nan_ohlcv, ohlcv_series

pytestmark = pytest.mark.offline


class TestADFAndFFDContracts:
    """Analytical Oracle and contract tests for FFD and native ADF."""

    def test_binomial_ffd_matches_closed_form_oracle(self):
        oracle = oracle_c_binomial_ffd_identity(n_bars=60, d=0.5, thres=1e-2)
        result = frac_diff_ffd(oracle.series, d=oracle.d, thres=oracle.thres)

        assert isinstance(result, pd.Series)
        assert result.index.equals(oracle.series.index)
        assert result.name == f"frac_diff_{oracle.d}"
        np.testing.assert_allclose(
            result.to_numpy(),
            oracle.expected_ffd.to_numpy(),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    def test_ffd_canonical_defaults_unified_with_core_defaults(self):
        sig_ffd = inspect.signature(frac_diff_ffd)
        sig_screen = inspect.signature(adf_screened_ffd)

        assert sig_ffd.parameters["thres"].default == DEFAULT_FFD_THRES
        assert sig_screen.parameters["thres"].default == DEFAULT_FFD_THRES
        assert (
            sig_screen.parameters["significance_level"].default
            == DEFAULT_FFD_SIGNIFICANCE_LEVEL
        )

    def test_adf_screened_ffd_default_grid_includes_zero(self):
        """Stationary white noise must select d*=0.0 using the canonical default grid."""
        rng = np.random.default_rng(42)
        stationary = pd.Series(rng.normal(0.0, 1.0, size=250))

        result, d_star = adf_screened_ffd(stationary, d=None)

        assert d_star == 0.0
        assert d_star in default_ffd_d_grid()
        np.testing.assert_allclose(result.to_numpy(), stationary.to_numpy())

    def test_adf_p_value_supports_strict_significance_below_one_percent(self):
        """_adf_p_value must not hard-floor at 0.01 for strongly negative t-statistics."""
        assert _adf_p_value(-3.43) == pytest.approx(0.01)
        p_strong = _adf_p_value(-4.50)
        p_extreme = _adf_p_value(-8.00)

        assert 0.0 < p_extreme < p_strong < 0.01
        assert _adf_p_value(np.nan) == 1.0

    def test_adf_screened_ffd_passes_sub_one_percent_significance(self):
        """Screening with significance_level < 0.01 must succeed for stationary data."""
        rng = np.random.default_rng(7)
        stationary = pd.Series(rng.normal(0.0, 1.0, size=300))

        _, d_star = adf_screened_ffd(stationary, d=None, significance_level=0.001)
        assert d_star == 0.0

    def test_adf_test_stat_preserves_interior_nan_gaps_without_stitching(self):
        """
        Interior NaN holes must NOT be stitched by .dropna() prior to np.diff.
        Removing a single bar from a series with a large level shift across the
        missing bar must exclude the broken difference rather than fabricating a
        synthetic jump.
        """
        df_nan = oracle_c_interior_nans(n_bars=80)
        s = df_nan["Close"].copy()
        # Add deterministic noise so X is full-rank, plus a large step across the NaN hole
        rng = np.random.default_rng(123)
        s = s + pd.Series(rng.normal(0.0, 0.5, len(s)), index=s.index)
        s.iloc[22:] += 500.0  # step jump occurs during the NaN gap at indices 20, 21

        # Compute exact gap-preserving reference OLS (excluding any row touching a NaN)
        y = s.to_numpy(dtype=np.float64)
        dy = np.diff(y)
        lags = 1
        Y_raw = dy[lags:]
        X_raw = np.column_stack([y[lags:-1], np.ones(len(Y_raw)), dy[:-1]])
        valid = np.isfinite(Y_raw) & np.all(np.isfinite(X_raw), axis=1)
        Y_ref, X_ref = Y_raw[valid], X_raw[valid]
        beta, _, _, _ = np.linalg.lstsq(X_ref, Y_ref, rcond=None)
        mse = np.sum((Y_ref - X_ref @ beta) ** 2) / (len(Y_ref) - X_ref.shape[1])
        cov = mse * np.linalg.inv(X_ref.T @ X_ref)
        t_ref = float(beta[0] / np.sqrt(cov[0, 0]))

        t_native = _adf_test_stat(s, lags=lags)
        assert np.isfinite(t_native)
        np.testing.assert_allclose(t_native, t_ref, rtol=1e-6, atol=1e-6)

    def test_adf_test_stat_handles_large_offset_without_normal_equation_instability(
        self,
    ):
        """QR/SVD covariance estimation must remain accurate under large constant offsets."""
        rng = np.random.default_rng(99)
        n = 120
        base = np.cumsum(rng.normal(0.0, 1.0, size=n))
        shifted = pd.Series(1e7 + base)
        unshifted = pd.Series(base)

        t_shifted = _adf_test_stat(shifted, lags=1)
        t_unshifted = _adf_test_stat(unshifted, lags=1)

        assert np.isfinite(t_shifted)
        np.testing.assert_allclose(t_shifted, t_unshifted, rtol=1e-4, atol=1e-4)

    def test_frac_diff_ffd_input_guards(self):
        s = oracle_c_linear_ramp(n_bars=30)

        with pytest.raises(ValueError, match="thres"):
            frac_diff_ffd(s, d=0.5, thres=0.0)
        with pytest.raises(ValueError, match="thres"):
            frac_diff_ffd(s, d=0.5, thres=-1e-4)
        with pytest.raises(ValueError, match="d"):
            frac_diff_ffd(s, d=-0.1, thres=1e-4)

        empty = pd.Series([], dtype=np.float64, index=pd.DatetimeIndex([]))
        res_empty = frac_diff_ffd(empty, d=0.5, thres=1e-4)
        assert isinstance(res_empty, pd.Series)
        assert len(res_empty) == 0

        short = pd.Series(
            [100.0], index=pd.date_range("2023-01-01", periods=1, tz="UTC")
        )
        res_short = frac_diff_ffd(short, d=0.5, thres=1e-4)
        assert len(res_short) == 1
        assert np.isnan(res_short.iloc[0])

    def test_adf_test_stat_short_and_rank_deficient_return_nan(self):
        assert np.isnan(_adf_test_stat(pd.Series([10.0, 11.0]), lags=1))
        assert np.isnan(_adf_test_stat(pd.Series([5.0] * 10), lags=1))
        assert np.isnan(
            _adf_test_stat(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), lags=1)
        )

    @patch("numpy.linalg.lstsq")
    def test_adf_test_stat_lstsq_linalg_error_returns_nan(self, mock_lstsq):
        mock_lstsq.side_effect = np.linalg.LinAlgError("SVD did not converge")
        series = pd.Series([1.0, 2.5, 3.1, 4.8, 5.2, 6.9, 7.1])
        assert np.isnan(_adf_test_stat(series, lags=1))

    def test_adf_screened_ffd_explicit_and_fallback(self):
        df = oracle_c_short_t200_series(seed=42)
        series = df["Close"]

        res_exp, d_used = adf_screened_ffd(series, d=0.5)
        assert d_used == 0.5
        assert res_exp.index.equals(series.index)

        explosive = pd.Series(np.exp(np.arange(100) * 0.2))
        res_fb, d_fb = adf_screened_ffd(
            explosive,
            d=None,
            significance_level=1e-8,
            d_grid=np.arange(0.25, 0.95, 0.05),
        )
        assert d_fb == 1.0
        expected = frac_diff_ffd(explosive, d=1.0)
        np.testing.assert_allclose(
            res_fb.to_numpy(), expected.to_numpy(), equal_nan=True
        )


class TestSADFContracts:
    """Analytical Oracle and contract tests for SADF / GSADF JAX kernels."""

    def test_get_y_x_preserves_interior_nan_gaps(self):
        """_get_y_x must not stitch across interior NaN gaps via .dropna() before lagging."""
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        vals = np.arange(1.0, 31.0)
        vals[10] = np.nan
        s = pd.Series(vals, index=dates, name="Close")

        X_df, y_df = _get_y_x(s, model="linear", lags=1, add_const=True)
        # Bar 10 is NaN -> diff at 10 & 11 are NaN, lag-1 diff at 11 & 12 are NaN
        assert dates[10] not in X_df.index
        assert dates[11] not in X_df.index
        assert dates[12] not in X_df.index
        # No fabricated diff of 2.0 should appear anywhere in y_df
        assert np.allclose(y_df.iloc[:, 0].to_numpy(), 1.0)

    @pytest.mark.parametrize("model", ["sm_poly_1", "sm_poly_2", "sm_exp", "sm_power"])
    def test_get_y_x_honours_add_const_false_on_sm_models(self, model):
        dates = pd.date_range("2023-01-01", periods=40, freq="1D", tz="UTC")
        s = pd.Series(np.linspace(10.0, 50.0, 40), index=dates)

        X_no_const, _ = _get_y_x(s, model=model, lags=1, add_const=False)
        X_with_const, _ = _get_y_x(s, model=model, lags=1, add_const=True)

        assert "const" not in X_no_const.columns
        assert "const" in X_with_const.columns

    @pytest.mark.parametrize("model", ["sm_poly_2", "sm_exp", "sm_power"])
    def test_sadf_log_models_reject_non_positive_values(self, model):
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        s = pd.Series(np.linspace(-5.0, 25.0, 30), index=dates)

        with pytest.raises(ValueError, match="positive"):
            get_sadf_jax(s, model=model, lags=1, min_length=10)

    def test_get_sadf_jax_no_off_by_one_first_valid_bar(self):
        """
        First valid SADF statistic occurs at X_df row index min_length - 1
        (window length == min_length), not min_length.
        """
        df = oracle_c_short_t200_series(seed=11)
        log_close = np.log(df["Close"].iloc[:50])
        lags = 1
        min_length = 15

        X_df, _ = _get_y_x(log_close, model="linear", lags=lags, add_const=True)
        res = get_sadf_jax(log_close, model="linear", lags=lags, min_length=min_length)

        expected_first_idx = X_df.index[min_length - 1]
        assert res.index[0] == expected_first_idx
        assert len(res) == len(X_df) - (min_length - 1)
        assert np.isfinite(res.iloc[0])

    def test_get_sadf_jax_short_series_returns_nan_aligned(self):
        """When len(series) <= min_length, return a NaN-aligned Series rather than crashing."""
        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        s = pd.Series(np.log(np.linspace(100.0, 110.0, 10)), index=dates)

        res = get_sadf_jax(s, model="linear", lags=1, min_length=20)
        assert isinstance(res, pd.Series)
        assert res.index.equals(s.index)
        assert res.isna().all()

    def test_get_sadf_jax_min_length_dof_guard(self):
        """min_length <= number of regressors k must raise ValueError (zero/negative DoF)."""
        dates = pd.date_range("2023-01-01", periods=40, freq="1D", tz="UTC")
        s = pd.Series(np.log(np.linspace(100.0, 150.0, 40)), index=dates)

        # model="linear", lags=2, add_const=True -> k = 5 regressors
        with pytest.raises(ValueError, match="min_length"):
            get_sadf_jax(s, model="linear", lags=2, min_length=5, add_const=True)

    def test_get_sadf_jax_large_offset_no_prefix_sum_cancellation(self):
        """
        Adding a large constant offset to a linear-level series must leave the
        SADF t-statistic invariant (no catastrophic cancellation in prefix sums).
        """
        rng = np.random.default_rng(7)
        dates = pd.date_range("2023-01-01", periods=60, freq="1D", tz="UTC")
        base = pd.Series(np.cumsum(rng.normal(0.0, 1.0, 60)), index=dates)
        shifted = base + 1e7

        res_base = get_sadf_jax(base, model="linear", lags=1, min_length=15)
        res_shifted = get_sadf_jax(shifted, model="linear", lags=1, min_length=15)

        np.testing.assert_allclose(
            res_shifted.to_numpy(), res_base.to_numpy(), rtol=1e-4, atol=1e-4
        )


class TestHypothesisFFDAndADF:
    """Property-based tests for FFD and ADF invariants."""

    @settings(max_examples=15, deadline=None)
    @given(
        ohlcv=ohlcv_series(min_bars=40, max_bars=80, regime="drift"),
        lags=st.sampled_from([0, 1, 2, 3]),
    )
    def test_hypothesis_adf_exact_ols_equivalence(self, ohlcv, lags):
        y = ohlcv["Close"].to_numpy(dtype=np.float64)
        dy = np.diff(y)
        if lags == 0:
            Y_analytic = dy
            X_analytic = np.column_stack([y[:-1], np.ones(len(Y_analytic))])
        else:
            Y_analytic = dy[lags:]
            lagged_diffs = [dy[lags - 1 - i : len(dy) - 1 - i] for i in range(lags)]
            X_analytic = np.column_stack(
                [y[lags:-1], np.ones(len(Y_analytic))] + lagged_diffs
            )

        beta_analytic, _, _, _ = np.linalg.lstsq(X_analytic, Y_analytic, rcond=None)
        dof_analytic = len(Y_analytic) - X_analytic.shape[1]
        residuals_analytic = Y_analytic - X_analytic @ beta_analytic
        mse_analytic = np.sum(residuals_analytic**2) / dof_analytic
        cov_analytic = mse_analytic * np.linalg.inv(X_analytic.T @ X_analytic)
        t_stat_analytic = float(beta_analytic[0] / np.sqrt(cov_analytic[0, 0]))

        native_t_stat = _adf_test_stat(ohlcv["Close"], lags=lags)
        assert np.isfinite(native_t_stat)
        np.testing.assert_allclose(native_t_stat, t_stat_analytic, atol=1e-4)

    @settings(max_examples=10, deadline=None)
    @given(
        ohlcv=ohlcv_series(min_bars=30, max_bars=60, regime="flatline"),
        lags=st.sampled_from([0, 1, 2]),
    )
    def test_hypothesis_adf_flatline_returns_nan(self, ohlcv, lags):
        assert np.isnan(_adf_test_stat(ohlcv["Close"], lags=lags))

    @settings(max_examples=15, deadline=None)
    @given(ohlcv=ohlcv_series(min_bars=30, max_bars=60))
    def test_hypothesis_frac_diff_d1_equals_first_diff(self, ohlcv):
        series = ohlcv["Close"]
        result = frac_diff_ffd(series, d=1.0, thres=DEFAULT_FFD_THRES)
        expected = series.diff()
        assert np.isnan(result.iloc[0])
        np.testing.assert_allclose(
            result.iloc[1:].to_numpy(), expected.iloc[1:].to_numpy()
        )

    @settings(max_examples=10, deadline=None)
    @given(ohlcv=interior_nan_ohlcv(min_bars=35, max_bars=65))
    def test_hypothesis_adf_interior_nan_no_crash(self, ohlcv):
        t_stat = _adf_test_stat(ohlcv["Close"], lags=1)
        assert isinstance(t_stat, float)
