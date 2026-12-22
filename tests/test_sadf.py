"""
Offline regression, parity, and invariant tests for ``pyquantflow.data.features.sadf``.

Covers single-factor Cholesky OLS solving (including singular and ill-conditioned
windows), bounded lookback via ``max_window``, input validation, and
``jax_enable_x64`` isolation without network or disk SQLite access.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from pyquantflow.data.features.sadf import (
    _get_y_x,
    _run_sadf_kernel,
    _solve_ols_moment_stats,
    get_sadf_jax,
)

pytestmark = pytest.mark.offline


def _reference_sadf_ols(
    series: pd.Series,
    model: str,
    lags: int | list[int],
    min_length: int,
    add_const: bool = True,
    phi: float = 0.0,
    max_window: int | None = None,
) -> pd.Series:
    """Independent NumPy OLS reference oracle for SADF/BSADF calculations."""
    x_df, y_df = _get_y_x(series, model, lags, add_const)
    if len(x_df) < min_length:
        return pd.Series(np.nan, index=series.index, dtype=np.float64)

    x_arr = x_df.to_numpy(dtype=np.float64)
    y_arr = y_df.to_numpy(dtype=np.float64).ravel()
    use_abs = model.startswith("sm")
    n_obs = len(x_arr)
    n_cols = x_arr.shape[1]
    out = np.full(n_obs, np.nan, dtype=np.float64)

    for t in range(min_length - 1, n_obs):
        start_min = 0 if max_window is None else max(0, t - max_window + 1)
        best = -np.inf
        for s in range(start_min, t - min_length + 2):
            xw = x_arr[s : t + 1]
            yw = y_arr[s : t + 1]
            m = len(xw)
            if m <= n_cols:
                continue
            xtx = xw.T @ xw
            if np.linalg.cond(xtx) > 1e12:
                continue
            beta, _, _, _ = np.linalg.lstsq(xw, yw, rcond=None)
            resid = yw - xw @ beta
            sse = float(resid @ resid)
            mse = sse / (m - n_cols)
            xtx_inv = np.linalg.inv(xtx)
            se = float(np.sqrt(max(mse * xtx_inv[0, 0], 0.0)))
            if se <= 1e-8 or not np.isfinite(se):
                continue
            t_val = float(beta[0]) / se
            stat = abs(t_val) if use_abs else t_val
            if phi > 0.0:
                stat /= m**phi
            if np.isfinite(stat) and stat > best:
                best = stat
        out[t] = best if np.isfinite(best) else np.nan

    return pd.Series(out, index=y_df.index).iloc[min_length - 1 :]


def _make_price_series(n_bars: int = 60, seed: int = 42) -> pd.Series:
    """Create a deterministic strictly positive synthetic price series."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1h", tz="UTC")
    log_returns = rng.normal(0.0005, 0.015, n_bars)
    return pd.Series(100.0 * np.exp(np.cumsum(log_returns)), index=dates, name="Close")


class TestCholeskyOLSSolver:
    """Tests for single-factor Cholesky OLS in ``_solve_ols_moment_stats``."""

    def test_matches_numpy_ols_reference(self):
        rng = np.random.default_rng(7)
        for k in (1, 2, 4):
            n_obs = 30
            x_mat = rng.normal(size=(n_obs, k))
            y_vec = x_mat @ np.arange(1.0, k + 1.0) + rng.normal(scale=0.5, size=n_obs)
            y_col = y_vec.reshape(-1, 1)

            xx = x_mat.T @ x_mat
            xy = x_mat.T @ y_col
            yy = float(y_vec @ y_vec)

            beta = np.linalg.solve(xx, xy)
            resid = y_col - x_mat @ beta
            mse = float((resid.T @ resid)[0, 0]) / (n_obs - k)
            expected_se = np.sqrt(mse * np.linalg.inv(xx)[0, 0])
            expected_t = float(beta[0, 0]) / expected_se

            with jax.enable_x64():
                t_2d_yy = float(
                    _solve_ols_moment_stats(
                        jnp.array(xx),
                        jnp.array(xy),
                        jnp.array([[yy]]),
                        n_obs,
                    )
                )
                t_scalar_yy = float(
                    _solve_ols_moment_stats(
                        jnp.array(xx),
                        jnp.array(xy),
                        jnp.array(yy),
                        n_obs,
                    )
                )

            np.testing.assert_allclose(t_2d_yy, expected_t, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(t_scalar_yy, expected_t, rtol=1e-12, atol=1e-12)

    def test_uses_single_cholesky_factorisation_without_inv(self):
        rng = np.random.default_rng(11)
        x_mat = rng.normal(size=(25, 3))
        y_col = rng.normal(size=(25, 1))
        xx = x_mat.T @ x_mat
        xy = x_mat.T @ y_col
        yy = np.array([[float((y_col.T @ y_col)[0, 0])]])

        with (
            jax.enable_x64(),
            patch(
                "pyquantflow.data.features.sadf.jax.scipy.linalg.cho_factor",
                wraps=jax.scipy.linalg.cho_factor,
            ) as mock_cho_factor,
            patch(
                "pyquantflow.data.features.sadf.jax.scipy.linalg.cho_solve",
                wraps=jax.scipy.linalg.cho_solve,
            ) as mock_cho_solve,
            patch(
                "pyquantflow.data.features.sadf.jnp.linalg.inv",
                side_effect=AssertionError("jnp.linalg.inv should not be called"),
            ),
            patch(
                "pyquantflow.data.features.sadf.jnp.linalg.solve",
                side_effect=AssertionError("jnp.linalg.solve should not be called"),
            ),
        ):
            t_stat = float(
                _solve_ols_moment_stats._fun(
                    jnp.array(xx), jnp.array(xy), jnp.array(yy), 25
                )
            )
            assert np.isfinite(t_stat)
            assert mock_cho_factor.call_count == 1
            assert mock_cho_solve.call_count == 1

    def test_singular_and_ill_conditioned_windows_return_nan(self):
        with jax.enable_x64():
            # Zero matrix
            res_zero = _solve_ols_moment_stats(
                jnp.zeros((2, 2)), jnp.ones((2, 1)), jnp.array([[5.0]]), 10
            )
            # Exact rank-deficient (collinear columns)
            res_singular = _solve_ols_moment_stats(
                jnp.array([[1.0, 1.0], [1.0, 1.0]]),
                jnp.array([[2.0], [2.0]]),
                jnp.array([[10.0]]),
                10,
            )
            # Slightly negative eigenvalue from floating-point prefix subtraction
            res_neg_eig = _solve_ols_moment_stats(
                jnp.array([[1.0, 0.0], [0.0, -1e-10]]),
                jnp.array([[1.0], [0.5]]),
                jnp.array([[4.0]]),
                10,
            )
            # Extremely tiny diagonal where (X'X)^-1[0, 0] overflows to +inf:
            # must return NaN rather than b_mean / inf = 0.0.
            res_overflow_se = _solve_ols_moment_stats(
                jnp.array([[1e-320, 0.0], [0.0, 1.0]]),
                jnp.array([[1e-160], [1.0]]),
                jnp.array([[5.0]]),
                10,
            )
            # Non-finite input entries (Inf / NaN)
            res_inf = _solve_ols_moment_stats(
                jnp.array([[jnp.inf, 0.0], [0.0, 1.0]]),
                jnp.array([[1.0], [1.0]]),
                jnp.array([[5.0]]),
                10,
            )
            res_nan = _solve_ols_moment_stats(
                jnp.array([[jnp.nan, 0.0], [0.0, 1.0]]),
                jnp.array([[1.0], [1.0]]),
                jnp.array([[5.0]]),
                10,
            )
            # Zero degrees of freedom (n_obs == k)
            res_zero_dof = _solve_ols_moment_stats(
                jnp.eye(2), jnp.ones((2, 1)), jnp.array([[5.0]]), 2
            )
            # Zero residual variance (exact collinear fit with y)
            res_zero_mse = _solve_ols_moment_stats(
                jnp.eye(2), jnp.array([[1.0], [0.0]]), jnp.array([[1.0]]), 10
            )

        for name, val in [
            ("zero", res_zero),
            ("singular", res_singular),
            ("neg_eig", res_neg_eig),
            ("overflow_se", res_overflow_se),
            ("inf", res_inf),
            ("nan", res_nan),
            ("zero_dof", res_zero_dof),
            ("zero_mse", res_zero_mse),
        ]:
            assert np.isnan(float(val)), f"Expected NaN for {name}, got {val}"

    def test_vmap_isolates_singular_windows_from_valid_neighbours(self):
        rng = np.random.default_rng(19)
        x_mat = rng.normal(size=(20, 2))
        y_col = rng.normal(size=(20, 1))
        xx_ok = x_mat.T @ x_mat
        xy_ok = x_mat.T @ y_col
        yy_ok = np.array([[float((y_col.T @ y_col)[0, 0])]])

        with jax.enable_x64():
            expected_ok = float(
                _solve_ols_moment_stats(
                    jnp.array(xx_ok), jnp.array(xy_ok), jnp.array(yy_ok), 20
                )
            )
            xx_batch = jnp.stack(
                [
                    jnp.array(xx_ok),
                    jnp.array([[1.0, 1.0], [1.0, 1.0]]),
                    jnp.array([[1e-320, 0.0], [0.0, 1.0]]),
                    jnp.array(xx_ok),
                ]
            )
            xy_batch = jnp.stack(
                [
                    jnp.array(xy_ok),
                    jnp.ones((2, 1)),
                    jnp.array([[1e-160], [1.0]]),
                    jnp.array(xy_ok),
                ]
            )
            yy_batch = jnp.stack(
                [
                    jnp.array(yy_ok),
                    jnp.array([[3.0]]),
                    jnp.array([[5.0]]),
                    jnp.array(yy_ok),
                ]
            )
            lengths = jnp.array([20, 20, 20, 20])
            out = np.asarray(
                jax.vmap(_solve_ols_moment_stats)(xx_batch, xy_batch, yy_batch, lengths)
            )

        assert np.isfinite(out[0])
        np.testing.assert_allclose(out[0], expected_ok, rtol=1e-12, atol=1e-12)
        assert np.isnan(out[1])
        assert np.isnan(out[2])
        np.testing.assert_allclose(out[3], expected_ok, rtol=1e-12, atol=1e-12)

    def test_near_collinear_exceeding_cond_1e12_returns_nan(self):
        """
        Verify ``_solve_ols_moment_stats`` rejects ``cond(X'X) > 1e12`` (where
        ``chol_diag`` scales as ``sqrt(eigenvalues(X'X))``) whilst preserving
        valid moderately conditioned inputs.
        """
        rng = np.random.default_rng(99)
        x0 = rng.normal(size=40)
        noise = rng.normal(size=40)
        y_col = (2.0 * x0 + rng.normal(scale=0.1, size=40)).reshape(-1, 1)

        with jax.enable_x64():
            for eps in (1e-6, 1e-8):
                x1_bad = x0 + eps * noise
                x_bad = np.column_stack([x0, x1_bad])
                assert np.linalg.cond(x_bad.T @ x_bad) > 1e12
                t_bad = float(
                    _solve_ols_moment_stats(
                        jnp.array(x_bad.T @ x_bad),
                        jnp.array(x_bad.T @ y_col),
                        jnp.array([[float((y_col.T @ y_col)[0, 0])]]),
                        40,
                    )
                )
                assert np.isnan(t_bad), f"Expected NaN for eps={eps}, got {t_bad}"

            x1_ok = x0 + 2e-6 * noise
            x_ok = np.column_stack([x0, x1_ok])
            assert np.linalg.cond(x_ok.T @ x_ok) < 1e12
            t_ok = float(
                _solve_ols_moment_stats(
                    jnp.array(x_ok.T @ x_ok),
                    jnp.array(x_ok.T @ y_col),
                    jnp.array([[float((y_col.T @ y_col)[0, 0])]]),
                    40,
                )
            )
            assert np.isfinite(t_ok)

    def test_small_scale_invariance_and_exact_fit_cancellation(self):
        """
        Verify scale-invariant standard error guarding preserves tiny-magnitude
        valid OLS t-statistics whilst rejecting exact linear combinations.
        """
        rng = np.random.default_rng(123)
        x_mat = rng.normal(size=(30, 2))
        y_unit = (1.5 * x_mat[:, 0] + rng.normal(scale=0.2, size=30)).reshape(-1, 1)
        y_tiny = y_unit * 1e-12
        y_exact = (1000.0 * x_mat[:, 0] + 500.0 * x_mat[:, 1]).reshape(-1, 1)

        with jax.enable_x64():
            xx = jnp.array(x_mat.T @ x_mat)
            t_unit = float(
                _solve_ols_moment_stats(
                    xx,
                    jnp.array(x_mat.T @ y_unit),
                    jnp.array([[float((y_unit.T @ y_unit)[0, 0])]]),
                    30,
                )
            )
            t_tiny = float(
                _solve_ols_moment_stats(
                    xx,
                    jnp.array(x_mat.T @ y_tiny),
                    jnp.array([[float((y_tiny.T @ y_tiny)[0, 0])]]),
                    30,
                )
            )
            t_exact = float(
                _solve_ols_moment_stats(
                    xx,
                    jnp.array(x_mat.T @ y_exact),
                    jnp.array([[float((y_exact.T @ y_exact)[0, 0])]]),
                    30,
                )
            )

        np.testing.assert_allclose(t_unit, t_tiny, rtol=1e-12, atol=1e-12)
        assert np.isnan(t_exact)


class TestMaxWindowAndParity:
    """Parity and bounded-lookback contract tests for ``get_sadf_jax``."""

    @pytest.mark.parametrize(
        "model",
        [
            "no_trend",
            "linear",
            "quadratic",
            "sm_poly_1",
            "sm_poly_2",
            "sm_exp",
            "sm_power",
        ],
    )
    @pytest.mark.parametrize("phi", [0.0, 0.5])
    @pytest.mark.parametrize("max_window", [None, 24])
    def test_parity_with_reference_ols_all_models(self, model, phi, max_window):
        prices = _make_price_series(n_bars=55, seed=101)
        input_series = prices if model.startswith("sm") else np.log(prices)

        got = get_sadf_jax(
            input_series,
            model=model,
            lags=1,
            min_length=15,
            add_const=True,
            phi=phi,
            max_window=max_window,
        )
        expected = _reference_sadf_ols(
            input_series,
            model=model,
            lags=1,
            min_length=15,
            add_const=True,
            phi=phi,
            max_window=max_window,
        )

        assert got.index.equals(expected.index)
        np.testing.assert_allclose(
            got.to_numpy(), expected.to_numpy(), rtol=1e-8, atol=1e-8, equal_nan=True
        )

    def test_parity_without_constant(self):
        prices = _make_price_series(n_bars=50, seed=77)
        log_prices = np.log(prices)

        for max_window in (None, 20):
            got = get_sadf_jax(
                log_prices,
                model="no_trend",
                lags=1,
                min_length=12,
                add_const=False,
                max_window=max_window,
            )
            expected = _reference_sadf_ols(
                log_prices,
                model="no_trend",
                lags=1,
                min_length=12,
                add_const=False,
                max_window=max_window,
            )
            np.testing.assert_allclose(
                got.to_numpy(),
                expected.to_numpy(),
                rtol=1e-8,
                atol=1e-8,
                equal_nan=True,
            )

    def test_max_window_ge_series_length_matches_unbounded(self):
        log_prices = np.log(_make_price_series(n_bars=60, seed=5))
        res_unbounded = get_sadf_jax(
            log_prices, model="linear", lags=1, min_length=15, max_window=None
        )
        res_exact_len = get_sadf_jax(
            log_prices, model="linear", lags=1, min_length=15, max_window=60
        )
        res_larger = get_sadf_jax(
            log_prices, model="linear", lags=1, min_length=15, max_window=200
        )

        np.testing.assert_allclose(
            res_exact_len.to_numpy(), res_unbounded.to_numpy(), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_larger.to_numpy(), res_unbounded.to_numpy(), rtol=1e-12, atol=1e-12
        )

    def test_max_window_prefix_matches_unbounded_and_later_bars_exclude_long_windows(
        self,
    ):
        """
        Early bars with ``t + 1 <= max_window`` must equal ``max_window=None``
        identically, whilst later bars must exclude windows exceeding ``max_window``.
        """
        rng = np.random.default_rng(31)
        n_bars = 70
        dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
        # Construct an early explosive regime followed by a calm random-walk tail
        # so full-history windows spanning back to bar 0 achieve higher t-stats
        # than bounded recent windows.
        early_bubble = np.cumsum(
            np.linspace(0.01, 0.08, 25) + rng.normal(0.0, 0.003, 25)
        )
        calm_tail = early_bubble[-1] + np.cumsum(rng.normal(0.0, 0.01, n_bars - 25))
        log_prices = pd.Series(
            np.concatenate([early_bubble, calm_tail]), index=dates, name="Close"
        )

        min_length = 12
        max_window = 22
        x_df, _ = _get_y_x(log_prices, model="no_trend", lags=1, add_const=True)

        res_unbounded = get_sadf_jax(
            log_prices, model="no_trend", lags=1, min_length=min_length, max_window=None
        )
        res_bounded = get_sadf_jax(
            log_prices,
            model="no_trend",
            lags=1,
            min_length=min_length,
            max_window=max_window,
        )

        # Indices in X_df where t + 1 <= max_window -> t in [min_length - 1, max_window - 1]
        prefix_count = max_window - min_length + 1
        np.testing.assert_allclose(
            res_bounded.iloc[:prefix_count].to_numpy(),
            res_unbounded.iloc[:prefix_count].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

        # Later bars must match the bounded reference OLS and never exceed unbounded
        ref_bounded = _reference_sadf_ols(
            log_prices,
            model="no_trend",
            lags=1,
            min_length=min_length,
            max_window=max_window,
        )
        np.testing.assert_allclose(
            res_bounded.to_numpy(),
            ref_bounded.to_numpy(),
            rtol=1e-8,
            atol=1e-8,
        )
        assert len(res_bounded) == len(x_df) - (min_length - 1)
        assert np.all(res_bounded.to_numpy() <= res_unbounded.to_numpy() + 1e-12)
        assert np.any(
            res_bounded.iloc[prefix_count:].to_numpy()
            < res_unbounded.iloc[prefix_count:].to_numpy() - 1e-4
        )

    def test_max_window_equal_min_length_computes_fixed_rolling_window(self):
        log_prices = np.log(_make_price_series(n_bars=45, seed=9))
        min_length = 15

        got = get_sadf_jax(
            log_prices,
            model="linear",
            lags=1,
            min_length=min_length,
            max_window=min_length,
        )
        expected = _reference_sadf_ols(
            log_prices,
            model="linear",
            lags=1,
            min_length=min_length,
            max_window=min_length,
        )
        np.testing.assert_allclose(
            got.to_numpy(), expected.to_numpy(), rtol=1e-8, atol=1e-8
        )

    def test_run_sadf_kernel_bounds_vmap_batch_to_max_window(self):
        """
        Verify ``_run_sadf_kernel`` traces ``jax.vmap`` with batch dimension
        ``max_window`` rather than ``n_samples`` (``O(N * max_window)`` scaling).
        """
        rng = np.random.default_rng(13)
        n_samples = 120
        max_window = 20
        min_length = 10
        observed_batch_sizes: list[int] = []

        real_vmap = jax.vmap

        def _recording_vmap(fun, *args, **kwargs):
            vmapped = real_vmap(fun, *args, **kwargs)
            if fun is _solve_ols_moment_stats:

                def _wrapper(*vmap_args):
                    observed_batch_sizes.append(int(vmap_args[0].shape[0]))
                    return vmapped(*vmap_args)

                return _wrapper
            return vmapped

        with jax.enable_x64():
            x_jax = jnp.array(rng.normal(size=(n_samples, 3)), dtype=jnp.float64)
            y_jax = jnp.array(rng.normal(size=(n_samples, 1)), dtype=jnp.float64)
            with patch(
                "pyquantflow.data.features.sadf.jax.vmap", side_effect=_recording_vmap
            ):
                out_bounded = _run_sadf_kernel._fun(
                    x_jax,
                    y_jax,
                    min_length=min_length,
                    phi=0.0,
                    use_abs_penalty=False,
                    max_window=max_window,
                )
                out_unbounded = _run_sadf_kernel._fun(
                    x_jax,
                    y_jax,
                    min_length=min_length,
                    phi=0.0,
                    use_abs_penalty=False,
                    max_window=None,
                )

        assert observed_batch_sizes == [max_window, n_samples]
        assert np.all(np.isnan(np.asarray(out_bounded[: min_length - 1])))
        assert np.all(np.isfinite(np.asarray(out_bounded[min_length - 1 :])))
        assert np.all(np.isfinite(np.asarray(out_unbounded[min_length - 1 :])))

    def test_numpy_integer_max_window_accepted(self):
        log_prices = np.log(_make_price_series(n_bars=40, seed=3))
        res_py = get_sadf_jax(
            log_prices, model="linear", lags=1, min_length=12, max_window=20
        )
        res_np = get_sadf_jax(
            log_prices, model="linear", lags=1, min_length=12, max_window=np.int64(20)
        )
        np.testing.assert_allclose(res_py.to_numpy(), res_np.to_numpy(), equal_nan=True)

    @pytest.mark.parametrize("max_window", [None, 20])
    def test_volatile_prefix_flat_tail_rejects_rank_deficient_and_exact_windows(
        self, max_window
    ):
        """
        Regression test for 400-bar volatile prefix + 40-bar flat tail under both
        unbounded and bounded ``max_window``: flat rank-deficient windows and
        prefix-sum exact-fit transition spikes must be masked rather than leaking.
        """
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=440, freq="1h", tz="UTC")
        prefix = 1e4 + rng.normal(0.0, 50.0, 400)
        flat = np.full(40, 5000.0)
        log_prices = np.log(pd.Series(np.concatenate([prefix, flat]), index=dates))

        got = get_sadf_jax(
            log_prices,
            model="linear",
            lags=1,
            min_length=12,
            max_window=max_window,
        )
        expected = _reference_sadf_ols(
            log_prices,
            model="linear",
            lags=1,
            min_length=12,
            max_window=max_window,
        )
        np.testing.assert_allclose(
            got.to_numpy(),
            expected.to_numpy(),
            rtol=1e-8,
            atol=1e-8,
            equal_nan=True,
        )
        if max_window == 20:
            assert np.all(np.isnan(got.iloc[-20:].to_numpy()))

    @pytest.mark.parametrize("n_active", [500, 5000])
    def test_halted_stock_bounded_window_resolves_exact_transition_to_nan(
        self, n_active
    ):
        """
        Regression test for halted/flat-tail transition windows under bounded
        ``max_window=20``: cumulative ``yy`` cancellation must not trigger
        spurious multi-million negative t-statistics on exact-fit transitions.
        """
        rng = np.random.default_rng(7)
        dates = pd.date_range("2020-01-01", periods=n_active + 30, freq="1h", tz="UTC")
        rw = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n_active)))
        log_prices = np.log(
            pd.Series(np.concatenate([rw, np.full(30, rw[-1])]), index=dates)
        )

        got = get_sadf_jax(
            log_prices,
            model="linear",
            lags=1,
            min_length=15,
            max_window=20,
        )
        assert np.all(np.isnan(got.iloc[-12:].to_numpy()))
        if n_active == 500:
            expected = _reference_sadf_ols(
                log_prices,
                model="linear",
                lags=1,
                min_length=15,
                max_window=20,
            )
            np.testing.assert_allclose(
                got.to_numpy(),
                expected.to_numpy(),
                rtol=1e-8,
                atol=1e-8,
                equal_nan=True,
            )

    @pytest.mark.parametrize(
        "model",
        [
            "no_trend",
            "linear",
            "quadratic",
            "sm_poly_1",
            "sm_poly_2",
            "sm_exp",
            "sm_power",
        ],
    )
    def test_strict_causality_prefix_invariance_under_future_bubble(self, model):
        """
        Appending a massive future bubble must not alter earlier SADF values
        (no full-series mean/std lookahead scaling).
        """
        prefix_prices = _make_price_series(n_bars=60, seed=101)
        rng = np.random.default_rng(202)
        future_dates = pd.date_range(
            prefix_prices.index[-1] + pd.Timedelta(hours=1),
            periods=60,
            freq="1h",
            tz="UTC",
        )
        bubble_returns = np.linspace(0.05, 0.25, 60) + rng.normal(0.0, 0.15, 60)
        future_prices = pd.Series(
            prefix_prices.iloc[-1] * 100.0 * np.exp(np.cumsum(bubble_returns)),
            index=future_dates,
            name="Close",
        )
        extended_prices = pd.concat([prefix_prices, future_prices])

        input_prefix = (
            prefix_prices if model.startswith("sm") else np.log(prefix_prices)
        )
        input_extended = (
            extended_prices if model.startswith("sm") else np.log(extended_prices)
        )

        res_prefix = get_sadf_jax(
            input_prefix,
            model=model,
            lags=1,
            min_length=15,
            add_const=True,
            max_window=25,
        )
        res_extended = get_sadf_jax(
            input_extended,
            model=model,
            lags=1,
            min_length=15,
            add_const=True,
            max_window=25,
        )
        np.testing.assert_allclose(
            res_extended.loc[res_prefix.index].to_numpy(),
            res_prefix.to_numpy(),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )

        if model == "no_trend":
            res_no_const_prefix = get_sadf_jax(
                input_prefix,
                model="no_trend",
                lags=1,
                min_length=15,
                add_const=False,
                max_window=25,
            )
            res_no_const_ext = get_sadf_jax(
                input_extended,
                model="no_trend",
                lags=1,
                min_length=15,
                add_const=False,
                max_window=25,
            )
            np.testing.assert_allclose(
                res_no_const_ext.loc[res_no_const_prefix.index].to_numpy(),
                res_no_const_prefix.to_numpy(),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )

    @pytest.mark.parametrize("model", ["quadratic", "sm_poly_1", "sm_poly_2"])
    def test_long_series_early_windows_remain_finite(self, model):
        """
        On a 10,000-bar hourly series with quadratic trend terms, causal
        diagonal equilibration must keep early windows finite instead of NaN.
        """
        prices = _make_price_series(n_bars=10_000, seed=42)
        input_series = prices if model.startswith("sm") else np.log(prices)

        res = get_sadf_jax(
            input_series,
            model=model,
            lags=1,
            min_length=20,
            add_const=True,
            max_window=40,
        )
        assert np.all(np.isfinite(res.iloc[:50].to_numpy()))


class TestSADFValidationAndHygiene:
    """Input validation and ``jax_enable_x64`` isolation tests."""

    @pytest.mark.parametrize("bad_max_window", [0, -1, -50])
    def test_non_positive_max_window_raises_value_error(self, bad_max_window):
        log_prices = np.log(_make_price_series(n_bars=40, seed=1))
        with pytest.raises(ValueError, match="max_window"):
            get_sadf_jax(
                log_prices,
                model="linear",
                lags=1,
                min_length=10,
                max_window=bad_max_window,
            )

    @pytest.mark.parametrize("bad_max_window", [True, False, 15.5, "20"])
    def test_non_integer_max_window_raises_type_error(self, bad_max_window):
        log_prices = np.log(_make_price_series(n_bars=40, seed=1))
        with pytest.raises(TypeError, match="max_window"):
            get_sadf_jax(
                log_prices,
                model="linear",
                lags=1,
                min_length=10,
                max_window=bad_max_window,
            )

    def test_max_window_smaller_than_min_length_raises_even_on_short_series(self):
        short_series = np.log(_make_price_series(n_bars=5, seed=2))
        with pytest.raises(ValueError, match="max_window"):
            get_sadf_jax(
                short_series,
                model="linear",
                lags=1,
                min_length=15,
                max_window=10,
            )

    @pytest.mark.parametrize(
        ("bad_min_length", "exc_type"),
        [
            (0, ValueError),
            (-5, ValueError),
            (True, TypeError),
            (False, TypeError),
            (10.5, TypeError),
        ],
    )
    def test_invalid_min_length_raises(self, bad_min_length, exc_type):
        log_prices = np.log(_make_price_series(n_bars=40, seed=4))
        with pytest.raises(exc_type, match="min_length"):
            get_sadf_jax(
                log_prices,
                model="linear",
                lags=1,
                min_length=bad_min_length,
            )

    def test_kernel_direct_rejects_invalid_max_window(self):
        with jax.enable_x64():
            x_jax = jnp.ones((30, 2), dtype=jnp.float64)
            y_jax = jnp.ones((30, 1), dtype=jnp.float64)
            for bad_mw in (0, -3, 5):
                with pytest.raises(ValueError, match="max_window"):
                    _run_sadf_kernel(
                        x_jax,
                        y_jax,
                        min_length=10,
                        phi=0.0,
                        use_abs_penalty=False,
                        max_window=bad_mw,
                    )
            for bad_mw in (True, 12.5):
                with pytest.raises(TypeError, match="max_window"):
                    _run_sadf_kernel(
                        x_jax,
                        y_jax,
                        min_length=10,
                        phi=0.0,
                        use_abs_penalty=False,
                        max_window=bad_mw,
                    )

    def test_zero_global_jax_enable_x64_mutation_subprocess(self):
        """
        Verify in a clean Python subprocess that importing and running
        ``get_sadf_jax`` with both ``max_window=None`` and bounded ``max_window``
        leaves global ``jax.config.jax_enable_x64`` unchanged.
        """
        snippet = """
import json
import jax
import numpy as np
import pandas as pd
from pyquantflow.data.features.sadf import get_sadf_jax

after_import = bool(getattr(jax.config, "jax_enable_x64", False))
dates = pd.date_range("2023-01-01", periods=50, freq="1h", tz="UTC")
rng = np.random.default_rng(7)
log_p = pd.Series(np.cumsum(rng.normal(0.0, 0.01, 50)), index=dates)

res_full = get_sadf_jax(log_p, model="linear", lags=1, min_length=15, max_window=None)
after_full = bool(getattr(jax.config, "jax_enable_x64", False))

res_cap = get_sadf_jax(log_p, model="linear", lags=1, min_length=15, max_window=25)
after_cap = bool(getattr(jax.config, "jax_enable_x64", False))

jax.config.update("jax_enable_x64", True)
_ = get_sadf_jax(log_p, model="linear", lags=1, min_length=15, max_window=25)
preserved_true = bool(getattr(jax.config, "jax_enable_x64", False))

print(json.dumps({
    "after_import": after_import,
    "after_full": after_full,
    "after_cap": after_cap,
    "preserved_true": preserved_true,
    "full_finite": int(np.isfinite(res_full.to_numpy()).sum()),
    "cap_finite": int(np.isfinite(res_cap.to_numpy()).sum()),
}))
"""
        env = os.environ.copy()
        env["JAX_ENABLE_X64"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["after_import"] is False
        assert payload["after_full"] is False
        assert payload["after_cap"] is False
        assert payload["preserved_true"] is True
        assert payload["full_finite"] > 0
        assert payload["cap_finite"] > 0
