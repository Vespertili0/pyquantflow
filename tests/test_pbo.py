"""
Unit and property-based tests for Multi-Trial PBO Statistical Hardening
(`pyquantflow.diagnostics.pbo`).

Covers Bailey, Borwein, López de Prado, and Zhu (2015) multi-trial CSCV
invariants, input validation, tie-handling, zero-variance Sharpe guards,
NaN-safe IS selection and summary statistics, DataFrame input alignment,
disjoint single-strategy CPCV path handling, and benchmark Sharpe consistency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from pyquantflow.diagnostics._renderer import DiagnosticResult
from pyquantflow.diagnostics.pbo import compute_pbo, plot_cpcv_paths

pytestmark = pytest.mark.offline


class _FakeSkfolioPopulation(list):
    """Lightweight stand-in mimicking a single-strategy skfolio.Population."""


_FakeSkfolioPopulation.__module__ = "skfolio.population._population"
_FakeSkfolioPopulation.__name__ = "Population"
_FakeSkfolioPopulation.__qualname__ = "Population"


class _MockCPCVPath:
    """Minimal portfolio path object exposing `.returns` and optional `.tag`."""

    def __init__(
        self,
        returns: pd.Series,
        sharpe: float | None = None,
        tag: str | None = None,
    ) -> None:
        self.returns = returns
        self.tag = tag
        if sharpe is not None:
            self.annualized_sharpe_ratio = sharpe


# ==============================================================================
# 1. Input Validation (N < 2, T < 2, non-2D, empty, disjoint fold arrays)
# ==============================================================================


class TestComputePBOValidation:
    """Verify compute_pbo rejects invalid shapes, small dimensions, and disjoint folds."""

    def test_rejects_single_strategy_column(self) -> None:
        returns = np.random.default_rng(42).normal(0.001, 0.01, size=(40, 1))
        with pytest.raises(ValueError, match="N >= 2"):
            compute_pbo(returns)

    def test_rejects_insufficient_observations(self) -> None:
        returns = np.array([[0.01, 0.02, -0.01]])
        with pytest.raises(ValueError, match="T >= 2"):
            compute_pbo(returns)

    def test_rejects_1d_and_3d_arrays(self) -> None:
        with pytest.raises(ValueError, match="2D"):
            compute_pbo(np.array([0.01, 0.02, 0.03, 0.04]))
        with pytest.raises(ValueError, match="2D"):
            compute_pbo(np.ones((4, 3, 2)))

    def test_rejects_empty_array(self) -> None:
        with pytest.raises(ValueError):
            compute_pbo(np.empty((0, 3)))
        with pytest.raises(ValueError):
            compute_pbo(np.empty((10, 0)))

    def test_rejects_disjoint_single_strategy_fold_matrix(self) -> None:
        """Block-diagonal NaN matrix (disjoint OOS folds of one strategy) must be rejected."""
        rng = np.random.default_rng(7)
        mat = np.full((40, 4), np.nan)
        for j in range(4):
            mat[j * 10 : (j + 1) * 10, j] = rng.normal(0.001, 0.01, size=10)

        with pytest.raises(ValueError, match="disjoint|overlapping"):
            compute_pbo(mat, n_splits=4)

    @pytest.mark.parametrize("bad_splits", [True, False, np.bool_(True), 4.5, "8"])
    def test_rejects_bool_and_non_integer_n_splits(self, bad_splits: object) -> None:
        returns = np.random.default_rng(42).normal(0.0, 0.01, size=(20, 3))
        with pytest.raises(TypeError, match="n_splits"):
            compute_pbo(returns, n_splits=bad_splits)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_max", [True, False, np.bool_(False), 10.5, "100"])
    def test_rejects_bool_and_non_integer_max_combinations(
        self, bad_max: object
    ) -> None:
        returns = np.random.default_rng(42).normal(0.0, 0.01, size=(20, 3))
        with pytest.raises(TypeError, match="max_combinations"):
            compute_pbo(returns, n_splits=4, max_combinations=bad_max)  # type: ignore[arg-type]

    def test_rejects_non_positive_max_combinations(self) -> None:
        returns = np.random.default_rng(42).normal(0.0, 0.01, size=(20, 3))
        with pytest.raises(ValueError, match="max_combinations"):
            compute_pbo(returns, n_splits=4, max_combinations=0)

    def test_rejects_combinatorial_explosion_fast(self) -> None:
        returns = np.random.default_rng(42).normal(0.0, 0.01, size=(64, 3))
        with pytest.raises(ValueError, match="max_combinations"):
            compute_pbo(returns, n_splits=32)

    def test_respects_custom_max_combinations_and_numpy_int_n_splits(self) -> None:
        returns = np.random.default_rng(42).normal(0.0, 0.01, size=(40, 3))
        with pytest.raises(ValueError, match="max_combinations"):
            compute_pbo(returns, n_splits=8, max_combinations=50)

        pbo, rank_dist, _, _ = compute_pbo(
            returns,
            n_splits=np.int64(6),
            max_combinations=50,  # type: ignore[arg-type]
        )
        assert 0.0 <= pbo <= 1.0
        assert len(rank_dist) == 20


# ==============================================================================
# 2. Rank Boundary Bias (Strict w_bar < 0.5)
# ==============================================================================


class TestRankBoundaryBias:
    """Verify tied / identical strategies yield PBO = 0.0, not 1.0."""

    def test_identical_strategies_yield_zero_pbo(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.normal(0.001, 0.01, size=(80, 1))
        tied_matrix = np.repeat(base, 5, axis=1)

        pbo, rank_dist, pbo_mat, logits = compute_pbo(tied_matrix, n_splits=8)

        assert pbo == 0.0
        np.testing.assert_allclose(rank_dist, 0.5)
        np.testing.assert_allclose(logits, 0.0, atol=1e-12)
        assert pbo_mat.shape[1] == 5

    def test_clear_winner_across_all_blocks_yields_zero_pbo(self) -> None:
        """One strictly dominant strategy across every block must have PBO == 0.0."""
        rng = np.random.default_rng(99)
        noise = rng.normal(0.0, 0.002, size=(80, 4))
        returns = np.column_stack(
            [
                0.05 + noise[:, 0],  # Dominant strategy
                -0.01 + noise[:, 1],
                -0.02 + noise[:, 2],
                -0.03 + noise[:, 3],
            ]
        )
        pbo, rank_dist, _, logits = compute_pbo(returns, n_splits=8)

        assert pbo == 0.0
        assert np.all(rank_dist > 0.5)
        assert np.all(np.isfinite(logits))


# ==============================================================================
# 3. Zero-Variance Sharpe Guard
# ==============================================================================


class TestZeroVarianceSharpeGuard:
    """Verify constant / zero-variance return streams never produce 1e8 Sharpe artefacts."""

    def test_constant_nonzero_returns_no_sharpe_explosion(self) -> None:
        const_matrix = np.full((40, 3), 0.01)

        pbo, _rank_dist, pbo_mat, logits = compute_pbo(const_matrix, n_splits=4)

        assert pbo == 0.0
        assert np.all(np.isfinite(pbo_mat))
        assert np.max(np.abs(pbo_mat)) == 0.0
        assert np.all(np.isfinite(logits))

    def test_mixed_constant_and_noisy_columns_in_plot_cpcv_paths(self) -> None:
        rng = np.random.default_rng(11)
        dates = pd.date_range("2023-01-01", periods=60, freq="B")
        df = pd.DataFrame(
            {
                "const_pos": np.full(60, 0.01),
                "const_zero": np.zeros(60),
                "noisy": rng.normal(0.001, 0.01, size=60),
            },
            index=dates,
        )

        res = plot_cpcv_paths(df, benchmark_sharpe=0.0)
        assert isinstance(res, DiagnosticResult)
        assert np.isfinite(res.metadata["median_oos_sharpe"])
        assert abs(res.metadata["median_oos_sharpe"]) < 1e4
        assert abs(res.metadata["pct95_oos_sharpe"]) < 1e4
        assert np.max(np.abs(res.metadata["pbo_matrix"])) < 1e4


# ==============================================================================
# 4. NaN-Safe IS Selection & Summary Statistics
# ==============================================================================


class TestNaNSafety:
    """Verify NaN values never win IS selection or poison summary statistics."""

    def test_nan_strategy_never_wins_is_argmax(self) -> None:
        rng = np.random.default_rng(21)
        returns = np.column_stack(
            [
                np.full(60, np.nan),  # Entirely NaN strategy
                0.05 + rng.normal(0.0, 0.002, size=60),  # Strong valid strategy
                -0.02 + rng.normal(0.0, 0.002, size=60),  # Weak valid strategy
            ]
        )

        pbo, rank_dist, _pbo_mat, logits = compute_pbo(returns, n_splits=6)

        assert np.isfinite(pbo)
        assert pbo == 0.0
        assert np.all(np.isfinite(rank_dist))
        assert np.all(np.isfinite(logits))

    def test_plot_cpcv_paths_summary_stats_ignore_nan_sharpe(self) -> None:
        dates = pd.date_range("2023-01-01", periods=40, freq="B")
        rng = np.random.default_rng(33)
        population = [
            _MockCPCVPath(
                pd.Series(rng.normal(0.001, 0.01, size=40), index=dates),
                sharpe=float("nan"),
            ),
            _MockCPCVPath(
                pd.Series(rng.normal(0.002, 0.01, size=40), index=dates),
                sharpe=1.2,
            ),
            _MockCPCVPath(
                pd.Series(rng.normal(0.0005, 0.01, size=40), index=dates),
                sharpe=0.4,
            ),
        ]

        res = plot_cpcv_paths(population, benchmark_sharpe=0.5)

        assert np.isfinite(res.metadata["median_oos_sharpe"])
        assert np.isfinite(res.metadata["pct5_oos_sharpe"])
        assert np.isfinite(res.metadata["pct95_oos_sharpe"])
        assert res.metadata["median_oos_sharpe"] == pytest.approx(0.8)


# ==============================================================================
# 5. DataFrame Input, No .fillna(0.0), Disjoint Paths & benchmark_sharpe
# ==============================================================================


class TestPlotCPCVPathsHardening:
    """Verify DataFrame handling, disjoint path safety, and benchmark_sharpe consistency."""

    def test_dataframe_input_with_more_rows_than_columns_no_index_error(self) -> None:
        rng = np.random.default_rng(55)
        dates = pd.date_range("2022-01-01", periods=100, freq="B")
        df = pd.DataFrame(
            rng.normal(0.0005, 0.01, size=(100, 4)),
            index=dates,
            columns=["s1", "s2", "s3", "s4"],
        )

        res = plot_cpcv_paths(df, benchmark_sharpe=0.25)

        assert isinstance(res, DiagnosticResult)
        assert res.metadata["n_paths"] == 4
        assert 0.0 <= res.metadata["pbo_estimate"] <= 1.0
        assert res.metadata["pbo_matrix"].shape[1] == 4
        assert len(res.figure.data) == 4 + 4  # p95, p5, 4 paths, median, histogram

    def test_disjoint_oos_paths_not_zero_padded_and_not_fed_to_compute_pbo(
        self,
    ) -> None:
        rng = np.random.default_rng(77)
        d1 = pd.date_range("2022-01-01", periods=30, freq="B")
        d2 = pd.date_range("2022-06-01", periods=30, freq="B")
        d3 = pd.date_range("2023-01-01", periods=30, freq="B")

        disjoint_paths = [
            _MockCPCVPath(pd.Series(rng.normal(0.01, 0.01, size=30), index=d1)),
            _MockCPCVPath(pd.Series(rng.normal(0.01, 0.01, size=30), index=d2)),
            _MockCPCVPath(pd.Series(rng.normal(0.01, 0.01, size=30), index=d3)),
        ]

        res = plot_cpcv_paths(disjoint_paths, benchmark_sharpe=0.0)

        assert res.metadata["n_paths"] == 3
        assert res.metadata["pbo_applicable"] is False
        assert np.isnan(res.metadata["pbo_estimate"])
        assert res.metadata["pbo_matrix"].shape == (0, 3)
        assert len(res.metadata["rank_distribution"]) == 0
        # Ensure individual path traces were not artificially zero-padded across disjoint dates
        path_trace_0 = res.figure.data[2]
        assert np.sum(np.isfinite(path_trace_0.y)) == 30

    def test_single_strategy_skfolio_population_not_conflated_into_compute_pbo(
        self,
    ) -> None:
        rng = np.random.default_rng(88)
        dates = pd.date_range("2022-01-01", periods=50, freq="B")
        pop = _FakeSkfolioPopulation(
            [
                _MockCPCVPath(
                    pd.Series(rng.normal(0.001, 0.01, size=50), index=dates),
                    sharpe=0.8,
                    tag="single_strategy",
                )
                for _ in range(5)
            ]
        )

        res = plot_cpcv_paths(pop, benchmark_sharpe=1.0)

        assert res.metadata["n_paths"] == 5
        assert res.metadata["pbo_applicable"] is False
        assert np.isnan(res.metadata["pbo_estimate"])
        assert res.metadata["benchmark_sharpe"] == 1.0
        assert res.metadata["pct_below_benchmark"] == pytest.approx(1.0)

    def test_benchmark_sharpe_honoured_when_n_paths_ge_2(self) -> None:
        rng = np.random.default_rng(91)
        dates = pd.date_range("2022-01-01", periods=60, freq="B")
        population = [
            _MockCPCVPath(
                pd.Series(rng.normal(0.001, 0.01, size=60), index=dates), sharpe=sr
            )
            for sr in [-0.5, 0.2, 0.8, 1.5]
        ]

        res_low = plot_cpcv_paths(population, benchmark_sharpe=0.0)
        res_high = plot_cpcv_paths(population, benchmark_sharpe=1.0)

        assert res_low.metadata["benchmark_sharpe"] == 0.0
        assert res_low.metadata["pct_below_benchmark"] == pytest.approx(0.25)
        assert res_high.metadata["benchmark_sharpe"] == 1.0
        assert res_high.metadata["pct_below_benchmark"] == pytest.approx(0.75)

        # Verify benchmark vertical line is drawn on panel 2
        vline_xs = [
            shape.x0 for shape in res_high.figure.layout.shapes if shape.x0 == shape.x1
        ]
        assert any(np.isclose(x, 1.0) for x in vline_xs)

    def test_real_skfolio_population_and_ndarray_paths_handled(self) -> None:
        from skfolio import Population, Portfolio

        rng = np.random.default_rng(101)
        dates = pd.date_range("2023-01-02", periods=60, freq="B")
        rets = pd.DataFrame(
            rng.normal(0.001, 0.01, size=(60, 2)),
            index=dates,
            columns=["A", "B"],
        )
        pop = Population(
            [
                Portfolio(X=rets, weights=np.array([0.8, 0.2]), tag="p1"),
                Portfolio(X=rets, weights=np.array([0.2, 0.8]), tag="p2"),
                Portfolio(X=rets, weights=np.array([0.5, 0.5]), tag="p3"),
            ]
        )
        res_sk = plot_cpcv_paths(pop, benchmark_sharpe=0.0)
        assert isinstance(res_sk, DiagnosticResult)
        assert res_sk.metadata["n_paths"] == 3
        assert np.isfinite(res_sk.metadata["median_oos_sharpe"])

        # Raw 1D np.ndarray .returns without returns_df or annualized_sharpe_ratio
        class _NdarrayPath:
            def __init__(self, arr: np.ndarray) -> None:
                self.returns = arr

        raw_pop = [_NdarrayPath(rng.normal(0.001, 0.01, size=60)) for _ in range(4)]
        res_raw = plot_cpcv_paths(raw_pop, benchmark_sharpe=0.0)
        assert res_raw.metadata["n_paths"] == 4
        assert np.isfinite(res_raw.metadata["median_oos_sharpe"])


# ==============================================================================
# 6. Hypothesis Property-Based Tests
# ==============================================================================


@st.composite
def _return_matrix_strategy(draw: st.DrawFn) -> np.ndarray:
    """Generate finite (T, N) return matrices with T in [16, 64] and N in [2, 6]."""
    n_obs = draw(st.integers(min_value=16, max_value=64))
    n_strats = draw(st.integers(min_value=2, max_value=6))
    return draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(n_obs, n_strats),
            elements=st.floats(
                min_value=-0.2,
                max_value=0.2,
                allow_nan=False,
                allow_infinity=False,
                allow_subnormal=False,
            ),
        )
    )


class TestPBOHypothesisProperties:
    """Property-based invariants for Bailey et al. (2015) multi-trial CSCV PBO."""

    @settings(max_examples=25, deadline=None)
    @given(
        returns=_return_matrix_strategy(),
        n_splits=st.sampled_from([4, 6, 8]),
    )
    def test_pbo_bounded_and_logits_finite(
        self, returns: np.ndarray, n_splits: int
    ) -> None:
        pbo, rank_dist, pbo_mat, logits = compute_pbo(returns, n_splits=n_splits)

        assert 0.0 <= pbo <= 1.0
        assert np.all((rank_dist > 0.0) & (rank_dist < 1.0))
        assert np.all(np.isfinite(logits))
        assert np.all(np.isfinite(pbo_mat))
        assert pbo_mat.shape[1] == returns.shape[1]

    @settings(max_examples=20, deadline=None)
    @given(
        returns=_return_matrix_strategy(),
        scale=st.floats(
            min_value=1e-3,
            max_value=1e3,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    def test_pbo_invariant_under_positive_scalar_rescaling(
        self, returns: np.ndarray, scale: float
    ) -> None:
        pbo_base, ranks_base, _, logits_base = compute_pbo(returns, n_splits=4)
        pbo_scaled, ranks_scaled, _, logits_scaled = compute_pbo(
            returns * scale, n_splits=4
        )

        assert pbo_scaled == pytest.approx(pbo_base)
        np.testing.assert_allclose(ranks_scaled, ranks_base, atol=1e-12)
        np.testing.assert_allclose(logits_scaled, logits_base, atol=1e-9)

    @settings(max_examples=15, deadline=None)
    @given(
        n_obs=st.integers(min_value=0, max_value=20),
        n_strats=st.integers(min_value=0, max_value=1),
    )
    def test_rejects_n_less_than_2_or_empty(self, n_obs: int, n_strats: int) -> None:
        returns = np.zeros((n_obs, n_strats), dtype=float)
        with pytest.raises(ValueError):
            compute_pbo(returns)
