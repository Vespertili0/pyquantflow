"""
Domain Invariant Tests: Diagnostics (Uniqueness, PBO, Event Density).

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.diagnostics.events import plot_cusum_events
from pyquantflow.diagnostics.pbo import compute_pbo, plot_cpcv_paths
from pyquantflow.diagnostics.uniqueness import plot_sample_concurrency

pytestmark = pytest.mark.offline


class TestPillar4DiagnosticsInvariants:
    """
    Mathematical invariants for scale-invariant Kish effective sample size,
    multi-trial PBO rank formulations, and calendar time-base consistency.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        scale=st.sampled_from([0.01, 10.0, 100.0]),
    )
    def test_invariant_kish_effective_sample_size_scale_invariance(self, scale):
        """
        Scale-Invariance of Effective Sample Size: Kish's ESS N_eff = (sum w_i)^2 / sum w_i^2
        is mathematically scale-invariant: N_eff(c * w) == N_eff(w) for all c > 0.
        Diagnostics must not report unnormalised weight sums as effective sample size.
        """
        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        t1 = pd.Series(dates[1:].values, index=dates[:-1])
        base_weights = pd.Series(1.0, index=t1.index)
        scaled_weights = pd.Series(scale, index=t1.index)

        res_base = plot_sample_concurrency(t1, weight_series=base_weights)
        res_scaled = plot_sample_concurrency(t1, weight_series=scaled_weights)

        ess_base = res_base.metadata["effective_sample_size"]
        ess_scaled = res_scaled.metadata["effective_sample_size"]

        assert abs(ess_base - ess_scaled) < 1e-4, (
            f"Scale-dependence violation: effective sample size changed from {ess_base} to {ess_scaled} "
            f"under weight scaling factor {scale}"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_strats=st.integers(min_value=3, max_value=5),
        n_obs=st.sampled_from([64, 80]),
    )
    def test_invariant_pbo_multi_strategy_selection_evaluation(self, n_strats, n_obs):
        """
        PBO Selection Bias Invariant: Probability of Backtest Overfitting (Bailey et al., 2015)
        evaluates the probability that the in-sample optimal strategy across N >= 2 aligned
        candidates underperforms median out-of-sample performance across CSCV combinations.
        - Consistently dominant strategy -> PBO == 0.0 and w_bar > 0.5.
        - Regime-overfitted strategies (winning IS, losing OOS) -> PBO > 0.5.
        - Single-strategy skfolio Populations must never be conflated into multi-trial PBO.
        """
        rng = np.random.default_rng(123)
        dates = pd.date_range("2023-01-01", periods=n_obs, freq="B", tz="UTC")

        # 1. Consistently dominant candidate yields PBO == 0.0
        noise = rng.normal(0.0, 0.002, size=(n_obs, n_strats))
        dom_cols = [0.03 + noise[:, 0]] + [
            -0.01 * (j + 1) + noise[:, j] for j in range(1, n_strats)
        ]
        dom_df = pd.DataFrame(
            np.column_stack(dom_cols),
            index=dates,
            columns=[f"strat_{j}" for j in range(n_strats)],
        )
        res_dom = plot_cpcv_paths(dom_df, benchmark_sharpe=0.0)
        assert res_dom.metadata["pbo_applicable"] is True
        assert res_dom.metadata["pbo_estimate"] == 0.0
        assert res_dom.metadata["pbo_matrix"].shape == (math.comb(8, 4), n_strats)
        assert len(res_dom.metadata["rank_distribution"]) == math.comb(8, 4)
        assert np.all(res_dom.metadata["rank_distribution"] > 0.5)
        assert np.all(np.isfinite(res_dom.metadata["pbo_logits"]))

        # 2. Adversarial block-overfitted candidates (each wins one IS block, loses OOS) -> PBO == 1.0
        block_size = n_obs // 4
        overfit_cols = []
        for j in range(n_strats):
            col = np.full(n_obs, -0.01) + rng.normal(0.0, 0.0002, size=n_obs)
            b = j % 4
            col[b * block_size : (b + 1) * block_size] = 0.05 + rng.normal(
                0.0, 0.0002, size=block_size
            )
            overfit_cols.append(col)
        overfit_mat = np.column_stack(overfit_cols)
        pbo_overfit, rank_overfit, _, logits_overfit = compute_pbo(
            overfit_mat, n_splits=4
        )
        assert pbo_overfit > 0.5
        assert np.all((rank_overfit > 0.0) & (rank_overfit < 1.0))
        assert np.all(np.isfinite(logits_overfit))

        # 3. Single-strategy Population must never be conflated into compute_pbo
        class _SingleStratPop(list):
            pass

        _SingleStratPop.__module__ = "skfolio.population._population"
        _SingleStratPop.__name__ = "Population"

        class _SinglePath:
            def __init__(self, r):
                self.returns = r
                self.tag = "single_strategy"

        single_pop = _SingleStratPop(
            [_SinglePath(dom_df.iloc[:, 0]) for _ in range(n_strats)]
        )
        res_single = plot_cpcv_paths(single_pop, benchmark_sharpe=0.0)
        assert res_single.metadata["pbo_applicable"] is False
        assert np.isnan(res_single.metadata["pbo_estimate"])

    @settings(max_examples=15, deadline=None)
    @given(
        n_events=st.integers(min_value=5, max_value=15),
    )
    def test_phase2_invariant_event_density_calendar_vs_trading_day_scaling(
        self, n_events
    ):
        """
        Calendar vs. Trading Day Annualisation Consistency Invariant:
        Diagnostic event density metrics (plot_cusum_events) must use consistent time bases
        when converting timestamp deltas (calendar days vs. trading bars) into annualised rates.
        A timedelta measured in calendar days must not be divided by 252 (trading days).
        """
        total_days = 365
        dates = pd.date_range("2023-01-01", periods=total_days, freq="1D")
        df = pd.DataFrame({"Close": np.linspace(100.0, 120.0, total_days)}, index=dates)

        step = max(1, total_days // n_events)
        events = dates[::step][:n_events]

        res = plot_cusum_events(df, events=events)
        reported_density = res.metadata["event_density"]

        calendar_years = (dates[-1] - dates[0]).days / 365.25
        expected_density = len(events) / calendar_years

        assert abs(reported_density - expected_density) < 1.0, (
            f"Time-base scaling inconsistency: plot_cusum_events reported density {reported_density:.2f} "
            f"instead of {expected_density:.2f} due to dividing calendar day differences by 252."
        )
