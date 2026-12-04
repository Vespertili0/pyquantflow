"""
Domain Invariant Tests: Diagnostics (Uniqueness, PBO, Event Density).

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.diagnostics.events import plot_cusum_events
from pyquantflow.diagnostics.pbo import plot_cpcv_paths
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
        n_paths=st.sampled_from([10, 20]),
    )
    def test_invariant_pbo_multi_strategy_selection_evaluation(self, n_paths):
        """
        PBO Selection Bias Invariant: Probability of Backtest Overfitting (Bailey & López de Prado)
        is a multi-trial rank statistic evaluating the probability that the in-sample optimal strategy
        underperforms median out-of-sample performance across N >= 2 candidates.
        A diagnostic that merely counts the fraction of negative-Sharpe CV folds of a single strategy
        does not compute PBO.
        """

        class MockPath:
            def __init__(self, sr):
                self.returns = pd.Series([0.01, 0.02, 0.01, 0.015, 0.02])
                self.annualized_sharpe_ratio = sr

        population = [MockPath(0.50) for _ in range(n_paths)]
        res = plot_cpcv_paths(population, benchmark_sharpe=0.0)

        pbo_val = res.metadata["pbo_estimate"]
        assert "pbo_matrix" in res.metadata or "rank_distribution" in res.metadata, (
            f"PBO architectural flaw: plot_cpcv_paths reported single-strategy fold failure fraction {pbo_val} "
            f"instead of multi-trial combinatorial overfitting distribution."
        )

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
