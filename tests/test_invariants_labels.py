"""
Domain Invariant Tests: Event-Driven Sampling, Labelling & Measure Theory.

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels.cusum import calibrate_cusum_alpha, get_cusum_events
from pyquantflow.data.labels.factory import TripleBarrierLabelFactory
from pyquantflow.data.labels.sample_weights import get_sample_weights

pytestmark = pytest.mark.offline


class TestPillar3EventSamplingLabellingAndMeasureTheory:
    """
    Mathematical invariants for path-dependent intrabar realism, discrete timeline
    measures, and CUSUM information content.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_bars=st.sampled_from([20, 30]),
        breach_bar=st.sampled_from([6, 7, 8]),
    )
    def test_invariant_triple_barrier_intrabar_extremes(self, n_bars, breach_bar):
        """
        Path-Dependent Realism Invariant: Triple barrier labelling must respect intrabar
        extremes (High/Low). If Low breaches the stop-loss level (Low <= SL), the trade
        must resolve as a Stop-Loss hit (label = 0), not as a vertical barrier timeout (label = 1),
        even if Close recovered above SL.
        """
        dates = pd.date_range("2023-01-01", periods=n_bars, freq="D", tz="UTC")
        close = pd.Series(100.0, index=dates)
        close.iloc[1] = 101.0
        close.iloc[2] = 99.0
        close.iloc[3] = 100.0

        high = pd.Series(101.0, index=dates)
        low = pd.Series(99.0, index=dates)
        low.iloc[breach_bar] = 50.0

        ticker_df = pd.DataFrame(
            {"Open": close, "High": high, "Low": low, "Close": close}, index=dates
        )
        factory = TripleBarrierLabelFactory(
            pt_mult=10.0, sl_mult=1.0, horizon=5, vol_span=5
        )
        labels = factory.generate_labels(ticker_df)

        eval_bar = breach_bar - 2
        sl_level = (
            100.0
            - 100.0
            * ticker_df["Close"].pct_change().ewm(span=5).std().iloc[eval_bar]
            * 1.0
        )
        assert low.iloc[breach_bar] < sl_level, "Setup precondition: Low breached SL"

        assigned_label = labels.iloc[eval_bar]["label"]
        assert assigned_label == 0, (
            f"Intrabar extreme blindness: bar {eval_bar} had Low breach SL at bar {breach_bar}, "
            f"but received label {assigned_label} (expected 0 for Stop-Loss hit)"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_events=st.integers(min_value=3, max_value=8),
    )
    def test_invariant_consecutive_disjoint_events_uniqueness_unity(self, n_events):
        """
        Discrete Timeline Measure Invariant: Strictly consecutive 1-bar holding periods
        (t_0, t_1] and (t_1, t_2] spanning discrete price bars have disjoint return sets.
        Concurrency c_t is identically 1 across the timeline, so uniqueness u_i must equal 1.0.
        Closed-interval double counting at transition bars must not degrade uniqueness.
        """
        dates = pd.date_range("2023-01-01", periods=n_events + 1, freq="1D", tz="UTC")
        t1 = pd.Series(dates[1:].values, index=dates[:-1])

        weights = get_sample_weights(t1, bar_index=dates)
        np.testing.assert_allclose(
            weights.values,
            1.0,
            atol=1e-5,
            err_msg="Consecutive disjoint events penalized by artificial closed-interval boundary concurrency",
        )

    @settings(max_examples=15, deadline=None)
    @given(
        alpha_step=st.sampled_from([0.2, 0.5]),
        horizon_days=st.sampled_from([4, 6]),
    )
    def test_invariant_cusum_uniqueness_calibration_non_starvation(
        self, alpha_step, horizon_days
    ):
        """
        Information Content & Non-Starvation Invariant:
        Under ``objective="uniqueness"``, ``calibrate_cusum_alpha`` must:
        1. Enforce the 10-event non-starvation floor whenever any grid candidate
           produces >= 10 valid events (rejecting sparse < 10-event thresholds
           even when their mean uniqueness ``u_bar`` reaches 1.0).
        2. Maximise total effective sample size ``sum(u_i) = N * u_bar`` on the
           underlying bar timeline ``bar_index=series.index`` across all valid
           candidates with >= 10 events.
        """
        dates = pd.date_range("2023-01-01", periods=200, freq="1D", tz="UTC")
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0.0, 0.01, 200), index=dates)
        t1 = pd.Series(
            (dates + pd.Timedelta(days=horizon_days)).to_numpy(),
            index=dates,
            dtype="datetime64[ns, UTC]",
        )
        span = 20
        vol = returns.ewm(span=span).std()

        best_alpha = calibrate_cusum_alpha(
            series=returns,
            alpha_min=0.5,
            alpha_max=4.0,
            alpha_step=alpha_step,
            span=span,
            objective="uniqueness",
            t1=t1,
        )

        grid = np.arange(0.5, 4.0 + alpha_step / 2.0, alpha_step)
        valid_scores: list[tuple[float, float, float]] = []
        sparse_mean_u: list[float] = []

        for alpha in grid:
            ev = get_cusum_events(returns, float(alpha) * vol)
            t1_slice = t1.reindex(ev).dropna()
            if len(t1_slice) < 10:
                if len(t1_slice) > 0:
                    w_sparse = get_sample_weights(t1_slice, bar_index=returns.index)
                    sparse_mean_u.append(float(w_sparse.mean()))
                continue
            w = get_sample_weights(t1_slice, bar_index=returns.index)
            valid_scores.append((float(alpha), float(w.sum()), float(w.mean())))

        assert len(valid_scores) > 0, (
            "Setup precondition: at least one candidate must have >= 10 events"
        )

        ev_best = get_cusum_events(returns, best_alpha * vol)
        t1_best = t1.reindex(ev_best).dropna()
        assert len(t1_best) >= 10, (
            f"Information starvation: calibrate_cusum_alpha selected alpha={best_alpha} "
            f"with only {len(t1_best)} events (< 10 floor)."
        )

        w_best = get_sample_weights(t1_best, bar_index=returns.index)
        best_eff_size = float(w_best.sum())
        max_grid_eff_size = max(score for _, score, _ in valid_scores)
        assert best_eff_size == pytest.approx(max_grid_eff_size, rel=1e-12, abs=1e-12)

        # Even if a sparse (< 10 event) threshold achieves u_bar == 1.0 > mean(w_best),
        # the non-starvation floor must prevent selecting it.
        if sparse_mean_u:
            assert max(sparse_mean_u) >= float(w_best.mean()) - 1e-12


class TestPhase2Pillar2HorizonReturnAttributionAndTimelineMeasures:
    """
    Mathematical and measure-theoretic invariants for forward horizon return weighting,
    boundary non-collapse, and instantaneous event measures.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([50, 70]),
        pt_mult=st.sampled_from([2.0, 3.0]),
    )
    def test_phase2_invariant_forward_horizon_return_precedence_in_sample_weights(
        self, n_days, pt_mult
    ):
        """
        Forward-Horizon vs. Backward Event Return Weighting Invariant:
        When weighting downsampled events by return magnitude, pre-computed forward
        barrier returns ([t0, t1]) must take precedence over backward bar-to-bar
        percentage changes computed on already-downsampled event indices.
        Furthermore, causal boundary handling at the initial bar must never collapse
        valid event weights to zero.
        """
        dates = pd.date_range("2023-01-01", periods=n_days, freq="1D", tz="UTC")
        prices = 100.0 + np.sin(np.linspace(0, 10, n_days)) * 15.0
        df = pd.DataFrame(
            {
                "Open": prices,
                "High": prices + 1.0,
                "Low": prices - 1.0,
                "Close": prices,
            },
            index=dates,
        )
        factory = TripleBarrierLabelFactory(
            pt_mult=pt_mult, sl_mult=2.0, horizon=5, vol_span=10
        )
        organiser = AssetOrganiser(
            data_map={"AAA": df},
            cutoff_date=str(dates[-10]),
            target_features=["label"],
            label_factory=factory,
        )
        organiser.prepare_multi_asset_frame()
        organiser.apply_continuous_labels()

        event_dates = dates[::5]
        organiser.downsample_to_events(event_dates)
        organiser.apply_sample_weights()

        weights = organiser.multi_asset["weight"]
        assert weights.iloc[0] > 1e-4, (
            f"Causal boundary collapse: initial event weight collapsed to {weights.iloc[0]:.2e} "
            f"because backward percentage change on the initial downsampled bar evaluated to zero"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_events=st.integers(min_value=5, max_value=15),
    )
    def test_phase2_invariant_instantaneous_event_non_zero_lifespan_and_timeline_consistency(
        self, n_events
    ):
        """
        Instantaneous Single-Bar Event Lifespan Invariant:
        Sample uniqueness (u_i) and concurrency (c_t) on discrete price bars must assign
        a non-zero 1-bar lifespan to instantaneous single-bar events (t0 == t1) rather
        than degenerating to zero length and collapsing sample weight to 0.0 when
        bar_index is supplied.
        """
        dates = pd.date_range("2023-01-01", periods=n_events + 5, freq="1D", tz="UTC")
        event_dates = dates[:n_events]
        t1 = pd.Series(event_dates.values, index=event_dates)

        weights = get_sample_weights(t1, bar_index=dates)
        assert np.all(weights.values > 0.0), (
            f"Instantaneous event degeneracy: single-bar events (t1 == t0) collapsed to zero weight: "
            f"{weights.values}"
        )
