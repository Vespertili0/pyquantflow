"""
Mathematical Invariant Property-Based Test Suite for pyquantflow.

Organized across the Four Theoretical Domain Pillars:
1. Temporal Causality, Panel Alignment & Cross-Validation
2. Time-Series Econometrics, Linear Algebra & Kernels
3. Event-Driven Sampling, Labelling & Measure Theory
4. Ensemble Architecture, Portfolio Evaluation & Diagnostics

All tests generate pure in-memory synthetic data with zero dependency on local databases.
JAX-compiled kernels and heavy profilers are constrained to fixed/bucketed lengths with
@settings(max_examples=15, deadline=None) to prevent XLA re-compilation thrashing.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from sklearn.dummy import DummyClassifier

# Pillar 1 Imports
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels import BaseLabelFactory
from pyquantflow.data.utils import align_and_ffill_multiasset
from pyquantflow.model.cross_validation import PurgedKFoldCV

# Pillar 2 Imports
from pyquantflow.data.features.sadf import get_sadf_jax
from pyquantflow.data.sk_transformers import (
    FractionalDiffTransformer,
    GSADFTransformer,
    TrendScanningTransformer,
)
from pyquantflow.model.feature_evaluation import FeatureEvaluator

# Pillar 3 Imports
from pyquantflow.data.labels.cusum import calibrate_cusum_alpha, get_cusum_events
from pyquantflow.data.labels.factory import TripleBarrierLabelFactory
from pyquantflow.data.labels.sample_weights import get_sample_weights
from pyquantflow.diagnostics.uniqueness import plot_sample_concurrency

# Pillar 4 Imports
from pyquantflow.backtesting.batchbacktest import BatchBacktester
from pyquantflow.data.features.microstructure import CORWIN_SCHULTZ
from pyquantflow.diagnostics.pbo import plot_cpcv_paths
from pyquantflow.model.classifier import PrimarySecondaryClassifier


# =====================================================================
# Pillar 1: Temporal Causality, Panel Alignment & Cross-Validation
# =====================================================================
class TestPillar1TemporalCausalityAndCrossValidation:
    """
    Mathematical and causal invariants for filtration, panel alignment,
    horizon purging, and embargo isolation.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        years=st.lists(
            st.integers(min_value=2020, max_value=2025),
            min_size=3,
            max_size=6,
            unique=True,
        )
    )
    def test_invariant_align_and_ffill_zero_lookahead(self, years):
        """
        Filtration Invariant: Multi-asset panel alignment must strictly adhere to
        filtration F_t. An asset observed only starting at T_start must NEVER have
        values backfilled into dates t < T_start, regardless of DataFrame row order.
        """
        dates = [pd.Timestamp(f"{y}-01-01") for y in years]
        dates_shuffled = [dates[1], dates[0], dates[2]]
        idx = pd.MultiIndex.from_tuples(
            [
                (dates_shuffled[0], "AAA"),
                (dates_shuffled[1], "BBB"),
                (dates_shuffled[2], "BBB"),
            ],
            names=["datetime", "ticker"],
        )
        df = pd.DataFrame({"Close": [100.0, 50.0, 60.0]}, index=idx)
        aligned = align_and_ffill_multiasset(df)

        earlier_date = min(dates_shuffled[0], dates_shuffled[1])
        later_date = max(dates_shuffled[0], dates_shuffled[1])
        if dates_shuffled[0] == later_date:
            assert (earlier_date, "AAA") not in aligned.index, (
                f"Lookahead violation: AAA observed at {later_date} was backfilled into {earlier_date}"
            )

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([40, 60]),
        horizon=st.integers(min_value=3, max_value=8),
        embargo_days=st.integers(min_value=2, max_value=5),
    )
    def test_invariant_purged_kfold_embargo_anchoring(
        self, n_days, horizon, embargo_days
    ):
        """
        Embargo Isolation Invariant: In PurgedKFoldCV, post-test embargoes must anchor
        to the full resolution of test events (max_{j in Test} t_{1, j}) rather than
        the test fold entry cutoff (max_{j in Test} t_{0, j}).
        Any training observation starting after the test fold must satisfy:
            min(t_{0, train}) >= max(t_{1, test}) + embargo_period
        """
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        t1 = dates + pd.Timedelta(days=horizon)
        X = pd.DataFrame({"feat": range(n_days), "t1": t1}, index=dates)

        embargo_pct = embargo_days / n_days
        cv = PurgedKFoldCV(n_splits=3, t1="t1", embargo_pct=embargo_pct)

        for train_idx, test_idx in cv.split(X):
            post_train_idx = train_idx[train_idx > test_idx.max()]
            if len(post_train_idx) == 0:
                continue

            test_max_t1 = t1[test_idx].max()
            first_post_train_t0 = dates[post_train_idx[0]]
            expected_min_train_t0 = test_max_t1 + pd.Timedelta(days=embargo_days)

            assert first_post_train_t0 >= expected_min_train_t0, (
                f"Embargo swallowed: test max t1 is {test_max_t1}, "
                f"first train sample starts at {first_post_train_t0} < {expected_min_train_t0}"
            )

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([30, 50]),
        horizon=st.integers(min_value=3, max_value=6),
    )
    def test_invariant_purged_kfold_multiasset_external_t1_purging(
        self, n_days, horizon
    ):
        """
        Multi-Asset Purging Invariant: When PurgedKFoldCV receives an external t1 Series
        with a MultiIndex panel (['datetime', 'ticker']), it must correctly align t1
        with the datetime level and purge overlapping training observations.
        When t1 > t0, |Train| + |Test| must be strictly less than |X|.
        """
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        t1_series = pd.Series(dates + pd.Timedelta(days=horizon), index=dates)

        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        X = pd.DataFrame({"feat": np.arange(len(midx), dtype=float)}, index=midx)

        cv = PurgedKFoldCV(n_splits=2, t1=t1_series, embargo_pct=0.0)
        for train_idx, test_idx in cv.split(X):
            assert len(train_idx) + len(test_idx) < len(X), (
                f"Silent purging failure: len(train)={len(train_idx)}, "
                f"len(test)={len(test_idx)}, total={len(X)}. Overlapping event horizons were not purged."
            )

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([25, 40]),
        horizon=st.integers(min_value=3, max_value=7),
    )
    def test_invariant_holdout_train_test_horizon_purging(self, n_days, horizon):
        """
        Holdout Horizon Purging Invariant: When splitting a panel at cutoff_date,
        all training observations whose active label horizon t1 extends to or past
        cutoff_date must be purged:
            forall i in Train, t_{1, i} < CutoffDate
        """
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        cutoff_idx = n_days // 2
        cutoff_date = str(dates[cutoff_idx])

        class SyntheticLabelFactory(BaseLabelFactory):
            def generate_labels(self, df, price_col="Close"):
                return pd.DataFrame(
                    {
                        "label": 1,
                        "t1": df.index + pd.Timedelta(days=horizon),
                        "tbl_return": 0.01,
                    },
                    index=df.index,
                )

            def generate_weights(self, t1, returns):
                return pd.Series(1.0, index=returns.index)

        organiser = AssetOrganiser(
            data_map={
                "AAA": pd.DataFrame(
                    {"Close": 100.0 + np.arange(n_days, dtype=float)}, index=dates
                )
            },
            cutoff_date=cutoff_date,
            target_features=["label"],
            label_factory=SyntheticLabelFactory(),
        )
        organiser.apply_continuous_labels()

        cutoff_ts = pd.to_datetime(cutoff_date, utc=True)
        max_train_t1 = pd.to_datetime(
            organiser.multi_asset_train["t1"], utc=True
        ).max()
        assert max_train_t1 < cutoff_ts, (
            f"Horizon leak into holdout test set: max train t1 is {max_train_t1} >= cutoff {cutoff_ts}"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        future_return=st.sampled_from([0.5, 1.0]),
    )
    def test_invariant_sample_weight_returns_zero_backward_filling(
        self, future_return
    ):
        """
        Filtration Invariant in Return Attribution: The initial unobserved return at t_0
        must NEVER be backward-filled with future return from (t_0 -> t_1).
        Backward filling propagates future returns into sample weights at t_0.
        """
        dates = pd.date_range("2020-01-01", periods=3, freq="D")

        class PassThroughWeightsFactory(BaseLabelFactory):
            def generate_labels(self, df, price_col="Close"):
                return pd.DataFrame(
                    {"label": 1, "t1": df.index + pd.Timedelta(days=1)},
                    index=df.index,
                )

            def generate_weights(self, t1, returns):
                return returns

        # Day 0: 100.0, Day 1: 100*(1 + future_return), Day 2: same
        prices = [100.0, 100.0 * (1.0 + future_return), 100.0 * (1.0 + future_return)]
        organiser = AssetOrganiser(
            data_map={"AAA": pd.DataFrame({"Close": prices}, index=dates)},
            cutoff_date=str(dates[2]),
            target_features=["label"],
            label_factory=PassThroughWeightsFactory(),
        )
        organiser.prepare_multi_asset_frame()
        organiser.multi_asset = organiser._labels.apply_continuous_labels(
            organiser.multi_asset, "Close"
        )
        res = organiser._labels.apply_sample_weights(
            organiser.multi_asset, price_col="Close"
        )
        weights = res["weight"].values

        assert weights[0] == 0.0, (
            f"Backward fill return leakage: Day 0 return was backward-filled with future return {weights[0]}"
        )


# =====================================================================
# Pillar 2: Time-Series Econometrics, Linear Algebra & Kernels
# =====================================================================
class TestPillar2EconometricsLinearAlgebraAndKernels:
    """
    Mathematical and linear algebra invariants for design matrices,
    scikit-learn transformer contracts, sample preservation, and feature filtering.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        length=st.sampled_from([35, 50, 70]),
        phi=st.sampled_from([0.0, 0.5]),
    )
    def test_invariant_sadf_sm_power_full_rank(self, length, phi):
        """
        Design Matrix Full-Rank Invariant: For SADF model='sm_power', the design matrix
        must contain non-zero log_trend columns so that X'X is non-singular and the
        resulting regression test statistics are finite (not 100% NaN).
        """
        t = np.linspace(1.0, 3.0, length)
        prices = pd.Series(np.exp(t) + 0.01 * np.arange(length, dtype=float))

        res = get_sadf_jax(prices, model="sm_power", lags=1, min_length=15, phi=phi)
        valid = res.dropna()
        assert len(valid) > 0, (
            "Rank-deficient design matrix: SADF model='sm_power' yielded 100% NaNs due to zero log_trend vector"
        )
        assert np.all(np.isfinite(valid.values))

    @settings(max_examples=15, deadline=None)
    @given(
        length=st.sampled_from([30, 45, 60]),
        n_cols=st.sampled_from([2, 3]),
    )
    def test_invariant_trend_scanning_transformer_2d_contract(self, length, n_cols):
        """
        Scikit-Learn 2D Contract Invariant: TrendScanningTransformer.transform(X) on a
        multi-column 2D DataFrame must execute without raising TypeError and preserve
        the sample row count: len(out) == len(X).
        """
        cols = {
            f"ticker_{i}": np.linspace(10.0, 50.0, length) + 0.1 * i
            for i in range(n_cols)
        }
        df = pd.DataFrame(cols)

        transformer = TrendScanningTransformer(windows=[5, 10])
        out = transformer.transform(df)
        assert len(out) == length, (
            f"Expected {length} rows, but got {len(out)} rows from TrendScanningTransformer"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        length=st.sampled_from([40, 60, 80]),
    )
    def test_invariant_gsadf_transformer_length_preservation(self, length):
        """
        Sample Length Preservation Invariant: Scikit-learn transformers must not truncate
        samples: len(transform(X)) == len(X). Uncalculated warm-up rows must be padded
        with NaNs rather than sliced off with .iloc[min_length:].
        """
        series = pd.Series(np.log(np.linspace(10.0, 50.0, length)))
        transformer = GSADFTransformer(min_length=15, lags=1)

        out = transformer.transform(series)
        assert len(out) == length, (
            f"Sample truncation violation: GSADFTransformer truncated length from {length} to {len(out)}"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        length=st.sampled_from([30, 50]),
    )
    def test_invariant_fractional_diff_transformer_shape_invariance(self, length):
        """
        Dimensional Invariance: A 2D DataFrame input to FractionalDiffTransformer must
        return a 2D DataFrame output (preserving tabular dimensions), not mutate into a 1D Series.
        """
        df_single = pd.DataFrame({"Close": np.linspace(100.0, 150.0, length)})
        transformer = FractionalDiffTransformer(d=0.4)

        out = transformer.transform(df_single)
        assert isinstance(out, pd.DataFrame), (
            f"Dimensional mutation: expected pd.DataFrame but received {type(out)}"
        )
        assert out.shape == df_single.shape, (
            f"Shape mismatch: expected {df_single.shape} but got {out.shape}"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        length=st.sampled_from([40, 60]),
    )
    def test_invariant_gate1_zero_information_feature_pruning(self, length):
        """
        Information Memory Invariant: Gate 1 feature filtering in FeatureEvaluator must
        prune uninformative, zero-variance features whose autocorrelation is undefined/NaN,
        rather than retaining constant features.
        """
        dates = pd.date_range("2020-01-01", periods=length)
        df = pd.DataFrame(
            {
                "informative": np.linspace(10.0, 50.0, length)
                + 0.1 * np.sin(np.arange(length)),
                "constant_zero_info": [42.0] * length,
                "target": [0, 1] * (length // 2),
            },
            index=dates,
        )

        evaluator = FeatureEvaluator(
            features=["informative", "constant_zero_info"],
            target_col="target",
            memory_threshold=0.05,
        )
        evaluator.fit_transform_features(df)

        assert "constant_zero_info" not in evaluator.features, (
            "Gate 1 failed to prune zero-information constant feature with undefined autocorrelation"
        )


# =====================================================================
# Pillar 3: Event-Driven Sampling, Labeling & Measure Theory
# =====================================================================
class TestPillar3EventSamplingLabelingAndMeasureTheory:
    """
    Mathematical invariants for path-dependent intrabar realism, discrete timeline
    measures, scale-invariant Kish effective sample size, and CUSUM information content.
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
        # Small fluctuations so EWMA volatility is non-zero
        close.iloc[1] = 101.0
        close.iloc[2] = 99.0
        close.iloc[3] = 100.0

        high = pd.Series(101.0, index=dates)
        low = pd.Series(99.0, index=dates)
        # Intrabar crash on breach_bar: Low plunges to 50.0 (SL breached!), but Close stays 100.0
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
        dates = pd.date_range(
            "2023-01-01", periods=n_events + 1, freq="1D", tz="UTC"
        )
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
        alpha_step=st.sampled_from([0.2, 0.5]),
    )
    def test_invariant_cusum_uniqueness_calibration_non_starvation(self, alpha_step):
        """
        Information Content Invariant: CUSUM threshold calibration under objective='uniqueness'
        must optimize total effective sample size (N * u_bar) rather than pure mean uniqueness (u_bar),
        preventing the optimizer from starving the dataset down to the floor of 10 events.
        The selected alpha must preserve total information content compared to lower alpha.
        """
        dates = pd.date_range("2023-01-01", periods=200, freq="1D", tz="UTC")
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0, 0.01, 200), index=dates)
        t1 = pd.Series(dates + pd.Timedelta(days=5), index=dates)
        vol = returns.ewm(span=20).std()

        best_alpha = calibrate_cusum_alpha(
            series=returns,
            alpha_min=0.5,
            alpha_max=3.0,
            alpha_step=alpha_step,
            objective="uniqueness",
            t1=t1,
        )
        ev_best = get_cusum_events(returns, best_alpha * vol)
        w_best = get_sample_weights(t1.reindex(ev_best).dropna())

        ev_min = get_cusum_events(returns, 0.5 * vol)
        w_min = get_sample_weights(t1.reindex(ev_min).dropna())

        assert w_best.sum() >= w_min.sum(), (
            f"Information starvation: calibrate_cusum_alpha selected alpha={best_alpha} collapsing "
            f"total information from {w_min.sum():.2f} to {w_best.sum():.2f} because mean uniqueness rewards maximum sparsity"
        )


# =====================================================================
# Pillar 4: Ensemble Architecture, Portfolio Evaluation & Diagnostics
# =====================================================================
class TestPillar4EnsemblePortfolioDiagnosticsAndMetrics:
    """
    Mathematical invariants for hierarchical meta-model conditioning,
    Jensen's inequality in microstructure spreads, pooled portfolio statistics,
    and multi-trial PBO rank formulations.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([40, 60]),
        primary_side=st.sampled_from([-1]),
        secondary_decision=st.sampled_from([1]),
    )
    def test_invariant_meta_classifier_directional_consistency(
        self, n_samples, primary_side, secondary_decision
    ):
        """
        Hierarchical Directional Conditioning Invariant: In primary/secondary meta-labeling,
        the final ensemble decision must combine the primary trade direction with secondary actionability:
            y_final = y_prim * y_sec
        When the primary model predicts a SHORT position (y_prim = -1) and the secondary model
        confirms execution (y_sec = 1), the final prediction must be -1 (SHORT), not +1 (LONG).
        """
        X = pd.DataFrame({
            "f1": np.linspace(-1.0, 1.0, n_samples),
            "f2": np.linspace(1.0, 2.0, n_samples),
        })
        prim = DummyClassifier(strategy="constant", constant=primary_side)
        prim.fit(X[["f1"]], [primary_side] * n_samples)

        sec = DummyClassifier(strategy="constant", constant=secondary_decision)
        sec.fit(
            np.column_stack([X[["f2"]].values, np.zeros(n_samples)]),
            [secondary_decision] * n_samples,
        )

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            prefitted=True,
        )

        preds = clf.predict(X)
        expected = primary_side * secondary_decision
        assert np.all(preds == expected), (
            f"Directional inversion violation: primary model predicted {primary_side} and secondary predicted "
            f"{secondary_decision}, but ensemble outputted {preds[0]} (expected {expected})"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n=st.sampled_from([50, 70]),
        window=st.sampled_from([5, 8]),
    )
    def test_invariant_corwin_schultz_jensen_inequality(self, n, window):
        """
        Jensen's Inequality Invariant: Corwin & Schultz (2012) spreads must be computed
        from daily non-negative alphas and spreads S_t = max(0, 2(e^alpha_t - 1) / (1 + e^alpha_t))
        BEFORE rolling window averaging. Evaluating alpha using window-averaged beta and gamma
        violates Jensen's inequality and causes spreads to collapse to zero.
        """
        def _theoretical_corwin_schultz(high_s, low_s, window):
            high_s = pd.Series(high_s)
            low_s = pd.Series(low_s)
            log_hl_sq = np.log(high_s / low_s) ** 2
            two_day_sum = log_hl_sq + log_hl_sq.shift(1)
            composite_high = np.fmax(high_s, high_s.shift(1))
            composite_low = np.fmin(low_s, low_s.shift(1))
            gamma_raw = np.log(composite_high / composite_low) ** 2

            k = 3.0 - 2.0 * np.sqrt(2.0)
            alpha = (
                np.sqrt(2.0 * two_day_sum) - np.sqrt(two_day_sum)
            ) / k - np.sqrt(gamma_raw / k)
            alpha_clamped = alpha.clip(lower=0.0)
            exp_alpha = np.exp(alpha_clamped)
            daily_spread = 2.0 * (exp_alpha - 1.0) / (1.0 + exp_alpha)
            return daily_spread.rolling(window=window).mean().values

        rng = np.random.default_rng(42)
        mid = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        high = mid * 1.02
        low = mid * 0.98

        current_cs = CORWIN_SCHULTZ(high, low, window=window)
        true_cs = _theoretical_corwin_schultz(high, low, window=window)

        valid = ~np.isnan(current_cs) & ~np.isnan(true_cs)
        np.testing.assert_allclose(
            current_cs[valid],
            true_cs[valid],
            atol=1e-4,
            err_msg="Corwin-Schultz violates Jensen's inequality by pre-averaging beta and gamma prior to non-linear transformation",
        )

    @settings(max_examples=15, deadline=None)
    @given(
        t1=st.integers(min_value=1, max_value=3),
        t2=st.integers(min_value=50, max_value=100),
    )
    def test_invariant_batch_backtester_pooled_win_rate_simpsons_paradox(
        self, t1, t2
    ):
        """
        Portfolio Non-Additivity Invariant: Pooled Win Rate across multi-asset batch runs
        must equal sum(Wins) / sum(Trades) to prevent Simpson's paradox.
        Unweighted arithmetic means of per-asset win rates severely distort portfolio metrics.
        """
        bb = BatchBacktester(":memory:")
        individual = {
            "SYM1": {"# Trades": t1, "Win Rate [%]": 100.0, "Return [%]": 5.0},
            "SYM2": {"# Trades": t2, "Win Rate [%]": 0.0, "Return [%]": -5.0},
        }
        averages = bb._calculate_averages(individual)
        true_pooled_win_rate = (t1 * 100.0 + t2 * 0.0) / (t1 + t2)

        assert abs(averages["Win Rate [%]"] - true_pooled_win_rate) < 1e-3, (
            f"Simpson's paradox: BatchBacktester computed unweighted arithmetic mean {averages['Win Rate [%]']}%, "
            f"expected pooled {true_pooled_win_rate:.2f}%"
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
        n_samples=st.sampled_from([30, 50]),
    )
    def test_invariant_meta_classifier_timeout_non_actionability(
        self, n_samples
    ):
        """
        Meta-Labeling Conditioning Invariant: Vertical barrier timeouts (label 1) represent
        non-events/indecision where neither take profit nor stop loss was hit.
        Predicting a timeout must NEVER be treated as an actionable trade success (y_secondary = 1).
        y_secondary should be 0 for timeout outcomes.
        """
        y_primary = np.ones(n_samples, dtype=int)  # All timeouts (label 1)
        X = pd.DataFrame({
            "f1": np.linspace(-1.0, 1.0, n_samples),
            "f2": np.linspace(1.0, 2.0, n_samples),
        })

        prim = DummyClassifier(strategy="constant", constant=1)
        sec = DummyClassifier(strategy="constant", constant=1)

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
        )
        clf.fit(X, y_primary)

        # In current code: y_secondary = (oof_preds == y_prim_arr).astype(int)
        # Since oof_preds == 1 and y_primary == 1, y_secondary is all 1s (labeled as 100% successes).
        assert 1 not in clf.secondary_model_.classes_, (
            "Meta-labeling timeout corruption: timeouts (label 1) were labeled as positive trade successes (y_secondary = 1)"
        )


# =====================================================================
# Phase II Theoretical Domain Pillars Invariants
# =====================================================================
from backtesting import Backtest
from skfolio import RatioMeasure
from skfolio.metrics import make_scorer
from skfolio.model_selection import WalkForward
from skfolio.optimization import MeanRisk
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

from pyquantflow.diagnostics.events import plot_cusum_events
from pyquantflow.model.feature_evaluation import FeatureClusterer, ImportanceEvaluator
from pyquantflow.portfolio.strategylab import StrategyLab
from pyquantflow.strategies.example_strategy import SmaCross
try:
    from tests.strategies import event_horizon_series, multi_asset_panel, ohlcv_series
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from strategies import event_horizon_series, multi_asset_panel, ohlcv_series



class TestPhase2Pillar1AutoregressiveLagAlignmentAndCrossSectionalRanks:
    """
    Mathematical and econometric invariants for native unit-root lag alignments
    and cross-sectional rank tie neutrality.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        lags=st.sampled_from([0, 1]),
        drift=st.floats(min_value=-0.02, max_value=0.02),
        vol=st.floats(min_value=0.01, max_value=0.05),
    )
    def test_phase2_invariant_adf_exact_temporal_lag_alignment(
        self, lags, drift, vol
    ):
        """
        Exact Temporal Alignment Invariant: In native Augmented Dickey-Fuller regressions:
            \\Delta y_t = \\alpha + \\beta y_{t-1} + \\sum_{i=1}^p \\gamma_i \\Delta y_{t-i} + \\varepsilon_t
        for every row t of the response vector \\Delta y_t = y_t - y_{t-1}, the level regressor
        must be strictly y_{t-1} (not y_{t-2}) and the i-th lagged difference must be \\Delta y_{t-i}.
        The native t-statistic must match exact analytical OLS across lag orders p >= 0.
        """
        from pyquantflow.data.features.fractional_differentiation import _adf_test_stat

        rng = np.random.default_rng(42)
        n = 50
        increments = rng.normal(loc=drift, scale=vol, size=n)
        y = 100.0 * np.exp(np.cumsum(increments))
        series = pd.Series(y)

        # Analytical OLS solution for general lags p >= 0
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

        native_t_stat = _adf_test_stat(series, lags=lags)
        assert not np.isnan(native_t_stat), (
            f"ADF test failed or raised rank failure for lags={lags}"
        )
        np.testing.assert_allclose(
            native_t_stat,
            t_stat_analytic,
            atol=1e-4,
            err_msg=(
                f"ADF lag alignment violation: native t={native_t_stat:.4f} differs from analytical "
                f"t={t_stat_analytic:.4f} due to off-by-one level lag slicing (y_{{t-2}} instead of y_{{t-1}})"
            ),
        )

    @settings(max_examples=15, deadline=None)
    @given(
        length=st.sampled_from([400, 500]),
        price=st.floats(min_value=20.0, max_value=150.0),
    )
    def test_phase2_invariant_cross_sectional_rank_conservation_and_tie_neutrality(
        self, length, price
    ):
        """
        Tie-Aware Cross-Sectional Rank Invariant: Cross-sectional Spearman rank correlation
        across multi-scale indicator ribbons must handle tied values (e.g., flat price regimes
        or zero-dispersion initialization bars) via average rank assignment, satisfying the
        rank-sum conservation law sum_{i=1}^M R_{i,t} = M(M+1)/2 and yielding rho_t = 0
        under zero cross-sectional dispersion.
        """
        from pyquantflow.data.features.indicator import EMA_RIBBON

        arr = np.full(length, price, dtype=np.float64)
        outputs = EMA_RIBBON(arr, arr, arr, arr)
        # outputs: [sigma_RS] (1) + d_tilde (9) + [W_tilde] (1) + [sigma_x, skew_x, kurt_x, rho_t] (4) + delta_d_tilde (9)
        # index 14 is rho_t
        rho_t = outputs[14]
        valid_rho = rho_t[~np.isnan(rho_t)]
        assert len(valid_rho) > 0, "No valid rho_t values computed."
        assert np.all(valid_rho == 0.0), (
            f"Zero-dispersion tie violation: EMA ribbon computed rho_t={valid_rho[0]} on completely "
            f"flatline series (expected 0.0 under tie neutrality, but got -1.0 due to unranked tie handling)"
        )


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
        # Boundary non-collapse invariant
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
        # Instantaneous single-bar event resolutions: t1 == t0
        t1 = pd.Series(event_dates.values, index=event_dates)

        weights = get_sample_weights(t1, bar_index=dates)
        assert np.all(weights.values > 0.0), (
            f"Instantaneous event degeneracy: single-bar events (t1 == t0) collapsed to zero weight: "
            f"{weights.values}"
        )


class TestPhase2Pillar3TwoSidedMemoryScreeningAndWeightedEvaluation:
    """
    Mathematical and machine learning invariants for two-sided memory filtering,
    sample-weighted importance scoring, and longitudinal entity preservation.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([80, 100]),
        memory_threshold=st.sampled_from([0.05, 0.10]),
    )
    def test_phase2_invariant_gate1_two_sided_memory_screening(
        self, n_samples, memory_threshold
    ):
        """
        Two-Sided Memory Screening Invariant:
        Stationary features can display either positive momentum (ACF1 > 0) or strong
        mean-reverting memory (ACF1 < 0). Gate 1 memory pruning in FeatureEvaluator must
        evaluate autocorrelation magnitude (|ACF1| > tau) while strictly pruning
        zero-variance/undefined-ACF features. Strongly mean-reverting features must survive.
        """
        dates = pd.date_range("2023-01-01", periods=n_samples, freq="1D")
        rng = np.random.default_rng(42)

        # Strongly mean-reverting stationary series (ACF1 ≈ -0.7)
        feat_mean_reverting = np.zeros(n_samples)
        for t in range(1, n_samples):
            feat_mean_reverting[t] = -0.7 * feat_mean_reverting[t - 1] + rng.normal(
                0, 1
            )

        # Stationary momentum series (ACF1 ≈ +0.7)
        feat_momentum = np.zeros(n_samples)
        for t in range(1, n_samples):
            feat_momentum[t] = 0.7 * feat_momentum[t - 1] + rng.normal(0, 1)

        df = pd.DataFrame(
            {
                "mean_reverting": feat_mean_reverting,
                "momentum": feat_momentum,
                "constant_zero_info": [42.0] * n_samples,
                "target": rng.integers(0, 2, size=n_samples),
            },
            index=dates,
        )

        evaluator = FeatureEvaluator(
            features=["mean_reverting", "momentum", "constant_zero_info"],
            target_col="target",
            memory_threshold=memory_threshold,
        )
        evaluator.fit_transform_features(df)

        assert "mean_reverting" in evaluator.features, (
            f"One-sided memory screening violation: strongly mean-reverting feature with ACF1 < 0 was "
            f"pruned by Gate 1 because the filter only evaluated ACF1 > {memory_threshold:.2f} rather than |ACF1| > tau."
        )
        assert "constant_zero_info" not in evaluator.features, (
            "Gate 1 failed to prune constant feature with undefined autocorrelation."
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([40, 60]),
    )
    def test_phase2_invariant_importance_evaluator_validation_sample_weighting(
        self, n_samples
    ):
        """
        Entity-Preserving and Sample-Weighted Validation Scoring Invariant:
        During Clustered MDA and SFI, validation scoring metrics must incorporate
        validation sample_weight (matching the training objective), rather than scoring
        validation folds with unweighted metrics.
        """
        received_sample_weights = []

        def tracking_metric(y_true, y_pred, sample_weight=None):
            received_sample_weights.append(sample_weight is not None)
            return float(accuracy_score(y_true, y_pred, sample_weight=sample_weight))

        dates = pd.date_range("2023-01-01", periods=n_samples, freq="1D")
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "feat1": rng.normal(size=n_samples),
                "target": rng.integers(0, 2, size=n_samples),
                "weight": rng.uniform(0.5, 2.0, size=n_samples),
            },
            index=dates,
        )

        evaluator = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=KFold(n_splits=2),
            target_col="target",
            weight_col="weight",
            t1_col=None,
        )
        evaluator.evaluate_importance(
            df,
            DummyClassifier(strategy="prior"),
            features=["feat1"],
            needs_proba=False,
            metric=tracking_metric,
        )

        assert any(received_sample_weights), (
            "Validation weighting violation: ImportanceEvaluator failed to pass validation "
            "sample_weight to the scoring metric during SFI and MDA evaluation."
        )


class TestPhase2Pillar4WalkForwardExecutionSemanticsAndCalendarScaling:
    """
    Mathematical and operational invariants for walk-forward parameter isolation,
    clean position-closing execution semantics, and calendar time-base consistency.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_bars=st.sampled_from([70, 90]),
    )
    def test_phase2_invariant_walk_forward_hyperparameter_isolation(
        self, n_bars
    ):
        """
        Walk-Forward Hyperparameter Isolation Invariant:
        Portfolio hyperparameter searches (StrategyLab) must not pass an estimator
        refitted on the entire dataset (refit=True over all t in [0, T]) into
        out-of-sample walk-forward or combinatorial evaluation routines. Estimators
        stored in best_estimators must not contain full-sample learned parameters.
        """
        dates = pd.date_range("2020-01-01", periods=n_bars, freq="B")
        rng = np.random.default_rng(42)
        returns = pd.DataFrame(
            {
                "A": rng.normal(0.001, 0.01, size=n_bars),
                "B": rng.normal(0.0005, 0.01, size=n_bars),
            },
            index=dates,
        )

        lab = StrategyLab(
            returns=returns,
            strategy_dict={
                "MR": {
                    "estimator": MeanRisk(),
                    "grid": {"risk_aversion": [1.0, 2.0]},
                }
            },
            cv=WalkForward(train_size=40, test_size=10),
        )
        lab.search_strategy_hyperparameters(
            scoring=make_scorer(RatioMeasure.ANNUALIZED_SHARPE_RATIO)
        )
        best_est = lab.best_estimators["MR"]

        assert not hasattr(best_est, "weights_"), (
            "Lookahead leak: StrategyLab refitted the best estimator on the entire dataset "
            "(refit=True across [0, T]), embedding full-sample learned parameters into best_estimators."
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_up=st.integers(min_value=30, max_value=45),
        n_down=st.integers(min_value=30, max_value=45),
    )
    def test_phase2_invariant_sma_cross_position_closing_semantics(
        self, n_up, n_down
    ):
        """
        Position Closing vs. Order Reversal Semantics Invariant:
        Backtesting strategies (SmaCross) must distinguish between closing an existing
        long position (self.position.close()) and issuing an unhedged short order (self.sell()).
        Upon a bearish crossover, exposure must cleanly flatten rather than issuing an order
        that fails margin checks and traps open positions until backtest completion.
        """
        prices = (
            list(np.linspace(150.0, 100.0, 25))
            + list(np.linspace(100.0, 180.0, n_up))
            + list(np.linspace(180.0, 90.0, n_down))
        )
        total_bars = len(prices)
        dates = pd.date_range("2023-01-01", periods=total_bars, freq="1D")
        df = pd.DataFrame(
            {
                "Open": prices,
                "High": [p + 1.0 for p in prices],
                "Low": [p - 1.0 for p in prices],
                "Close": prices,
                "Volume": 1000,
            },
            index=dates,
        )

        bt = Backtest(df, SmaCross, cash=10000, finalize_trades=True)
        stats = bt.run()
        trades = stats._trades

        assert len(trades) > 0, "No trades were generated."
        # The first trade must exit on the bearish crossover well before the final simulation bar
        first_exit = trades.iloc[0]["ExitBar"]
        assert first_exit < total_bars - 1, (
            f"Execution semantics flaw: SmaCross called self.sell() instead of self.position.close(), "
            f"causing order rejection due to insufficient margin and leaving the position open until "
            f"the final bar ({first_exit} == {total_bars - 1})."
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_events=st.integers(min_value=5, max_value=15),
    )
    def test_phase2_invariant_event_density_calendar_vs_trading_day_scaling(
        self, n_events
    ):
        """
        Calendar vs. Trading Day Annualization Consistency Invariant:
        Diagnostic event density metrics (plot_cusum_events) must use consistent time bases
        when converting timestamp deltas (calendar days vs. trading bars) into annualized rates.
        A timedelta measured in calendar days must not be divided by 252 (trading days).
        """
        total_days = 365
        dates = pd.date_range("2023-01-01", periods=total_days, freq="1D")
        df = pd.DataFrame(
            {"Close": np.linspace(100.0, 120.0, total_days)}, index=dates
        )

        step = max(1, total_days // n_events)
        events = dates[::step][:n_events]

        res = plot_cusum_events(df, events=events)
        reported_density = res.metadata["event_density"]

        # Expected density over calendar days: n_events / (calendar_days / 365.25)
        calendar_years = (dates[-1] - dates[0]).days / 365.25
        expected_density = len(events) / calendar_years

        assert abs(reported_density - expected_density) < 1.0, (
            f"Time-base scaling inconsistency: plot_cusum_events reported density {reported_density:.2f} "
            f"instead of {expected_density:.2f} due to dividing calendar day differences by 252."
        )
