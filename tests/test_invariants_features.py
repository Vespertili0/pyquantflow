"""
Domain Invariant Tests: Time-Series Econometrics, Features, Kernels & Feature Evaluation.

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

from pyquantflow.data.features.fractional_differentiation import _adf_test_stat
from pyquantflow.data.features.indicator import EMA_RIBBON
from pyquantflow.data.features.microstructure import CORWIN_SCHULTZ
from pyquantflow.data.features.sadf import get_sadf_jax
from pyquantflow.data.sk_transformers import (
    FractionalDiffTransformer,
    GSADFTransformer,
    TrendScanningTransformer,
)
from pyquantflow.model.feature_evaluation import (
    FeatureClusterer,
    FeatureEvaluator,
    ImportanceEvaluator,
)

pytestmark = pytest.mark.offline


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

        assert evaluator.features == ["informative", "constant_zero_info"], (
            "FeatureEvaluator mutated input features list in-place"
        )
        assert "constant_zero_info" not in evaluator.selected_features_, (
            "Gate 1 failed to prune zero-information constant feature with undefined autocorrelation"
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
            alpha = (np.sqrt(2.0 * two_day_sum) - np.sqrt(two_day_sum)) / k - np.sqrt(
                gamma_raw / k
            )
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
    def test_phase2_invariant_adf_exact_temporal_lag_alignment(self, lags, drift, vol):
        """
        Exact Temporal Alignment Invariant: In native Augmented Dickey-Fuller regressions:
            \\Delta y_t = \\alpha + \\beta y_{t-1} + \\sum_{i=1}^p \\gamma_i \\Delta y_{t-i} + \\varepsilon_t
        for every row t of the response vector \\Delta y_t = y_t - y_{t-1}, the level regressor
        must be strictly y_{t-1} (not y_{t-2}) and the i-th lagged difference must be \\Delta y_{t-i}.
        The native t-statistic must match exact analytical OLS across lag orders p >= 0.
        """
        rng = np.random.default_rng(42)
        n = 50
        increments = rng.normal(loc=drift, scale=vol, size=n)
        y = 100.0 * np.exp(np.cumsum(increments))
        series = pd.Series(y)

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
        or zero-dispersion initialisation bars) via average rank assignment, satisfying the
        rank-sum conservation law sum_{i=1}^M R_{i,t} = M(M+1)/2 and yielding rho_t = 0
        under zero cross-sectional dispersion.
        """
        arr = np.full(length, price, dtype=np.float64)
        outputs = EMA_RIBBON(arr, arr, arr, arr)
        rho_t = outputs[14]
        valid_rho = rho_t[~np.isnan(rho_t)]
        assert len(valid_rho) > 0, "No valid rho_t values computed."
        assert np.all(valid_rho == 0.0), (
            f"Zero-dispersion tie violation: EMA ribbon computed rho_t={valid_rho[0]} on completely "
            f"flatline series (expected 0.0 under tie neutrality, but got -1.0 due to unranked tie handling)"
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

        feat_mean_reverting = np.zeros(n_samples)
        for t in range(1, n_samples):
            feat_mean_reverting[t] = -0.7 * feat_mean_reverting[t - 1] + rng.normal(
                0, 1
            )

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

        assert evaluator.features == [
            "mean_reverting",
            "momentum",
            "constant_zero_info",
        ], "FeatureEvaluator mutated input features list in-place"
        assert "mean_reverting" in evaluator.selected_features_, (
            f"One-sided memory screening violation: strongly mean-reverting feature with ACF1 < 0 was "
            f"pruned by Gate 1 because the filter only evaluated ACF1 > {memory_threshold:.2f} rather than |ACF1| > tau."
        )
        assert "constant_zero_info" not in evaluator.selected_features_, (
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
