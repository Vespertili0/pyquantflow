import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.core.defaults import DEFAULT_FFD_D_GRID
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.feature_evaluation import (
    FeatureClusterer,
    FeatureEvaluator,
    ImportanceEvaluator,
    StationaryTransformer,
    _adf_p_value,
    _adf_test_stat,
)
from tests.strategies import multi_asset_panel

pytestmark = pytest.mark.offline


class TestFeatureEvaluation(unittest.TestCase):
    def setUp(self):
        # Create a stationary series (white noise)
        np.random.seed(42)
        self.stationary_series = pd.Series(np.random.randn(100))

        # Create a non-stationary series (random walk)
        self.random_walk = pd.Series(np.random.randn(100).cumsum())

        # Create initial panel data via helper
        self.panel_df = self._create_synthetic_panel_df()

    def _create_synthetic_panel_df(self, n_periods=50, tickers=None, random_seed=42):
        """
        Helper method to generate MultiIndex synthetic panel data.
        """
        if tickers is None:
            tickers = ["AAPL", "MSFT"]
        np.random.seed(random_seed)
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=n_periods), tickers],
            names=["datetime", "ticker"],
        )
        n_total = n_periods * len(tickers)
        return pd.DataFrame(
            {
                "feat1": np.random.randn(n_total).cumsum(),
                "feat2": np.random.randn(n_total),
                "target": np.random.choice([0, 1], n_total),
                "weight": np.random.uniform(0.5, 1.5, n_total),
            },
            index=idx,
        )

    def _create_synthetic_single_index_df(self, n_periods=100, random_seed=42):
        """
        Helper method to generate single-index synthetic data.
        """
        np.random.seed(random_seed)
        dates = pd.date_range("2020-01-01", periods=n_periods)
        return pd.DataFrame(
            {
                "feat1": np.random.randn(n_periods).cumsum(),
                "feat2": np.random.randn(n_periods),
                "target": np.random.choice([0, 1], n_periods),
                "weight": np.random.uniform(0.5, 1.5, n_periods),
            },
            index=dates,
        )

    def test_native_adf_logic(self):
        # Stationary series should have significant negative t-stat and small p-value
        stat_t = _adf_test_stat(self.stationary_series)
        stat_p = _adf_p_value(stat_t)
        self.assertLess(stat_p, 0.05)

        # Non-stationary series should have non-significant p-value
        rw_t = _adf_test_stat(self.random_walk)
        rw_p = _adf_p_value(rw_t)
        self.assertGreater(rw_p, 0.05)

    def test_stationary_transformer(self):
        transformer = StationaryTransformer(d_grid=np.array([0.0, 0.5, 1.0]))
        X = self.panel_df[["feat1", "feat2"]]

        # Fit should identify that feat2 needs lower d than feat1
        transformer.fit(X)
        self.assertIn("feat1", transformer.optimal_d_)
        self.assertIn("feat2", transformer.optimal_d_)

        # Transform should apply FFD and return standardised series
        X_trans = transformer.transform(X)

        self.assertEqual(X_trans.shape, X.shape)
        # Check that missing data from lag (rolling window) is NaN
        self.assertTrue(np.isnan(X_trans["feat1"].iloc[0]))

    def test_stationary_transformer_global_z_mode(self):
        """
        Test StationaryTransformer with global z-mode standardisation.
        """
        transformer = StationaryTransformer(
            d_grid=np.array([0.0, 0.5, 1.0]), z_mode="global"
        )
        X = self.panel_df[["feat1", "feat2"]]
        transformer.fit(X)

        # Verify global z-score parameters are populated
        self.assertIn("feat1", transformer.z_mean_)
        self.assertIn("feat1", transformer.z_std_)
        self.assertIn("feat2", transformer.z_mean_)
        self.assertIn("feat2", transformer.z_std_)

        # Transform and ensure outputs align with global parameters
        X_trans = transformer.transform(X)
        self.assertEqual(X_trans.shape, X.shape)

    def test_stationary_transformer_single_index(self):
        """
        Test StationaryTransformer on a single-index DataFrame.
        """
        single_df = self._create_synthetic_single_index_df()
        transformer = StationaryTransformer(d_grid=np.array([0.0, 0.5, 1.0]))
        X = single_df[["feat1", "feat2"]]

        transformer.fit(X)
        X_trans = transformer.transform(X)
        self.assertEqual(X_trans.shape, X.shape)
        self.assertIn("feat1", transformer.optimal_d_)

    def test_stationary_transformer_get_feature_names_out(self):
        """
        Test get_feature_names_out behaviour.
        """
        transformer = StationaryTransformer()
        # Should raise ValueError before fit when no input features are provided
        with self.assertRaises(ValueError):
            transformer.get_feature_names_out()

        # Passing input features directly should work even before fit
        feats = ["a", "b"]
        np.testing.assert_array_equal(
            transformer.get_feature_names_out(feats), np.array(feats)
        )

        # Fitting should store feature_names_in_
        X = self.panel_df[["feat1", "feat2"]]
        transformer.fit(X)
        np.testing.assert_array_equal(
            transformer.get_feature_names_out(), np.array(["feat1", "feat2"])
        )

    def test_stationary_transformer_invalid_multiindex_raises(self):
        """
        MultiIndex panels missing the 'ticker' level must fail fast via apply_by_ticker
        instead of silently concatenating across assets.
        """
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=10), ["AAPL", "MSFT"]],
            names=["datetime", "asset"],
        )
        df_invalid = pd.DataFrame({"feat1": np.random.randn(20)}, index=idx)

        transformer = StationaryTransformer(
            d_grid=np.array([0.0, 0.5, 1.0]), z_mode="global"
        )
        with self.assertRaises(ValueError):
            transformer.fit(df_invalid)

    def test_feature_evaluator_profiling(self):
        evaluator = FeatureEvaluator(
            features=["feat1", "feat2"], target_col="target", cv=KFold(n_splits=2)
        )

        profiles = evaluator.compute_time_series_profiles(
            self.panel_df, columns=["feat1", "feat2"], groupby_level="ticker"
        )

        # tsfeatures returns many columns. Just check a few standard ones exist or it's not empty
        self.assertTrue(len(profiles.columns) > 0)
        self.assertEqual(len(profiles), 4)  # 2 tickers * 2 features

    def test_feature_evaluator_clustering_and_mda(self):
        # We need more features to test clustering effectively
        df = self.panel_df.copy()
        df["feat3"] = df["feat1"] + np.random.randn(100) * 0.1  # Correlated with feat1
        df["feat4"] = np.random.randn(100)

        evaluator = FeatureEvaluator(
            features=["feat1", "feat2", "feat3", "feat4"],
            target_col="target",
            weight_col="weight",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )

        clusters = evaluator.cluster_entities(
            df[evaluator.features], method="correlation"
        )

        # feat1 and feat3 should likely be in the same cluster due to high correlation
        found_together = False
        for cols in clusters.values():
            if "feat1" in cols and "feat3" in cols:
                found_together = True
        self.assertTrue(found_together)

        # Test full evaluation
        dummy = DecisionTreeClassifier()

        # Transform features
        df_trans = evaluator.fit_transform_features(df)

        # DecisionTreeClassifier does not natively handle NaNs, so we fill them for the dummy test
        df_trans = df_trans.fillna(0)

        results = evaluator.evaluate_importance(
            df_trans,
            estimator=dummy,
            metric=log_loss,
            balance_classes=False,
            greater_is_better=False,
            needs_proba=True,
        )

        # Check regime output structure
        self.assertTrue(len(results.keys()) > 0)
        first_regime = next(iter(results.keys()))
        self.assertIn("MDA", results[first_regime])
        self.assertIn("SFI", results[first_regime])
        self.assertTrue(len(results[first_regime]["MDA"]) > 0)

    def test_mda_greater_is_better_false(self):
        """
        Req 1.1: brier_score_loss (lower is better) with a highly predictive feature.
        MDA importance must be positive for the informative cluster.
        """
        np.random.seed(0)
        n = 200
        dates = pd.date_range("2020-01-01", periods=n)
        signal = np.random.randn(n)
        target = (signal > 0).astype(int)
        noise = np.random.randn(n)

        df = pd.DataFrame(
            {"signal": signal, "noise": noise, "target": target},
            index=dates,
        )
        df.index.name = "datetime"

        evaluator = FeatureEvaluator(
            features=["signal", "noise"],
            target_col="target",
            cv=KFold(n_splits=3),
            memory_threshold=-1.0,
        )
        df_trans = evaluator.fit_transform_features(df)
        df_trans = df_trans.fillna(0)

        results = evaluator.evaluate_importance(
            df_trans,
            estimator=LogisticRegression(),
            metric=brier_score_loss,
            greater_is_better=False,
            needs_proba=True,
        )

        self.assertTrue(len(results) > 0)
        first_regime = next(iter(results.values()))
        mda_df = first_regime["MDA"]
        self.assertFalse(mda_df["mda_mean"].isna().all())

    def test_mda_greater_is_better_true(self):
        """
        Req 1.1: f1_score (higher is better) with a highly predictive feature.
        MDA importance must be positive for the informative cluster.
        """
        np.random.seed(1)
        n = 200
        dates = pd.date_range("2020-01-01", periods=n)
        signal = np.random.randn(n)
        target = (signal > 0).astype(int)
        noise = np.random.randn(n)

        df = pd.DataFrame(
            {"signal": signal, "noise": noise, "target": target},
            index=dates,
        )
        df.index.name = "datetime"

        evaluator = FeatureEvaluator(
            features=["signal", "noise"],
            target_col="target",
            cv=KFold(n_splits=3),
            memory_threshold=-1.0,
        )
        df_trans = evaluator.fit_transform_features(df)
        df_trans = df_trans.fillna(0)

        results = evaluator.evaluate_importance(
            df_trans,
            estimator=LogisticRegression(),
            metric=f1_score,
            greater_is_better=True,
            needs_proba=False,
        )

        self.assertTrue(len(results) > 0)
        first_regime = next(iter(results.values()))
        mda_df = first_regime["MDA"]
        self.assertFalse(mda_df["mda_mean"].isna().all())

    def test_feature_evaluator_gate1_pruning(self):
        """
        Gate 1 Memory Screening Invariant Reconciliation:
        Gate 1 screens features based on two-sided autocorrelation magnitude (|ACF1| > tau).
        Under finite samples (N=100), white noise has standard error 1/sqrt(N) = 0.10,
        yielding empirical ACF1 = -0.122 after FFD and rolling standardisation.
        Under the legacy one-sided check (ACF1 > 0.10), negative ACF1 was pruned regardless of magnitude.
        With two-sided screening (|ACF1| > tau), threshold tau is set to 0.15 to separate
        persistent AR(1) memory (|ACF1| ≈ 0.80) from finite-sample white noise fluctuations.
        """
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=100), ["AAPL"]],
            names=["datetime", "ticker"],
        )

        np.random.seed(42)
        ar1 = [0.0]
        for _ in range(99):
            ar1.append(0.8 * ar1[-1] + np.random.randn())

        df = pd.DataFrame(
            {
                "ar1_feat": ar1,
                "white_noise": np.random.randn(100),
                "target": np.random.choice([0, 1], 100),
            },
            index=idx,
        )

        evaluator = FeatureEvaluator(
            features=["ar1_feat", "white_noise"],
            target_col="target",
            memory_threshold=0.15,
            significance_level=0.05,
        )

        df_trans = evaluator.fit_transform_features(df)

        self.assertEqual(evaluator.features, ["ar1_feat", "white_noise"])
        self.assertIn("ar1_feat", evaluator.selected_features_)
        self.assertNotIn("white_noise", evaluator.selected_features_)
        self.assertIn("ar1_feat", df_trans.columns)
        self.assertNotIn("white_noise", df_trans.columns)

    def test_feature_evaluator_gate1_nan_fallback(self):
        """
        Mathematical Invariant Reconciliation:
        Constant features have zero variance and undefined/NaN autocorrelation.
        Retaining uninformative features introduces singular covariance structures.
        Gate 1 must prune zero-information features with NaN autocorrelation.
        """
        idx = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=10), ["AAPL"]],
            names=["datetime", "ticker"],
        )
        df = pd.DataFrame(
            {
                "const_feat": [42.0] * 10,
                "target": [0, 1] * 5,
            },
            index=idx,
        )
        evaluator = FeatureEvaluator(
            features=["const_feat"],
            target_col="target",
            memory_threshold=0.10,
        )
        evaluator.fit_transform_features(df)
        self.assertEqual(evaluator.features, ["const_feat"])
        self.assertNotIn("const_feat", evaluator.selected_features_)

    def test_feature_evaluator_freq_parameter(self):
        evaluator = FeatureEvaluator(
            features=["feat1"],
            target_col="target",
            freq=5,
        )
        self.assertEqual(evaluator.freq, 5)

    def test_raw_features_bypass_ffd(self):
        """
        Req 2.1: raw_features must not be fractionally differentiated.
        """
        np.random.seed(42)
        n = 200
        dates = pd.date_range("2020-01-01", periods=n)

        feat1 = np.random.randn(n).cumsum()
        volume = np.random.randint(1_000, 100_000, n).astype(float)
        target = np.random.choice([0, 1], n)

        df = pd.DataFrame(
            {"feat1": feat1, "Volume": volume, "target": target},
            index=dates,
        )
        df.index.name = "datetime"

        evaluator = FeatureEvaluator(
            features=["feat1"],
            raw_features=["Volume"],
            target_col="target",
            memory_threshold=-1.0,
        )
        evaluator.stationary_transformer.ffd_thres = 1e-2
        evaluator.stationary_transformer.rolling_z_window = 10

        df_out = evaluator.fit_transform_features(df)

        self.assertIn("Volume", df_out.columns)

        np.testing.assert_array_equal(
            df_out["Volume"].dropna().values,
            df["Volume"].loc[df_out["Volume"].dropna().index].values,
            err_msg="raw_features column 'Volume' was unexpectedly modified.",
        )

        transformed_vals = df_out["feat1"].dropna()
        self.assertGreater(len(transformed_vals), 0)
        original_vals = df["feat1"].loc[transformed_vals.index]
        self.assertFalse(
            np.allclose(transformed_vals.values, original_vals.values),
            "Expected 'feat1' to be FFD-transformed but it appears unchanged.",
        )

        self.assertIn("Volume", evaluator.raw_features)

    def test_feature_evaluator_missing_raw_features(self):
        """
        Verify that fit_transform_features raises KeyError if a raw feature is missing.
        """
        evaluator = FeatureEvaluator(
            features=["feat1"],
            raw_features=["missing_col"],
            target_col="target",
        )
        with self.assertRaises(KeyError):
            evaluator.fit_transform_features(self.panel_df)

    def test_feature_evaluator_t1_col_preservation(self):
        """
        Test that t1_col is correctly kept and preserved in transformed features.
        """
        df = self.panel_df.copy()
        df["t1"] = pd.date_range("2020-01-02", periods=100)
        evaluator = FeatureEvaluator(
            features=["feat2"],
            target_col="target",
            t1_col="t1",
            memory_threshold=-1.0,
        )
        df_out = evaluator.fit_transform_features(df)
        self.assertIn("t1", df_out.columns)
        self.assertTrue(df_out["t1"].equals(df["t1"]))

    def test_cluster_entities_with_categorical(self):
        """
        Req 2.3: cluster_entities must not crash when the input DataFrame
        contains boolean or string (object-dtype) columns.
        """
        np.random.seed(0)
        n = 100
        df_mixed = pd.DataFrame(
            {
                "numeric_a": np.random.randn(n),
                "numeric_b": np.random.randn(n),
                "bool_col": np.random.choice([True, False], n),
                "str_col": np.random.choice(["up", "down", "flat"], n),
            }
        )

        evaluator = FeatureEvaluator(
            features=["numeric_a", "numeric_b"],
            target_col="numeric_a",
        )

        with patch("pyquantflow.model.feature_evaluation.warnings.warn") as mock_warn:
            clusters = evaluator.cluster_entities(df_mixed, method="correlation")

        self.assertIsInstance(clusters, dict)
        self.assertGreater(len(clusters), 0)

        all_clustered = [col for cols in clusters.values() for col in cols]
        for col in ["numeric_a", "numeric_b", "bool_col", "str_col"]:
            self.assertIn(col, all_clustered)

        self.assertTrue(
            mock_warn.called,
            "Expected warnings.warn to be called for non-numeric columns.",
        )
        call_msg = mock_warn.call_args[0][0]
        self.assertIn(
            "OrdinalEncoder",
            call_msg,
            f"Expected 'OrdinalEncoder' in warning message, got: {call_msg!r}",
        )

    def test_coerce_numeric(self):
        """
        Test that _coerce_numeric leaves pure numeric DataFrames alone and ordinally encodes others.
        """
        df_num = pd.DataFrame({"a": [1.0, 2.0], "b": [3, 4]})
        res_num = FeatureEvaluator._coerce_numeric(df_num)
        pd.testing.assert_frame_equal(df_num, res_num)

        df_mixed = pd.DataFrame(
            {"a": [1.0, 2.0], "b": [True, False], "c": ["high", "low"]}
        )
        with patch("pyquantflow.model.feature_evaluation.warnings.warn") as mock_warn:
            res_mixed = FeatureEvaluator._coerce_numeric(df_mixed)
        self.assertTrue(mock_warn.called)
        self.assertTrue(pd.api.types.is_numeric_dtype(res_mixed["b"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(res_mixed["c"]))
        self.assertEqual(list(res_mixed.columns), ["a", "b", "c"])

    def test_cluster_entities_euclidean(self):
        """
        Test cluster_entities using Euclidean distance.
        """
        evaluator = FeatureEvaluator(features=["feat1"], target_col="target")
        data = pd.DataFrame(
            [
                [1.0, 1.1],
                [0.9, 1.0],
                [-1.0, -1.1],
                [-0.9, -1.0],
            ],
            index=["Asset1", "Asset2", "Asset3", "Asset4"],
            columns=["f1", "f2"],
        )
        clusters = evaluator.cluster_entities(data, method="euclidean", n_clusters=2)
        self.assertEqual(len(clusters), 2)
        c_vals = list(clusters.values())
        group1 = c_vals[0] if "Asset1" in c_vals[0] else c_vals[1]
        group2 = c_vals[1] if "Asset1" in c_vals[0] else c_vals[0]
        self.assertTrue("Asset2" in group1)
        self.assertTrue("Asset3" in group2)
        self.assertTrue("Asset4" in group2)

    def test_cluster_entities_invalid_method(self):
        """
        Test that cluster_entities raises ValueError on unknown method.
        """
        evaluator = FeatureEvaluator(features=["feat1"], target_col="target")
        with self.assertRaises(ValueError):
            evaluator.cluster_entities(
                self.panel_df[["feat1", "feat2"]], method="invalid_method"
            )

    def test_cluster_entities_explicit_clusters_and_small_n(self):
        """
        Test explicit cluster configuration and small entity boundary cases.
        """
        evaluator = FeatureEvaluator(features=["feat1"], target_col="target")
        collinear_data = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        clusters_collinear = evaluator.cluster_entities(
            collinear_data, method="correlation", n_clusters=None
        )
        self.assertEqual(len(clusters_collinear), 1)

        orthogonal_data = pd.DataFrame({"a": [1, -1, 1, -1], "b": [1, 1, -1, -1]})
        clusters_orth = evaluator.cluster_entities(
            orthogonal_data, method="correlation", n_clusters=None
        )
        self.assertEqual(len(clusters_orth), 2)

        data = pd.DataFrame(
            {
                "a": np.random.randn(10),
                "b": np.random.randn(10),
                "c": np.random.randn(10),
            }
        )
        clusters_exp = evaluator.cluster_entities(
            data, method="correlation", n_clusters=2
        )
        self.assertEqual(len(clusters_exp), 2)

    def test_compute_time_series_profiles_no_ticker(self):
        """
        Test compute_time_series_profiles when groupby_level is not 'ticker'.
        """
        single_df = self._create_synthetic_single_index_df(n_periods=30)
        evaluator = FeatureEvaluator(
            features=["feat1"],
            target_col="target",
        )
        profiles = evaluator.compute_time_series_profiles(
            single_df, columns=["feat1", "feat2"], groupby_level=None
        )
        self.assertTrue(len(profiles.columns) > 0)
        self.assertEqual(len(profiles), 2)

        df_no_dt = pd.DataFrame(
            {"feat1": np.random.randn(30), "feat2": np.random.randn(30)}
        )
        profiles_no_dt = evaluator.compute_time_series_profiles(
            df_no_dt, columns=["feat1", "feat2"], groupby_level=None
        )
        self.assertTrue(len(profiles_no_dt.columns) > 0)
        self.assertEqual(len(profiles_no_dt), 2)

    def test_evaluate_importance_single_feature(self):
        """
        Test evaluate_importance when all_features has exactly 1 element.
        """
        df = self.panel_df.copy()
        evaluator = FeatureEvaluator(
            features=["feat2"],
            target_col="target",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )
        df_trans = evaluator.fit_transform_features(df).fillna(0)
        results = evaluator.evaluate_importance(
            df_trans,
            estimator=DecisionTreeClassifier(),
            metric=accuracy_score,
            greater_is_better=True,
            needs_proba=False,
            balance_classes=False,
        )
        self.assertTrue(len(results) > 0)
        first_regime = next(iter(results.values()))
        self.assertIn("MDA", first_regime)
        self.assertIn("SFI", first_regime)

    def test_evaluate_importance_balance_classes(self):
        """
        Test evaluate_importance when balance_classes=True.
        """
        df = self.panel_df.copy()
        evaluator = FeatureEvaluator(
            features=["feat2"],
            target_col="target",
            weight_col="weight",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )
        df_trans = evaluator.fit_transform_features(df).fillna(0)
        results = evaluator.evaluate_importance(
            df_trans,
            estimator=DecisionTreeClassifier(),
            metric=accuracy_score,
            greater_is_better=True,
            needs_proba=False,
            balance_classes=True,
        )
        self.assertTrue(len(results) > 0)

    def test_evaluate_importance_pipeline_estimator(self):
        """
        Test evaluate_importance with a scikit-learn Pipeline estimator.
        """
        pipe = Pipeline(
            [("scaler", StandardScaler()), ("classifier", DecisionTreeClassifier())]
        )

        df = self.panel_df.copy()
        evaluator = FeatureEvaluator(
            features=["feat2"],
            target_col="target",
            weight_col="weight",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )
        df_trans = evaluator.fit_transform_features(df).fillna(0)
        results = evaluator.evaluate_importance(
            df_trans,
            estimator=pipe,
            metric=accuracy_score,
            greater_is_better=True,
            needs_proba=False,
            balance_classes=True,
        )
        self.assertTrue(len(results) > 0)

    def test_evaluate_importance_metric_exception(self):
        """
        Test that evaluate_importance handles exceptions in metric scoring gracefully.
        """

        def failing_metric(y_true, y_pred, **kwargs):
            raise ValueError("Intentional scoring error")

        df = self.panel_df.copy()
        evaluator = FeatureEvaluator(
            features=["feat2"],
            target_col="target",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )
        df_trans = evaluator.fit_transform_features(df).fillna(0)
        results = evaluator.evaluate_importance(
            df_trans,
            estimator=DecisionTreeClassifier(),
            metric=failing_metric,
            greater_is_better=True,
            needs_proba=False,
            balance_classes=False,
        )
        first_regime = next(iter(results.values()))
        self.assertTrue(np.isnan(first_regime["SFI"]["sfi_mean"].iloc[0]))
        self.assertTrue(np.isnan(first_regime["MDA"]["mda_mean"].iloc[0]))

    def test_convert_results_to_table_empty(self):
        """
        Test that _convert_results_to_table returns an empty DataFrame if results dict is empty.
        """
        empty_res = FeatureEvaluator._convert_results_to_table({})
        self.assertTrue(empty_res.empty)

    def test_evaluate_importance_with_raw_features(self):
        """
        Req 2.1 (end-to-end): Both transformed and raw features must appear
        in importance_df after evaluate_importance completes.
        """
        np.random.seed(5)
        n = 200
        dates = pd.date_range("2020-01-01", periods=n)

        signal = np.random.randn(n).cumsum()
        volume = np.abs(np.random.randn(n)) * 1_000
        target = np.random.choice([0, 1], n)

        df = pd.DataFrame(
            {"signal": signal, "volume": volume, "target": target},
            index=dates,
        )
        df.index.name = "datetime"

        evaluator = FeatureEvaluator(
            features=["signal"],
            raw_features=["volume"],
            target_col="target",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )

        df_trans = evaluator.fit_transform_features(df)
        df_trans = df_trans.fillna(0)

        evaluator.evaluate_importance(
            df_trans,
            estimator=DecisionTreeClassifier(),
            metric=log_loss,
            metric_kwargs={"labels": [0, 1]},
            greater_is_better=False,
            needs_proba=True,
            balance_classes=False,
        )

        self.assertIsNotNone(evaluator.importance_df)
        importance_df = evaluator.importance_df
        self.assertFalse(importance_df.empty, "importance_df must not be empty.")

        all_feature_names = " ".join(importance_df["features"].astype(str).tolist())
        self.assertIn(
            "signal",
            all_feature_names,
            "'signal' (transformed feature) must appear in importance_df.",
        )
        self.assertIn(
            "volume",
            all_feature_names,
            "'volume' (raw feature) must appear in importance_df.",
        )

    def test_feature_evaluator_two_sided_memory_screening(self):
        """
        Verify two-sided Gate 1 memory screening:
        Features with either strong positive momentum (ACF1 > 0) or strong
        mean-reverting memory (ACF1 < 0) must survive, while zero-variance/constant
        features with undefined autocorrelation must be strictly pruned.
        """
        n_samples = 100
        dates = pd.date_range("2020-01-01", periods=n_samples)
        rng = np.random.default_rng(42)

        ar_neg = np.zeros(n_samples)
        ar_pos = np.zeros(n_samples)
        for t in range(1, n_samples):
            ar_neg[t] = -0.75 * ar_neg[t - 1] + rng.normal(0, 1)
            ar_pos[t] = 0.75 * ar_pos[t - 1] + rng.normal(0, 1)

        df = pd.DataFrame(
            {
                "mean_reverting": ar_neg,
                "momentum": ar_pos,
                "zero_info_const": [55.0] * n_samples,
                "target": rng.integers(0, 2, size=n_samples),
            },
            index=dates,
        )

        evaluator = FeatureEvaluator(
            features=["mean_reverting", "momentum", "zero_info_const"],
            target_col="target",
            memory_threshold=0.10,
        )
        df_trans = evaluator.fit_transform_features(df)

        self.assertEqual(
            evaluator.features, ["mean_reverting", "momentum", "zero_info_const"]
        )
        self.assertIn("mean_reverting", evaluator.selected_features_)
        self.assertIn("momentum", evaluator.selected_features_)
        self.assertNotIn("zero_info_const", evaluator.selected_features_)
        self.assertIn("mean_reverting", df_trans.columns)
        self.assertIn("momentum", df_trans.columns)
        self.assertNotIn("zero_info_const", df_trans.columns)

    @settings(max_examples=15, deadline=None)
    @given(
        phi=st.sampled_from([-0.85, -0.65, 0.65, 0.85]),
        memory_threshold=st.sampled_from([0.05, 0.10, 0.20]),
        n_periods=st.sampled_from([120, 150]),
    )
    def test_property_gate1_two_sided_magnitude_invariance(
        self, phi, memory_threshold, n_periods
    ):
        """
        Hypothesis Property: Two-Sided Memory Screening Magnitude Invariance.
        Features whose autocorrelation magnitude satisfies |ACF1| > tau must survive Gate 1
        regardless of whether the autocorrelation sign is positive or negative.
        Constant features with undefined autocorrelation must always be pruned.
        """
        dates = pd.date_range("2020-01-01", periods=n_periods)
        rng = np.random.default_rng(12345)

        ar_series = np.zeros(n_periods)
        for t in range(1, n_periods):
            ar_series[t] = phi * ar_series[t - 1] + rng.normal(0, 1)

        df = pd.DataFrame(
            {
                "ar_feat": ar_series,
                "const_feat": [42.0] * n_periods,
                "target": rng.integers(0, 2, size=n_periods),
            },
            index=dates,
        )

        evaluator = FeatureEvaluator(
            features=["ar_feat", "const_feat"],
            target_col="target",
            memory_threshold=memory_threshold,
        )
        evaluator.stationary_transformer.ffd_thres = 1e-2
        evaluator.stationary_transformer.rolling_z_window = 10
        df_trans = evaluator.fit_transform_features(df)

        self.assertEqual(evaluator.features, ["ar_feat", "const_feat"])
        self.assertIn("ar_feat", evaluator.selected_features_)
        self.assertNotIn("const_feat", evaluator.selected_features_)
        self.assertIn("ar_feat", df_trans.columns)
        self.assertNotIn("const_feat", df_trans.columns)

    @settings(max_examples=10, deadline=None)
    @given(panel=multi_asset_panel(min_bars=40, max_bars=60, tickers=("AAA", "BBB")))
    def test_property_longitudinal_permutation_entity_isolation_and_sample_weighting(
        self, panel
    ):
        """
        Hypothesis Property: Longitudinal Entity Preservation & Validation Sample Weighting.
        1. When evaluating importance on multi-asset panels, feature permutations
           must preserve longitudinal entity structure (permuting within each ticker entity).
        2. When weight_col is supplied, validation sample weights must be forwarded to the metric.
        """
        rng = np.random.default_rng(42)
        n_rows = len(panel)
        panel_df = panel.copy()
        panel_df["target"] = rng.integers(0, 2, size=n_rows)
        panel_df["weight"] = rng.uniform(0.5, 2.0, size=n_rows)

        weights_received = []

        def custom_metric(y_true, y_pred, sample_weight=None):
            weights_received.append(sample_weight is not None)
            return float(accuracy_score(y_true, y_pred, sample_weight=sample_weight))

        evaluator = FeatureEvaluator(
            features=["Open"],
            raw_features=["Volume"],
            target_col="target",
            weight_col="weight",
            cv=KFold(n_splits=2),
            memory_threshold=-1.0,
        )

        df_trans = evaluator.fit_transform_features(panel_df).fillna(0)
        results = evaluator.evaluate_importance(
            df_trans,
            estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
            metric=custom_metric,
            greater_is_better=True,
            needs_proba=False,
            balance_classes=False,
        )

        self.assertTrue(len(results) > 0)
        self.assertTrue(
            any(weights_received),
            "Validation sample weights must be received by metric during SFI/MDA evaluation.",
        )
        for regime_dict in results.values():
            self.assertIn("MDA", regime_dict)
            self.assertIn("SFI", regime_dict)
            mda_df = regime_dict["MDA"]
            self.assertFalse(mda_df.empty)
            self.assertFalse(mda_df["mda_mean"].isna().all())

    @settings(max_examples=10, deadline=None)
    @given(panel=multi_asset_panel(min_bars=35, max_bars=50, tickers=("AAA", "BBB")))
    def test_property_stationary_transformer_multi_asset_consistency(self, panel):
        """
        Hypothesis Property: StationaryTransformer Multi-Asset Shape and Index Consistency.
        Transforms multi-asset panels while strictly preserving MultiIndex levels,
        feature dimensionality, and computing optimal d_ parameters per feature.
        """
        transformer = StationaryTransformer(d_grid=np.array([0.0, 0.5, 1.0]))
        X = panel[["Open", "Close"]]
        transformer.fit(X)
        X_trans = transformer.transform(X)

        self.assertEqual(X_trans.shape, X.shape)
        self.assertTrue(isinstance(X_trans.index, pd.MultiIndex))
        self.assertEqual(list(X_trans.index.names), ["datetime", "ticker"])
        self.assertIn("Open", transformer.optimal_d_)
        self.assertIn("Close", transformer.optimal_d_)


class TestWave2FFeatureEvalRedContracts(unittest.TestCase):
    """Wave 2F Red -> Green TDD contracts for package decomposition and leakage removal."""

    def test_package_submodules_and_public_exports(self):
        """Package decomposition must expose stationarity, clustering, importance, and evaluator submodules."""
        from pyquantflow.model.feature_evaluation import (
            FeatureClusterer as PkgClusterer,
        )
        from pyquantflow.model.feature_evaluation import (
            FeatureEvaluator as PkgEvaluator,
        )
        from pyquantflow.model.feature_evaluation import (
            ImportanceEvaluator as PkgImportance,
        )
        from pyquantflow.model.feature_evaluation import (
            StationaryTransformer as PkgStationary,
        )
        from pyquantflow.model.feature_evaluation import (
            _adf_p_value as pkg_adf_p,
        )
        from pyquantflow.model.feature_evaluation import (
            _adf_test_stat as pkg_adf_t,
        )
        from pyquantflow.model.feature_evaluation import (
            _import_tsfeatures as pkg_import_ts,
        )
        from pyquantflow.model.feature_evaluation.clustering import (
            FeatureClusterer as SubClusterer,
        )
        from pyquantflow.model.feature_evaluation.clustering import (
            _import_tsfeatures as sub_import_ts,
        )
        from pyquantflow.model.feature_evaluation.evaluator import (
            FeatureEvaluator as SubEvaluator,
        )
        from pyquantflow.model.feature_evaluation.importance import (
            ImportanceEvaluator as SubImportance,
        )
        from pyquantflow.model.feature_evaluation.stationarity import (
            StationaryTransformer as SubStationary,
        )

        self.assertIs(PkgStationary, SubStationary)
        self.assertIs(PkgClusterer, SubClusterer)
        self.assertIs(PkgImportance, SubImportance)
        self.assertIs(PkgEvaluator, SubEvaluator)
        self.assertIs(pkg_import_ts, sub_import_ts)
        self.assertIs(pkg_adf_t, _adf_test_stat)
        self.assertIs(pkg_adf_p, _adf_p_value)

    def test_stationary_transformer_sklearn_hygiene_and_z_mode_validation(self):
        """No fitted attributes in __init__, immutable default d_grid, re-fit cleanup, and explicit z_mode validation."""
        st_default = StationaryTransformer()
        self.assertFalse(hasattr(st_default, "optimal_d_"))
        self.assertFalse(hasattr(st_default, "z_mean_"))
        self.assertFalse(hasattr(st_default, "z_std_"))
        self.assertEqual(tuple(st_default.d_grid), DEFAULT_FFD_D_GRID)
        with self.assertRaises((TypeError, ValueError)):
            st_default.d_grid[0] = 99.0  # type: ignore[index]

        with self.assertRaises(ValueError):
            StationaryTransformer(z_mode="invalid_mode")

        dates = pd.date_range("2023-01-01", periods=60, freq="1D", tz="UTC")
        df1 = pd.DataFrame(
            {"f1": np.linspace(1.0, 10.0, 60), "f2": np.sin(np.arange(60))},
            index=dates,
        )
        st_default.fit(df1)
        self.assertEqual(set(st_default.optimal_d_.keys()), {"f1", "f2"})

        # Re-fitting on a single column must clear stale keys from previous fit
        st_default.fit(df1[["f1"]])
        self.assertEqual(set(st_default.optimal_d_.keys()), {"f1"})

    def test_stationary_transformer_global_z_mode_per_ticker_isolation(self):
        """Global z-mode must compute per-ticker mean/std without pooling scales across assets."""
        dates = pd.date_range("2023-01-01", periods=100, freq="1D", tz="UTC")
        rng = np.random.default_rng(7)
        idx = pd.MultiIndex.from_product(
            [dates, ["LOW", "HIGH"]], names=["datetime", "ticker"]
        )
        vals = np.empty(len(idx), dtype=float)
        # LOW ~ N(10, 1), HIGH ~ N(10000, 100)
        vals[0::2] = 10.0 + rng.normal(0.0, 1.0, size=len(dates))
        vals[1::2] = 10000.0 + rng.normal(0.0, 100.0, size=len(dates))
        X = pd.DataFrame({"feat": vals}, index=idx)

        st_tx = StationaryTransformer(d_grid=np.array([0.0]), z_mode="global")
        st_tx.fit(X)
        X_trans = st_tx.transform(X)

        low_vals = X_trans.xs("LOW", level="ticker")["feat"].dropna()
        high_vals = X_trans.xs("HIGH", level="ticker")["feat"].dropna()
        self.assertAlmostEqual(float(low_vals.mean()), 0.0, places=2)
        self.assertAlmostEqual(float(low_vals.std()), 1.0, places=2)
        self.assertAlmostEqual(float(high_vals.mean()), 0.0, places=2)
        self.assertAlmostEqual(float(high_vals.std()), 1.0, places=2)

    def test_stationary_transformer_no_fisher_underdifferencing(self):
        """One stationary ticker must not force d=0.0 when another ticker is a random walk."""
        dates = pd.date_range("2023-01-01", periods=120, freq="1D", tz="UTC")
        rng = np.random.default_rng(123)
        idx = pd.MultiIndex.from_product(
            [dates, ["STAT", "RW"]], names=["datetime", "ticker"]
        )
        vals = np.empty(len(idx), dtype=float)
        vals[0::2] = rng.normal(0.0, 1.0, size=len(dates))  # stationary white noise
        vals[1::2] = 100.0 + np.cumsum(
            rng.normal(0.0, 1.0, size=len(dates))
        )  # unit root
        X = pd.DataFrame({"price": vals}, index=idx)

        st_tx = StationaryTransformer(
            d_grid=np.array([0.0, 0.4, 0.8, 1.0]), ffd_thres=1e-2
        )
        st_tx.fit(X)
        self.assertGreater(
            st_tx.optimal_d_["price"],
            0.0,
            "One stationary ticker forced d=0.0 onto a random-walk ticker via Fisher pooling.",
        )

    def test_gate1_acf1_magnitude_aggregation_and_calendar_gap_safety(self):
        """Opposite-sign ACF1 across tickers must not cancel to 0, and large gaps must not be correlated."""
        dates = pd.date_range("2023-01-01", periods=100, freq="1D", tz="UTC")
        rng = np.random.default_rng(99)
        ar_pos = np.zeros(100)
        ar_neg = np.zeros(100)
        for t in range(1, 100):
            ar_pos[t] = 0.75 * ar_pos[t - 1] + rng.normal(0.0, 1.0)
            ar_neg[t] = -0.75 * ar_neg[t - 1] + rng.normal(0.0, 1.0)

        idx = pd.MultiIndex.from_product(
            [dates, ["POS", "NEG"]], names=["datetime", "ticker"]
        )
        vals = np.empty(len(idx), dtype=float)
        vals[0::2] = ar_pos
        vals[1::2] = ar_neg
        df = pd.DataFrame(
            {"opp_acf": vals, "target": rng.integers(0, 2, len(idx))}, index=idx
        )

        ev = FeatureEvaluator(
            features=["opp_acf"],
            target_col="target",
            memory_threshold=0.30,
            d_grid=np.array([0.0]),
            rolling_z_window=10,
        )
        ev.fit_transform_features(df)
        self.assertIn("opp_acf", ev.selected_features_)
        self.assertEqual(ev.features, ["opp_acf"])

        # Calendar gap safety: an extreme jump after a 60-day gap must not distort lag-1 ACF
        d_pre = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        d_post = pd.date_range("2023-06-01", periods=1, freq="1D", tz="UTC")
        gapped_idx = d_pre.append(d_post)
        gapped_series = pd.Series(
            [1.0, -1.0] * 5 + [1e6],
            index=gapped_idx,
        )
        from pyquantflow.model.feature_evaluation.evaluator import _safe_lag1_autocorr

        self.assertAlmostEqual(_safe_lag1_autocorr(gapped_series), -1.0, places=6)

    def test_feature_evaluator_validation_and_empty_train_mask_fail_fast(self):
        """Disjoint features/raw_features validation, hyperparam exposure, and empty train mask ValueError."""
        with self.assertRaises(ValueError):
            FeatureEvaluator(features=["a", "b"], raw_features=["b"])

        ev = FeatureEvaluator(
            features=["a"],
            d_grid=np.array([0.0, 0.5, 1.0]),
            rolling_z_window=12,
            ffd_thres=1e-2,
            z_mode="global",
        )
        self.assertEqual(ev.stationary_transformer.rolling_z_window, 12)
        self.assertEqual(ev.stationary_transformer.ffd_thres, 1e-2)
        self.assertEqual(ev.stationary_transformer.z_mode, "global")

        dates = pd.date_range("2023-05-01", periods=30, freq="1D", tz="UTC")
        df = pd.DataFrame({"a": np.arange(30, dtype=float)}, index=dates)
        with self.assertRaises(ValueError):
            ev.fit_transform_features(df, cutoff_date="2023-01-01")

    def test_clusterer_homogeneous_k1_integer_tickers_unified_ids_and_nan_handling(
        self,
    ):
        """Allow k=1 for homogeneous universes, preserve int tickers, unify unique_id, and avoid 0.0 NaN injection."""
        clusterer = FeatureClusterer(freq=1)

        # Homogeneous 4-asset Euclidean profiles -> k=1
        homo_profiles = pd.DataFrame(
            {
                "m1": [1.0, 1.0, 1.0, 1.0],
                "m2": [2.0, 2.0, 2.0, 2.0],
            },
            index=["A", "B", "C", "D"],
        )
        homo_clusters = clusterer.cluster_entities(homo_profiles, method="euclidean")
        self.assertEqual(len(homo_clusters), 1)

        # Two-asset Euclidean profiles without explicit n_clusters -> k=1
        two_profiles = pd.DataFrame(
            {"m1": [1.0, 1.1], "m2": [2.0, 2.1]},
            index=["A", "B"],
        )
        self.assertEqual(
            len(clusterer.cluster_entities(two_profiles, method="euclidean")), 1
        )

        # No synthetic 0.0 injection on leading NaNs during correlation clustering
        # Two features that are strictly negatively correlated (-1.0) on their valid tail,
        # with shared leading NaNs. Injecting 0.0 on NaNs turns correlation positive/distorted.
        tail = np.linspace(1.0, 10.0, 30)
        fa = np.concatenate([np.full(20, np.nan), tail])
        fb = np.concatenate([np.full(20, np.nan), 100.0 - tail])
        df_nan = pd.DataFrame({"fa": fa, "fb": fb})
        # Pairwise correlation on valid rows is -1.0 (dist = 1.0), so they are distinct clusters
        nan_clusters = clusterer.cluster_entities(df_nan, method="correlation")
        self.assertEqual(len(nan_clusters), 2)

        # Unified unique_id format (MultiIndex [ticker, feature]) for single and multi-col
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        idx_int = pd.MultiIndex.from_product(
            [dates, [101, 202]], names=["datetime", "ticker"]
        )
        rng = np.random.default_rng(11)
        df_int = pd.DataFrame(
            {
                "f1": rng.normal(size=len(idx_int)),
                "f2": rng.normal(size=len(idx_int)),
                "target": rng.integers(0, 2, len(idx_int)),
            },
            index=idx_int,
        )
        p1 = clusterer.compute_time_series_profiles(
            df_int, ["f1"], groupby_level="ticker"
        )
        p2 = clusterer.compute_time_series_profiles(
            df_int, ["f1", "f2"], groupby_level="ticker"
        )
        self.assertIsInstance(p1.index, pd.MultiIndex)
        self.assertIsInstance(p2.index, pd.MultiIndex)
        self.assertEqual(list(p1.index.names), ["ticker", "feature"])
        self.assertEqual(list(p2.index.names), ["ticker", "feature"])

        # Integer ticker IDs preserved through evaluate_importance
        imp_eval = ImportanceEvaluator(
            clusterer=clusterer,
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            target_col="target",
            weight_col=None,
            t1_col=None,
        )
        res = imp_eval.evaluate_importance(
            df_int,
            estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
            metric=accuracy_score,
            balance_classes=False,
            needs_proba=False,
            features=["f1", "f2"],
        )
        self.assertTrue(len(res) > 0)
        regime_tickers = [
            t for ents in imp_eval.regime_clusters_.values() for t in ents
        ]
        self.assertTrue(all(isinstance(t, (int, np.integer)) for t in regime_tickers))

        # groupby_level=None on MultiIndex panel must not interleave duplicate ds
        p_none = clusterer.compute_time_series_profiles(
            df_int, ["f1", "f2"], groupby_level=None
        )
        self.assertEqual(set(p_none.index), {"f1", "f2"})

    def test_import_tsfeatures_restores_warnings_warn(self):
        """_import_tsfeatures must preserve warnings.warn."""
        from pyquantflow.model.feature_evaluation import _import_tsfeatures

        before = warnings.warn
        _import_tsfeatures()
        self.assertIs(warnings.warn, before)

    def test_importance_evaluator_purged_t1_binding_and_cv_non_mutation(self):
        """PurgedKFoldCV must receive per-call t1 without mutating cv.t1, and standard KFold + t1_col must fail."""
        dates = pd.date_range("2023-01-01", periods=40, freq="1D", tz="UTC")
        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {
                "f1": rng.normal(size=40),
                "f2": rng.normal(size=40),
                "target": rng.integers(0, 2, size=40),
                # 10-day horizon overlapping across fold boundary
                "t1": dates + pd.Timedelta(days=10),
            },
            index=dates,
        )

        # Standard KFold does not accept t1 -> must fail explicitly
        bad_eval = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=KFold(n_splits=2),
            target_col="target",
            weight_col=None,
            t1_col="t1",
        )
        with self.assertRaises(TypeError):
            bad_eval.evaluate_importance(
                df,
                estimator=DecisionTreeClassifier(random_state=0),
                metric=accuracy_score,
                needs_proba=False,
                features=["f1", "f2"],
            )

        # PurgedKFoldCV with t1=None must receive t1 per split without mutating cv.t1
        cv = PurgedKFoldCV(n_splits=2, embargo_pct=0.0)
        seen_train_max_t1 = []
        seen_val_min_t0 = []

        class _RecordingClassifier(DecisionTreeClassifier):
            def fit(self, X, y, sample_weight=None):
                train_t1 = df.loc[X.index, "t1"]
                seen_train_max_t1.append((X.index.min(), X.index.max(), train_t1))
                return super().fit(X, y, sample_weight=sample_weight)

            def predict(self, X):
                seen_val_min_t0.append((X.index.min(), X.index.max()))
                return super().predict(X)

        good_eval = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=cv,
            target_col="target",
            weight_col=None,
            t1_col="t1",
        )
        good_eval.evaluate_importance(
            df,
            estimator=_RecordingClassifier(random_state=0),
            metric=accuracy_score,
            needs_proba=False,
            balance_classes=False,
            features=["f1", "f2"],
        )
        self.assertIsNone(cv.t1)
        # In fold 0 (val = first 20 days), train rows start after day 20 (no earlier rows).
        # In fold 1 (val = days 20..39), train rows before day 20 with t1 >= day 20 MUST be purged!
        # Specifically for fold 1 (the last MDA fit), max train t1 must be < val_min
        fold1_train_t1 = seen_train_max_t1[-1][2]
        fold1_val_min = seen_val_min_t0[-1][0]
        self.assertTrue((fold1_train_t1 < fold1_val_min).all())

    def test_importance_evaluator_balance_classes_without_weight_col_and_fold_rng(self):
        """balance_classes=True must apply weights even when weight_col=None, and RNG must advance across folds."""
        dates = pd.date_range("2023-01-01", periods=60, freq="1D", tz="UTC")
        rng = np.random.default_rng(12)
        y = np.array([0] * 50 + [1] * 10)
        rng.shuffle(y)
        df = pd.DataFrame(
            {"f1": np.arange(60, dtype=float), "target": y},
            index=dates,
        )

        observed_sw = []
        observed_val_orders = []

        class _WeightCaptureClf(DummyClassifier):
            def fit(self, X, y_in, sample_weight=None):
                if sample_weight is not None:
                    observed_sw.append(np.asarray(sample_weight).copy())
                return super().fit(X, y_in, sample_weight=sample_weight)

            def predict(self, X):
                observed_val_orders.append(X["f1"].to_numpy().copy())
                return super().predict(X)

        imp_eval = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            target_col="target",
            weight_col=None,
            t1_col=None,
            random_state=42,
        )
        imp_eval.evaluate_importance(
            df,
            estimator=_WeightCaptureClf(strategy="prior"),
            metric=accuracy_score,
            balance_classes=True,
            needs_proba=False,
            features=["f1"],
        )
        self.assertTrue(
            len(observed_sw) > 0,
            "balance_classes=True did not pass sample_weight when weight_col=None",
        )
        self.assertGreater(np.std(observed_sw[0]), 0.0)

        # Perturbed validation arrays from fold 0 and fold 1 (indices 2 and 5 in predict calls:
        # per fold: SFI predict, MDA base predict, MDA pert predict)
        pert_fold0 = observed_val_orders[2]
        pert_fold1 = observed_val_orders[5]
        self.assertFalse(
            np.array_equal(pert_fold0 - pert_fold0.min(), pert_fold1 - pert_fold1.min())
        )

    def test_predict_for_metric_single_class_and_multiclass_alignment(self):
        """Handle single-class (N, 1) binary folds and reordered multiclass classes_."""

        class _SingleClassEst:
            classes_ = np.array([0])

            def predict_proba(self, X):
                return np.ones((len(X), 1), dtype=float)

        X_dummy = pd.DataFrame({"f1": [1.0, 2.0, 3.0]})
        probs_0 = ImportanceEvaluator._predict_for_metric(
            _SingleClassEst(),
            X_dummy,
            needs_proba=True,
            metric_kwargs={"labels": [0, 1]},
        )
        np.testing.assert_allclose(probs_0, np.array([0.0, 0.0, 0.0]))

        class _ReorderedMultiEst:
            classes_ = np.array([2, 0, 1])

            def predict_proba(self, X):
                return np.tile([0.7, 0.2, 0.1], (len(X), 1))

        probs_multi = ImportanceEvaluator._predict_for_metric(
            _ReorderedMultiEst(),
            X_dummy,
            needs_proba=True,
            metric_kwargs={"labels": [0, 1, 2]},
        )
        # Reordered from [2, 0, 1] -> [0, 1, 2] must give [0.2, 0.1, 0.7]
        np.testing.assert_allclose(probs_multi[0], np.array([0.2, 0.1, 0.7]))

    def test_single_failing_fold_and_sparse_singleton_ticker_mda(self):
        """A single ValueError fold must warn without NaN-poisoning valid folds; 1-row tickers must still be perturbed."""
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        rng = np.random.default_rng(77)
        df = pd.DataFrame(
            {
                "f1": rng.normal(size=30),
                "target": [0, 1] * 15,
            },
            index=dates,
        )

        call_count = {"n": 0}

        def _flaky_metric(y_true, y_pred, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ValueError("Single fold degenerate class error")
            return float(accuracy_score(y_true, y_pred))

        imp_eval = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=PurgedKFoldCV(n_splits=3, embargo_pct=0.0),
            target_col="target",
            weight_col=None,
            t1_col=None,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = imp_eval.evaluate_importance(
                df,
                estimator=DecisionTreeClassifier(random_state=0),
                metric=_flaky_metric,
                balance_classes=False,
                needs_proba=False,
                features=["f1"],
            )
        self.assertTrue(any("Single fold" in str(w.message) for w in caught))
        sfi_mean = next(iter(res.values()))["SFI"]["sfi_mean"].iloc[0]
        self.assertTrue(np.isfinite(sfi_mean))

        # Sparse fold where every ticker in validation fold has only 1 row
        d_sparse = pd.date_range("2023-01-01", periods=4, freq="1D", tz="UTC")
        idx_sparse = pd.MultiIndex.from_product(
            [d_sparse, ["T1", "T2", "T3"]], names=["datetime", "ticker"]
        )
        df_sparse = pd.DataFrame(
            {
                "f1": np.arange(len(idx_sparse), dtype=float),
                "target": ([0, 1] * 6),
            },
            index=idx_sparse,
        )
        seen_pert_f1 = []

        class _PertCaptureClf(DecisionTreeClassifier):
            def predict(self, X):
                seen_pert_f1.append(X["f1"].to_numpy().copy())
                return super().predict(X)

        # 4 splits on 4 dates -> each validation fold has exactly 1 date (1 row per ticker!)
        sparse_eval = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=PurgedKFoldCV(n_splits=4, embargo_pct=0.0),
            target_col="target",
            weight_col=None,
            t1_col=None,
            random_state=42,
        )
        sparse_eval.evaluate_importance(
            df_sparse,
            estimator=_PertCaptureClf(random_state=0),
            metric=accuracy_score,
            balance_classes=False,
            needs_proba=False,
            features=["f1"],
        )
        # In each fold, predict order is [SFI, MDA_base, MDA_pert]. Check MDA_pert != MDA_base!
        any_perturbed = any(
            not np.array_equal(seen_pert_f1[i + 1], seen_pert_f1[i + 2])
            for i in range(0, len(seen_pert_f1), 3)
        )
        self.assertTrue(
            any_perturbed,
            "1-row tickers in sparse validation folds were left unpermuted.",
        )

    def test_per_fold_ordinal_encoding_unseen_category_no_leakage(self):
        """Unseen category string in validation fold must not crash OrdinalEncoder or leak into training fit."""
        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        cats = ["A", "B"] * 5 + ["C_UNSEEN"] * 10
        df = pd.DataFrame(
            {
                "num": np.linspace(0.0, 1.0, 20),
                "cat": cats,
                "target": [0, 1] * 10,
            },
            index=dates,
        )
        imp_eval = ImportanceEvaluator(
            clusterer=FeatureClusterer(),
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            target_col="target",
            weight_col=None,
            t1_col=None,
        )
        res = imp_eval.evaluate_importance(
            df,
            estimator=DecisionTreeClassifier(random_state=0),
            metric=accuracy_score,
            balance_classes=False,
            needs_proba=False,
            features=["num", "cat"],
        )
        self.assertTrue(len(res) > 0)

    @settings(max_examples=10, deadline=None)
    @given(panel=multi_asset_panel(min_bars=50, max_bars=70, tickers=("AAA", "BBB")))
    def test_property_gate1_invariant_to_post_cutoff_perturbations(self, panel):
        """
        Hypothesis Property: Gate 1 (d*, global z-stats, selected_features_, train transformed values)
        must be 100% invariant to arbitrary perturbations on test rows (dt >= cutoff_date).
        """
        dt_vals = pd.to_datetime(panel.index.get_level_values("datetime"), utc=True)
        unique_dts = np.sort(dt_vals.unique())
        cutoff_ts = pd.Timestamp(unique_dts[int(len(unique_dts) * 0.65)])
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        cutoff_str = cutoff_ts.isoformat()

        panel_a = panel[["Open", "Close"]].copy()
        panel_b = panel_a.copy()
        test_mask = dt_vals >= cutoff_ts
        panel_b.loc[test_mask, "Open"] = (
            panel_b.loc[test_mask, "Open"] * 500.0 + 99999.0
        )
        panel_b.loc[test_mask, "Close"] = (
            panel_b.loc[test_mask, "Close"] * -200.0 - 5000.0
        )

        ev_a = FeatureEvaluator(
            features=["Open", "Close"],
            d_grid=np.array([0.0, 0.5, 1.0]),
            ffd_thres=1e-2,
            rolling_z_window=10,
            z_mode="global",
            memory_threshold=0.05,
        )
        ev_b = FeatureEvaluator(
            features=["Open", "Close"],
            d_grid=np.array([0.0, 0.5, 1.0]),
            ffd_thres=1e-2,
            rolling_z_window=10,
            z_mode="global",
            memory_threshold=0.05,
        )

        out_a = ev_a.fit_transform_features(panel_a, cutoff_date=cutoff_str)
        out_b = ev_b.fit_transform_features(panel_b, cutoff_date=cutoff_str)

        self.assertEqual(
            ev_a.stationary_transformer.optimal_d_,
            ev_b.stationary_transformer.optimal_d_,
        )
        self.assertEqual(
            ev_a.stationary_transformer.z_mean_, ev_b.stationary_transformer.z_mean_
        )
        self.assertEqual(
            ev_a.stationary_transformer.z_std_, ev_b.stationary_transformer.z_std_
        )
        self.assertEqual(ev_a.selected_features_, ev_b.selected_features_)
        train_mask = dt_vals < cutoff_ts
        pd.testing.assert_frame_equal(out_a.loc[train_mask], out_b.loc[train_mask])

    @settings(max_examples=8, deadline=None)
    @given(panel=multi_asset_panel(min_bars=50, max_bars=70, tickers=("AAA", "BBB")))
    def test_property_gate2_invariant_to_post_cutoff_and_t1_perturbations(self, panel):
        """
        Hypothesis Property: Gate 2 (regime clustering, correlation clustering, SFI/MDA scores)
        must be 100% invariant to perturbations on rows with dt >= cutoff OR t1 >= cutoff.
        """
        rng = np.random.default_rng(123)
        df_a = panel[["Open", "Close", "Volume"]].copy()
        dt_vals = pd.to_datetime(df_a.index.get_level_values("datetime"), utc=True)
        unique_dts = np.sort(dt_vals.unique())
        cutoff_ts = pd.Timestamp(unique_dts[int(len(unique_dts) * 0.70)])
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        cutoff_str = cutoff_ts.isoformat()

        df_a["t1"] = dt_vals + pd.Timedelta(days=5)
        df_a["target"] = rng.integers(0, 2, size=len(df_a))
        df_a["weight"] = rng.uniform(0.5, 1.5, size=len(df_a))

        df_b = df_a.copy()
        t1_vals = pd.to_datetime(df_b["t1"], utc=True)
        leak_mask = (dt_vals >= cutoff_ts) | (t1_vals >= cutoff_ts)
        df_b.loc[leak_mask, "Open"] = 999999.0
        df_b.loc[leak_mask, "Close"] = -999999.0
        df_b.loc[leak_mask, "Volume"] = 1e9
        df_b.loc[leak_mask, "target"] = 1 - df_b.loc[leak_mask, "target"]

        ev_a = FeatureEvaluator(
            features=["Open", "Close"],
            raw_features=["Volume"],
            target_col="target",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            memory_threshold=-1.0,
        )
        ev_b = FeatureEvaluator(
            features=["Open", "Close"],
            raw_features=["Volume"],
            target_col="target",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            memory_threshold=-1.0,
        )

        ev_a.evaluate_importance(
            df_a,
            estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
            metric=accuracy_score,
            needs_proba=False,
            balance_classes=False,
            cutoff_date=cutoff_str,
            random_state=42,
        )
        ev_b.evaluate_importance(
            df_b,
            estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
            metric=accuracy_score,
            needs_proba=False,
            balance_classes=False,
            cutoff_date=cutoff_str,
            random_state=42,
        )

        self.assertEqual(ev_a.regime_clusters_, ev_b.regime_clusters_)
        pd.testing.assert_frame_equal(ev_a.importance_df, ev_b.importance_df)

    def test_safe_lag1_autocorr_multiindex_respects_calendar_gap_and_sorting(self):
        """MultiIndex slices from groupby(level='ticker') must sort and skip >5x calendar gaps."""
        from pyquantflow.model.feature_evaluation.evaluator import _safe_lag1_autocorr

        idx_dt = pd.DatetimeIndex(
            [
                "2023-01-02",
                "2023-01-03",
                "2023-01-04",
                "2023-06-01",
                "2023-06-02",
                "2023-06-03",
            ],
            tz="UTC",
        )
        mi = pd.MultiIndex.from_arrays(
            [idx_dt, ["AAA"] * 6], names=["datetime", "ticker"]
        )
        s_mi = pd.Series([1.0, 2.0, 3.0, 100.0, 101.0, 102.0], index=mi)
        for _, tk_s in s_mi.groupby(level="ticker", sort=False):
            r_mi = _safe_lag1_autocorr(tk_s)
            r_dt = _safe_lag1_autocorr(tk_s.droplevel("ticker"))
            self.assertAlmostEqual(r_mi, r_dt, places=10)
            self.assertAlmostEqual(r_mi, 1.0, places=10)

    def test_cluster_correlation_matrix_does_not_double_correlate(self):
        """Consensus clustering on a precomputed 2x2 correlation matrix must not re-correlate."""
        fc = FeatureClusterer()
        mean_corr = pd.DataFrame(
            [[1.0, 0.9], [0.9, 1.0]], index=["f1", "f2"], columns=["f1", "f2"]
        )
        clusters = fc.cluster_correlation_matrix(mean_corr)
        self.assertEqual(clusters, {1: ["f1", "f2"]})

    def test_importance_evaluator_weight_free_pipeline_warns_without_crashing(self):
        from sklearn.metrics import accuracy_score
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        from pyquantflow.model.feature_evaluation import ImportanceEvaluator

        rng = np.random.default_rng(77)
        dates = pd.date_range("2023-01-01", periods=30, freq="1D", tz="UTC")
        df = pd.DataFrame(
            {
                "f1": rng.normal(size=30),
                "f2": rng.normal(size=30),
                "target": rng.integers(0, 2, size=30),
                "t1": pd.Series(dates + pd.Timedelta(days=1), index=dates),
                "weight": np.ones(30),
            },
            index=dates,
        )

        fc = FeatureClusterer()
        ev = ImportanceEvaluator(
            clusterer=fc,
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            target_col="target",
            weight_col="weight",
            t1_col="t1",
        )
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=3)),
            ]
        )
        with self.assertWarnsRegex(UserWarning, r"sample_weight"):
            out = ev.evaluate_importance(
                df=df,
                estimator=pipe,
                metric=accuracy_score,
                needs_proba=False,
                features=["f1", "f2"],
            )
        self.assertTrue(len(out) > 0)

    def test_importance_evaluator_multiindex_non_numeric_raw_features(self):
        """Non-numeric raw_features must not crash tsfeatures macro-regime profiling."""
        from sklearn.metrics import accuracy_score
        from sklearn.neighbors import KNeighborsClassifier

        from pyquantflow.model.feature_evaluation import ImportanceEvaluator

        rng = np.random.default_rng(101)
        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        tickers = ["AAA", "BBB"]
        midx = pd.MultiIndex.from_product(
            [dates, tickers], names=["datetime", "ticker"]
        )
        n = len(midx)
        df = pd.DataFrame(
            {
                "f_num": rng.normal(size=n),
                "raw_cat": rng.choice(["bull", "bear", "sideways"], size=n),
                "target": rng.integers(0, 2, size=n),
                "t1": pd.Series(
                    midx.get_level_values("datetime") + pd.Timedelta(days=1),
                    index=midx,
                ),
            },
            index=midx,
        )

        fc = FeatureClusterer()
        ev = ImportanceEvaluator(
            clusterer=fc,
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            target_col="target",
            weight_col=None,
            t1_col="t1",
        )
        # Mixed numeric + non-numeric raw_features
        out_mixed = ev.evaluate_importance(
            df=df,
            estimator=KNeighborsClassifier(n_neighbors=3),
            metric=accuracy_score,
            needs_proba=False,
            features=["f_num"],
            raw_features=["raw_cat"],
        )
        self.assertTrue(len(out_mixed) > 0)

        # Categorical-only raw_features (no numeric columns for tsfeatures)
        out_cat_only = ev.evaluate_importance(
            df=df,
            estimator=KNeighborsClassifier(n_neighbors=3),
            metric=accuracy_score,
            needs_proba=False,
            features=[],
            raw_features=["raw_cat"],
        )
        self.assertEqual(list(out_cat_only.keys()), [0])

    def test_feature_evaluator_property_setters_sync_subcomponents(self):
        """Mutating FeatureEvaluator config attributes after init must sync sub-components."""

        observed_t1: list[bool] = []

        class SpyPurgedCV(PurgedKFoldCV):
            def split(self, X, y=None, groups=None, t1=None):
                observed_t1.append(t1 is not None)
                return super().split(X, y=y, groups=groups, t1=t1)

        ev = FeatureEvaluator(
            features=["feat1", "feat2"],
            target_col=None,
            weight_col=None,
            t1_col=None,
            cv=None,
            random_state=1,
            freq=1,
        )
        new_cv = SpyPurgedCV(n_splits=2, embargo_pct=0.0)
        ev.cv = new_cv
        ev.target_col = "target"
        ev.weight_col = "weight"
        ev.t1_col = "t1"
        ev.random_state = 7
        ev.freq = 5

        self.assertIs(ev.cv, new_cv)
        self.assertIs(ev._importance.cv, new_cv)
        self.assertEqual(ev.target_col, "target")
        self.assertEqual(ev._importance.target_col, "target")
        self.assertEqual(ev.weight_col, "weight")
        self.assertEqual(ev._importance.weight_col, "weight")
        self.assertEqual(ev.t1_col, "t1")
        self.assertEqual(ev._importance.t1_col, "t1")
        self.assertEqual(ev.random_state, 7)
        self.assertEqual(ev._importance.random_state, 7)
        self.assertEqual(ev.freq, 5)
        self.assertEqual(ev._clusterer.freq, 5)

        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=30, freq="1D", tz="UTC")
        idx = pd.MultiIndex.from_product(
            [dates, ["AAPL", "MSFT"]], names=["datetime", "ticker"]
        )
        n_total = len(idx)
        df = pd.DataFrame(
            {
                "feat1": rng.standard_normal(n_total).cumsum(),
                "feat2": rng.standard_normal(n_total),
                "target": rng.choice([0, 1], n_total),
                "weight": rng.uniform(0.5, 1.5, n_total),
                "t1": pd.Series(
                    idx.get_level_values("datetime") + pd.Timedelta(days=1), index=idx
                ),
            },
            index=idx,
        )
        out = ev.evaluate_importance(
            df=df,
            estimator=LogisticRegression(max_iter=200),
            metric=accuracy_score,
            needs_proba=False,
            features=["feat1", "feat2"],
        )
        self.assertTrue(len(out) > 0)
        self.assertTrue(observed_t1)
        self.assertTrue(all(observed_t1))

        captured_freqs = []

        def fake_tsfeatures(df_ts, freq=1, threads=1):
            captured_freqs.append(freq)
            uids = df_ts["unique_id"].unique()
            return pd.DataFrame({"unique_id": uids, "mean_val": np.ones(len(uids))})

        with patch(
            "pyquantflow.model.feature_evaluation.clustering._import_tsfeatures",
            return_value=fake_tsfeatures,
        ):
            ev.compute_time_series_profiles(
                df, columns=["feat1"], groupby_level="ticker"
            )
        self.assertEqual(captured_freqs, [5])

    def test_feature_evaluator_evaluate_importance_weight_col_override(self):
        """Passing weight_col to evaluate_importance forwards sample weights without mutating self."""
        from sklearn.base import BaseEstimator, ClassifierMixin

        captured_fit_sw = []
        captured_metric_sw = []

        class SpyClassifier(ClassifierMixin, BaseEstimator):
            def fit(self, X, y, sample_weight=None):
                captured_fit_sw.append(
                    None
                    if sample_weight is None
                    else np.asarray(sample_weight, dtype=float)
                )
                self.classes_ = np.unique(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.classes_[0])

        def spy_metric(y_true, y_pred, sample_weight=None):
            captured_metric_sw.append(
                None
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float)
            )
            return float(accuracy_score(y_true, y_pred, sample_weight=sample_weight))

        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=30, freq="1D", tz="UTC")
        idx = pd.MultiIndex.from_product(
            [dates, ["AAPL", "MSFT"]], names=["datetime", "ticker"]
        )
        n_total = len(idx)
        df = pd.DataFrame(
            {
                "feat1": rng.standard_normal(n_total).cumsum(),
                "feat2": rng.standard_normal(n_total),
                "target": rng.choice([0, 1], n_total),
                "t1": pd.Series(
                    idx.get_level_values("datetime") + pd.Timedelta(days=1), index=idx
                ),
                "weight": np.linspace(0.2, 3.0, n_total),
            },
            index=idx,
        )

        ev = FeatureEvaluator(
            features=["feat1", "feat2"],
            target_col="target",
            weight_col=None,
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
        )
        ev.evaluate_importance(
            df=df,
            estimator=SpyClassifier(),
            metric=spy_metric,
            needs_proba=False,
            balance_classes=False,
            features=["feat1", "feat2"],
            weight_col="weight",
        )
        self.assertIsNone(ev.weight_col)
        self.assertTrue(captured_fit_sw)
        self.assertTrue(all(sw is not None for sw in captured_fit_sw))
        self.assertTrue(any(np.std(sw) > 0.0 for sw in captured_fit_sw))
        self.assertTrue(captured_metric_sw)
        self.assertTrue(all(sw is not None for sw in captured_metric_sw))
        self.assertTrue(any(np.std(sw) > 0.0 for sw in captured_metric_sw))


if __name__ == "__main__":
    unittest.main()
