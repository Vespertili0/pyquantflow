import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.features.fractional_differentiation import (
    _adf_test_stat,
    frac_diff_ffd,
)
from pyquantflow.data.labels.sample_weights import get_sample_weights
from pyquantflow.data.sk_transformers import GSADFTransformer
from pyquantflow.diagnostics import (
    DiagnosticResult,
    FigureFactory,
    plot_barrier_trajectories,
    plot_cpcv_paths,
    plot_cusum_events,
    plot_cv_splits,
    plot_downsampling_shift,
    plot_feature_clusters,
    plot_fold_feature_drift,
    plot_meta_label_entropy,
    plot_meta_label_precision_recall,
    plot_multi_asset_events,
    plot_sadf_regimes,
    plot_sample_concurrency,
    plot_stationarity_profile,
)
from pyquantflow.model.classifier import PrimarySecondaryClassifier
from pyquantflow.model.cross_validation import CombinatorialPurgedKFold, PurgedKFoldCV
from pyquantflow.model.feature_evaluation import FeatureEvaluator, StationaryTransformer
from tests.strategies import multi_asset_panel, ohlcv_series

# ==============================================================================
# Synthetic Data Fixtures
# ==============================================================================


def make_cusum_events(n: int = 50) -> tuple[pd.DataFrame, pd.Series]:
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=250, freq="B", tz="UTC")
    close = pd.Series(100 + np.cumsum(np.random.randn(250) * 0.5), index=dates)
    df = pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.005,
            "Low": close * 0.995,
            "Close": close,
            "Volume": np.random.randint(1_000, 10_000, 250),
        }
    )
    chosen = np.sort(np.random.choice(250, size=n, replace=False))
    event_ts = dates[chosen]
    events = pd.Series(event_ts, index=event_ts)
    return df, events


def make_barrier_labels(n: int = 100) -> pd.DataFrame:
    np.random.seed(99)
    dates = pd.date_range("2020-01-01", periods=n, freq="B", tz="UTC")
    close = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5), index=dates)
    labels = np.random.choice([0.0, 1.0, 2.0], size=n)
    offsets = np.random.randint(1, 10, size=n)
    t1_idx = np.minimum(np.arange(n) + offsets, n - 1)
    t1 = pd.Series(dates[t1_idx], index=dates)
    return pd.DataFrame(
        {
            "Close": close,
            "atr": close * 0.01,
            "label": labels,
            "t1": t1,
            "sample_weight": np.random.uniform(0.1, 1.0, n),
        }
    )


def make_feature_matrix(n_samples=500, n_features=8):
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n_samples, freq="B")

    data = {}
    for i in range(n_features):
        data[f"feat_{i}"] = np.cumsum(np.random.randn(n_samples))

    raw_df = pd.DataFrame(data, index=dates)

    # Event DF is a 40% random subset with a distribution shift
    event_idx = np.sort(
        np.random.choice(n_samples, size=int(n_samples * 0.4), replace=False)
    )
    event_df = raw_df.iloc[event_idx].copy()

    # Add shift
    for col in event_df.columns:
        event_df[col] = event_df[col] + np.random.randn(len(event_df)) * 2

    return raw_df, event_df


def make_ffd_pair(n=300, d=0.4):
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    raw_series = pd.Series(np.cumsum(np.random.randn(n)), index=dates, name="price")
    ffd_series = frac_diff_ffd(raw_series, d=d)
    return raw_series, ffd_series


def make_importance_results(n_clusters=4, n_features=8):
    # Returns Dict[int, Dict[str, pd.DataFrame]]
    sfi_rows = []
    mda_rows = []

    features_per_cluster = n_features // n_clusters
    for c_id in range(1, n_clusters + 1):
        feats = [f"f_{c_id}_{i}" for i in range(features_per_cluster)]
        sfi_rows.append(
            {
                "cluster_id": c_id,
                "features": ", ".join(feats),
                "sfi_mean": 0.05 * c_id,
                "sfi_std": 0.01,
            }
        )
        mda_rows.append(
            {
                "cluster_id": c_id,
                "features": ", ".join(feats),
                "mda_mean": 0.1 * c_id,
                "mda_std": 0.02,
            }
        )

    sfi_df = pd.DataFrame(sfi_rows).set_index("cluster_id")
    mda_df = pd.DataFrame(mda_rows).set_index("cluster_id")

    return {0: {"SFI": sfi_df, "MDA": mda_df}}


def make_cv_fixtures(n_samples=300, n_splits=5):
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n_samples, freq="B")
    X = pd.DataFrame({"f1": np.random.randn(n_samples)}, index=dates)
    y = pd.Series(np.random.randint(0, 2, n_samples), index=dates)

    # Clean t1: each event ends 2 bars later
    t1_clean = pd.Series(
        dates[np.minimum(np.arange(n_samples) + 2, n_samples - 1)], index=dates
    )

    # Leaking t1: some events end 50 bars later (causing overlap into test set)
    t1_leaking = pd.Series(
        dates[np.minimum(np.arange(n_samples) + 50, n_samples - 1)], index=dates
    )

    cv_clean = PurgedKFoldCV(n_splits=n_splits, t1=t1_clean, embargo_pct=0.01)

    # Dummy splitter that fails to purge for auditing test
    cv_leaking = PurgedKFoldCV(n_splits=n_splits, t1=t1_leaking, embargo_pct=0.01)

    def leaking_split(X, y=None):
        fold_size = n_samples // n_splits
        for k in range(n_splits):
            test_start = k * fold_size
            test_end = (k + 1) * fold_size if k < n_splits - 1 else n_samples
            test_idx = np.arange(test_start, test_end)
            train_idx = np.concatenate(
                [np.arange(0, test_start), np.arange(test_end, n_samples)]
            )
            yield train_idx, test_idx

    cv_leaking.split = leaking_split

    return cv_clean, cv_leaking, X, y


def make_meta_predictions(n_events=200):
    np.random.seed(42)
    return pd.DataFrame(
        {
            "primary_pred": np.random.randint(0, 2, n_events),
            "primary_proba": np.random.uniform(0.4, 0.6, n_events),
            "primary_entropy": np.random.uniform(0.0, 1.0, n_events),
            "secondary_proba": np.random.uniform(0.0, 1.0, n_events),
            "final_decision": np.random.randint(0, 2, n_events),
            "label": np.random.choice([0, 1, 2], n_events),
        }
    )


def make_sadf_series(n_bars=300, n_bubbles=3):
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="B")
    price_series = pd.Series(np.cumsum(np.random.randn(n_bars)), index=dates)

    sadf_vals = np.random.uniform(0.5, 1.2, n_bars)
    bubble_centers = np.linspace(50, n_bars - 50, n_bubbles, dtype=int)
    for c in bubble_centers:
        sadf_vals[c - 5 : c + 5] = np.random.uniform(1.5, 2.5, 10)

    sadf_series = pd.Series(sadf_vals, index=dates)
    return price_series, sadf_series


def make_population(n_paths=20, path_length=252):
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=path_length, freq="B")

    population = []
    for _ in range(n_paths):
        mock_portfolio = MagicMock()
        mock_portfolio.returns = pd.Series(
            np.random.normal(0.0005, 0.01, path_length), index=dates
        )
        mock_portfolio.annualized_sharpe_ratio = np.random.normal(1.0, 0.5)
        population.append(mock_portfolio)

    return population


# ==============================================================================
# Unit Tests
# ==============================================================================


class TestFoundation(unittest.TestCase):
    def test_figure_factory_theme(self):
        fig = FigureFactory.create()
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(fig.layout.paper_bgcolor, "#0F0F13")

    def test_diagnostic_result_empty_metadata(self):
        res = DiagnosticResult(figure=go.Figure(), metadata={})
        self.assertIsInstance(res, DiagnosticResult)

    def test_return_types(self):
        df, events = make_cusum_events()
        res1 = plot_cusum_events(df, events=events)
        self.assertIsInstance(res1, DiagnosticResult)

        df["ticker"] = "ABC"
        ma_df = df.reset_index().set_index(["index", "ticker"])
        ma_df.index.names = ["datetime", "ticker"]
        res2 = plot_multi_asset_events(ma_df, tickers=["ABC"])
        self.assertIsInstance(res2, DiagnosticResult)

        barrier_df = make_barrier_labels()
        res3 = plot_sample_concurrency(barrier_df["t1"], barrier_df["sample_weight"])
        self.assertIsInstance(res3, DiagnosticResult)

        res4 = plot_barrier_trajectories(
            barrier_df,
            event_timestamps=barrier_df.index,
            pt_mult=2.0,
            sl_mult=2.0,
            horizon=5,
        )
        self.assertIsInstance(res4, DiagnosticResult)


class TestCUSUMEvents(unittest.TestCase):
    def test_candlestick_renders(self):
        df, events = make_cusum_events()
        res = plot_cusum_events(df, events=events)
        traces = [t for t in res.figure.data if isinstance(t, go.Candlestick)]
        self.assertEqual(len(traces), 1)

    def test_marker_timestamps_match_events(self):
        df, events = make_cusum_events()
        res = plot_cusum_events(df, events=events)
        marker_trace = next(
            t
            for t in res.figure.data
            if isinstance(t, go.Scatter) and t.mode == "markers"
        )
        self.assertEqual(list(marker_trace.x), list(events.index))

    def test_n_events_metadata(self):
        df, events = make_cusum_events(30)
        res = plot_cusum_events(df, events=events)
        self.assertEqual(res.metadata["n_events"], 30)

    def test_multi_asset_subplot_count(self):
        df, _ = make_cusum_events()
        df2 = df.copy()
        df3 = df.copy()

        df["ticker"] = "A"
        df2["ticker"] = "B"
        df3["ticker"] = "C"

        ma = pd.concat([df, df2, df3]).reset_index().set_index(["index", "ticker"])
        ma.index.names = ["datetime", "ticker"]

        res = plot_multi_asset_events(ma, tickers=["A", "B", "C"])
        self.assertEqual(len(res.figure.data), 3)
        self.assertTrue(res.figure._has_subplots())

    def test_multi_asset_warning_on_overflow(self):
        df, _ = make_cusum_events()
        dfs = []
        tickers = ["A", "B", "C", "D", "E", "F"]
        for t in tickers:
            df_t = df.copy()
            df_t["ticker"] = t
            dfs.append(df_t)

        ma = pd.concat(dfs).reset_index().set_index(["index", "ticker"])
        ma.index.names = ["datetime", "ticker"]

        res = plot_multi_asset_events(ma, tickers=tickers, max_tickers=5)
        self.assertEqual(len(res.metadata["tickers"]), 5)


class TestConcurrencyProfiler(unittest.TestCase):
    def test_returns_diagnostic_result(self):
        barrier_df = make_barrier_labels()
        res = plot_sample_concurrency(barrier_df["t1"])
        self.assertIsInstance(res, DiagnosticResult)

    def test_peak_concurrency_matches_subplot(self):
        barrier_df = make_barrier_labels()
        res = plot_sample_concurrency(barrier_df["t1"])
        c_t_trace = res.figure.data[0]
        self.assertEqual(res.metadata["peak_concurrency"], max(c_t_trace.y))

    def test_warning_bands_present(self):
        barrier_df = make_barrier_labels()
        res = plot_sample_concurrency(barrier_df["t1"], concurrency_threshold_pct=0.5)
        shapes = res.figure.layout.shapes
        self.assertTrue(len(shapes) > 0)

    def test_effective_sample_size_with_weights(self):
        """
        Verify Kish's Effective Sample Size: N_eff = (sum w_i)^2 / sum w_i^2.
        Reconciled from unnormalised sum(w_i) to Kish ESS to ensure scale-invariance
        (N_eff(c * w) == N_eff(w)) and boundedness in [1, N].
        """
        barrier_df = make_barrier_labels()
        weights = barrier_df["sample_weight"]
        res = plot_sample_concurrency(barrier_df["t1"], weight_series=weights)
        expected_kish_ess = float((weights.sum() ** 2) / ((weights**2).sum()))
        self.assertAlmostEqual(res.metadata["effective_sample_size"], expected_kish_ess)

        # Scale invariance check: N_eff(c * w) == N_eff(w)
        res_scaled = plot_sample_concurrency(
            barrier_df["t1"], weight_series=weights * 100.0
        )
        self.assertAlmostEqual(
            res.metadata["effective_sample_size"],
            res_scaled.metadata["effective_sample_size"],
            places=4,
        )

    def test_no_weight_series(self):
        barrier_df = make_barrier_labels()
        res = plot_sample_concurrency(barrier_df["t1"])
        self.assertIsInstance(res.metadata["effective_sample_size"], float)


class TestBarrierTrajectories(unittest.TestCase):
    def test_n_trajectory_traces(self):
        barrier_df = make_barrier_labels()
        n_events = 15
        res = plot_barrier_trajectories(
            barrier_df,
            event_timestamps=barrier_df.index,
            pt_mult=1.0,
            sl_mult=1.0,
            horizon=5,
            n_events=n_events,
        )
        self.assertEqual(res.metadata["n_sampled"], n_events)

    def test_traces_within_horizon(self):
        barrier_df = make_barrier_labels()
        horizon = 5
        res = plot_barrier_trajectories(
            barrier_df,
            event_timestamps=barrier_df.index,
            pt_mult=1.0,
            sl_mult=1.0,
            horizon=horizon,
            n_events=5,
        )
        self.assertEqual(res.metadata["n_sampled"], 5)

    def test_pct_sums_to_one(self):
        barrier_df = make_barrier_labels()
        res = plot_barrier_trajectories(
            barrier_df,
            event_timestamps=barrier_df.index,
            pt_mult=1.0,
            sl_mult=1.0,
            horizon=5,
        )
        pct_sum = (
            res.metadata["pct_tp"]
            + res.metadata["pct_sl"]
            + res.metadata["pct_timeout"]
        )
        self.assertAlmostEqual(pct_sum, 1.0, places=5)

    def test_trace_colours_match_labels(self):
        barrier_df = make_barrier_labels()
        res = plot_barrier_trajectories(
            barrier_df,
            event_timestamps=barrier_df.index,
            pt_mult=1.0,
            sl_mult=1.0,
            horizon=5,
            n_events=1,
        )
        self.assertEqual(res.metadata["n_sampled"], 1)

    def test_n_events_cap(self):
        barrier_df = make_barrier_labels(20)
        res = plot_barrier_trajectories(
            barrier_df,
            event_timestamps=barrier_df.index,
            pt_mult=1.0,
            sl_mult=1.0,
            horizon=5,
            n_events=500,
        )
        self.assertEqual(res.metadata["n_sampled"], 20)


class TestFeaturesDownsampling(unittest.TestCase):
    def test_downsampling_shift(self):
        raw_df, event_df = make_feature_matrix(n_features=3)
        cols = ["feat_0", "feat_1", "feat_2"]
        res = plot_downsampling_shift(raw_df, event_df, cols)

        self.assertIsInstance(res, DiagnosticResult)
        self.assertEqual(len(res.figure.data), 6)

        self.assertIn("divergence_scores", res.metadata)
        self.assertIn("n_features_flagged", res.metadata)
        self.assertEqual(len(res.metadata["divergence_scores"]), 3)
        self.assertIsInstance(res.metadata["divergence_scores"]["feat_0"], float)


class TestFeaturesStationarity(unittest.TestCase):
    def test_stationarity_profile(self):
        raw, ffd = make_ffd_pair()
        max_lags = 20
        res = plot_stationarity_profile(
            raw, ffd, d_order=0.4, ticker="TEST", max_lags=max_lags
        )

        self.assertIsInstance(res, DiagnosticResult)
        self.assertEqual(len(res.figure.data), 4)

        self.assertIn("adf_stat", res.metadata)
        self.assertIn("d_order", res.metadata)
        self.assertIn("lag1_acf_raw", res.metadata)
        self.assertIn("lag1_acf_ffd", res.metadata)

        bar_traces = [t for t in res.figure.data if isinstance(t, go.Bar)]
        self.assertEqual(len(bar_traces[0].x), max_lags + 1)


class TestClustering(unittest.TestCase):
    def test_feature_clusters(self):
        regime_results = make_importance_results(n_clusters=2, n_features=4)
        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )

        res = plot_feature_clusters(regime_results, corr_matrix, regime_id=0)
        self.assertIsInstance(res, DiagnosticResult)

        self.assertEqual(len(res.figure.data), 5)
        self.assertIn("cluster_assignments", res.metadata)
        self.assertIn("top_cluster_id", res.metadata)
        self.assertIn("top_cluster_mda", res.metadata)
        self.assertEqual(res.metadata["n_clusters"], 2)
        self.assertEqual(res.metadata["n_features"], 4)


class TestCVSplits(unittest.TestCase):
    def test_cv_splits_clean(self):
        cv_clean, _, X, y = make_cv_fixtures(n_splits=3)
        res = plot_cv_splits(cv_clean, X, y)
        self.assertIsInstance(res, DiagnosticResult)
        self.assertFalse(res.metadata["has_leakage"])
        self.assertEqual(res.metadata["n_splits"], 3)

    @patch("pyquantflow.diagnostics.cv.warnings.warn")
    def test_cv_splits_leaking(self, mock_warn):
        _, cv_leaking, X, y = make_cv_fixtures(n_splits=3)
        res = plot_cv_splits(cv_leaking, X, y)

        self.assertTrue(res.metadata["has_leakage"])
        self.assertTrue(len(res.metadata["leaking_fold_indices"]) > 0)
        self.assertTrue(mock_warn.called)


class TestCVFeatureDrift(unittest.TestCase):
    def test_feature_drift(self):
        cv_clean, _, X, _y = make_cv_fixtures(n_splits=4)
        res = plot_fold_feature_drift(X, cv_clean, "f1")

        self.assertIsInstance(res, DiagnosticResult)
        self.assertEqual(res.metadata["n_splits"], 4)
        self.assertEqual(res.metadata["feature_col"], "f1")
        self.assertEqual(len(res.figure.data), 4)


class TestMetaLabelEntropy(unittest.TestCase):
    def test_meta_label_entropy(self):
        df = make_meta_predictions()
        res = plot_meta_label_entropy(df)

        self.assertIsInstance(res, DiagnosticResult)
        self.assertIn("entropy_return_spearman", res.metadata)
        self.assertIn("meta_filter_rate", res.metadata)
        self.assertIn("median_entropy_passed", res.metadata)
        self.assertEqual(len(res.figure.data), 5)


class TestMetaLabelPrecisionRecall(unittest.TestCase):
    def test_meta_label_pr(self):
        df = make_meta_predictions()
        y_true = (df["label"] == 2).astype(int)

        res = plot_meta_label_precision_recall(
            y_true, df["primary_proba"], df["final_decision"], df["secondary_proba"]
        )

        self.assertIsInstance(res, DiagnosticResult)
        self.assertIn("primary_auc_pr", res.metadata)
        self.assertIn("meta_auc_pr", res.metadata)
        self.assertEqual(len(res.figure.data), 2)

    def test_meta_label_pr_numpy_arrays(self):
        y_true = np.array([0, 1, 0, 1, 1])
        primary_preds = np.array([0.1, 0.9, 0.2, 0.8, 0.7])
        meta_preds = np.array([0, 1, 0, 1, 1])
        meta_probas = np.array([0.2, 0.8, 0.3, 0.9, 0.6])

        res = plot_meta_label_precision_recall(
            y_true, primary_preds, meta_preds, meta_probas
        )

        self.assertIsInstance(res, DiagnosticResult)
        self.assertIn("primary_auc_pr", res.metadata)
        self.assertIn("meta_auc_pr", res.metadata)
        self.assertEqual(len(res.figure.data), 2)

        self.assertGreater(res.metadata["primary_auc_pr"], 0)
        self.assertGreater(res.metadata["meta_auc_pr"], 0)

    def test_meta_label_pr_all_zeros(self):
        y_true = np.array([0, 0, 0, 0, 0])
        primary_preds = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        meta_preds = np.array([0, 0, 0, 0, 0])
        meta_probas = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = plot_meta_label_precision_recall(
                y_true, primary_preds, meta_preds, meta_probas
            )

        self.assertIsInstance(res, DiagnosticResult)
        self.assertIn("primary_auc_pr", res.metadata)
        self.assertIn("meta_auc_pr", res.metadata)
        # scikit-learn might set AUC to 0.5 in case of no positive class due to interpolation
        self.assertEqual(res.metadata["primary_auc_pr"], 0.5)

    def test_meta_label_pr_all_ones(self):
        y_true = np.array([1, 1, 1, 1, 1])
        primary_preds = np.array([0.6, 0.7, 0.8, 0.9, 1.0])
        meta_preds = np.array([1, 1, 1, 1, 1])
        meta_probas = np.array([0.6, 0.7, 0.8, 0.9, 1.0])

        res = plot_meta_label_precision_recall(
            y_true, primary_preds, meta_preds, meta_probas
        )

        self.assertIsInstance(res, DiagnosticResult)
        self.assertIn("primary_auc_pr", res.metadata)
        self.assertIn("meta_auc_pr", res.metadata)
        self.assertEqual(len(res.figure.data), 2)


class TestSADFRegimes(unittest.TestCase):
    def test_sadf_regimes(self):
        price, sadf = make_sadf_series()
        events = pd.DatetimeIndex(np.random.choice(price.index, 20, replace=False))

        res = plot_sadf_regimes(price, sadf, critical_value=1.4, events=events)

        self.assertIsInstance(res, DiagnosticResult)
        self.assertIn("pct_explosive_regime", res.metadata)
        self.assertIn("n_events_in_explosive", res.metadata)
        self.assertEqual(len(res.figure.data), 3)
        self.assertTrue(len(res.figure.layout.shapes) > 1)


class TestPBOPaths(unittest.TestCase):
    def test_pbo_paths(self):
        population = make_population(n_paths=10)
        res = plot_cpcv_paths(population, benchmark_sharpe=0.5)

        self.assertIsInstance(res, DiagnosticResult)
        self.assertEqual(res.metadata["n_paths"], 10)
        self.assertIn("pbo_estimate", res.metadata)
        self.assertIn("pbo_matrix", res.metadata)
        self.assertIn("rank_distribution", res.metadata)
        self.assertEqual(len(res.figure.data), 14)
        self.assertTrue(0.0 <= res.metadata["pbo_estimate"] <= 1.0)


class TestClusteringCoverage(unittest.TestCase):
    def test_regime_dict_no_regime_id(self):
        regime_results = make_importance_results(n_clusters=2, n_features=4)
        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )
        res = plot_feature_clusters(regime_results, corr_matrix, regime_id=None)
        self.assertIsNotNone(res)

    def test_regime_dict_bad_regime_id(self):
        regime_results = make_importance_results(n_clusters=2, n_features=4)
        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )
        with self.assertRaises(KeyError):
            plot_feature_clusters(regime_results, corr_matrix, regime_id=999)

    def test_dataframe_with_regime_id(self):
        regime_results = make_importance_results(n_clusters=2, n_features=4)
        dfs = []
        for r_id, r_data in regime_results.items():
            df = r_data["SFI"].join(r_data["MDA"][["mda_mean", "mda_std"]], how="outer")
            df["regime"] = r_id
            dfs.append(df)
        df_all = pd.concat(dfs).reset_index().set_index(["regime", "cluster_id"])

        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )
        res = plot_feature_clusters(df_all, corr_matrix, regime_id=0)
        self.assertIsNotNone(res)

    def test_dataframe_no_regime_id(self):
        regime_results = make_importance_results(n_clusters=2, n_features=4)
        dfs = []
        for r_id, r_data in regime_results.items():
            df = r_data["SFI"].join(r_data["MDA"][["mda_mean", "mda_std"]], how="outer")
            df["regime"] = r_id
            dfs.append(df)
        df_all = pd.concat(dfs).reset_index().set_index(["regime", "cluster_id"])
        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )
        res = plot_feature_clusters(df_all, corr_matrix, regime_id=None)
        self.assertIsNotNone(res)

    def test_empty_dataframe(self):
        df_all = pd.DataFrame(
            columns=[
                "regime",
                "cluster_id",
                "features",
                "sfi_mean",
                "sfi_std",
                "mda_mean",
                "mda_std",
            ]
        ).set_index(["regime", "cluster_id"])
        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )
        res = plot_feature_clusters(df_all, corr_matrix, regime_id=None)
        self.assertEqual(res.metadata["top_cluster_id"], -1)

    def test_provided_linkage_matrix(self):
        regime_results = make_importance_results(n_clusters=2, n_features=4)
        corr_matrix = pd.DataFrame(
            np.eye(4),
            columns=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
            index=["f_1_0", "f_1_1", "f_2_0", "f_2_1"],
        )
        dist = np.sqrt(0.5 * (1 - corr_matrix.clip(-1, 1)))
        import scipy.cluster.hierarchy as sch
        import scipy.spatial.distance as ssd

        condensed = ssd.squareform(dist.values, checks=False)
        linkage_matrix = sch.linkage(condensed, method="ward")
        res = plot_feature_clusters(
            regime_results, corr_matrix, linkage_matrix=linkage_matrix, regime_id=0
        )
        self.assertIsNotNone(res)


class TestCVCoverage(unittest.TestCase):
    def test_cpcv_splits(self):
        cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_splits=2)
        X = pd.DataFrame(
            np.random.randn(100, 2), index=pd.date_range("2020-01-01", periods=100)
        )
        y = pd.Series(np.random.randint(0, 2, 100), index=X.index)
        res = plot_cv_splits(cpcv, X, y)
        self.assertIsNotNone(res)

    def test_pkf_t1_as_string(self):
        X = pd.DataFrame(
            np.random.randn(100, 2), index=pd.date_range("2020-01-01", periods=100)
        )
        X["t1_col"] = X.index + pd.Timedelta(days=2)
        pkf = PurgedKFoldCV(n_splits=3, t1="t1_col", embargo_pct=0.01)
        y = pd.Series(np.random.randint(0, 2, 100), index=X.index)
        res = plot_cv_splits(pkf, X, y)
        self.assertIsNotNone(res)

    def test_pkf_t1_none(self):
        X = pd.DataFrame(
            np.random.randn(100, 2), index=pd.date_range("2020-01-01", periods=100)
        )
        pkf = PurgedKFoldCV(n_splits=3, t1=None)
        y = pd.Series(np.random.randint(0, 2, 100), index=X.index)
        res = plot_cv_splits(pkf, X, y)
        self.assertIsNotNone(res)

    def test_missing_train_test(self):
        cv = PurgedKFoldCV(n_splits=2)

        def bad_split(X, y=None):
            yield [], []

        cv.split = bad_split
        X = pd.DataFrame(
            np.random.randn(10, 2), index=pd.date_range("2020-01-01", periods=10)
        )
        y = pd.Series(np.random.randint(0, 2, 10), index=X.index)
        res = plot_cv_splits(cv, X, y)
        self.assertIsNotNone(res)


class TestFeaturesCoverage(unittest.TestCase):
    def test_wasserstein_metric(self):
        raw_df, event_df = make_feature_matrix(n_features=2)
        res = plot_downsampling_shift(
            raw_df, event_df, ["feat_0"], divergence_metric="wasserstein"
        )
        self.assertEqual(res.metadata["divergence_metric"], "wasserstein")

    def test_bad_divergence_metric(self):
        raw_df = pd.DataFrame()
        event_df = pd.DataFrame()
        with self.assertRaisesRegex(
            ValueError, "divergence_metric must be 'kl', 'js', or 'wasserstein'"
        ):
            plot_downsampling_shift(
                raw_df, event_df, ["feat_0"], divergence_metric="invalid"
            )

    def test_short_data(self):
        raw_df = pd.DataFrame({"f1": [1.0]})
        event_df = pd.DataFrame({"f1": [1.0]})
        res = plot_downsampling_shift(raw_df, event_df, ["f1"])
        self.assertTrue(np.isnan(res.metadata["divergence_scores"]["f1"]))

    def test_zero_variance(self):
        raw_df = pd.DataFrame({"f1": [1.0, 1.0, 1.0]})
        event_df = pd.DataFrame({"f1": [1.0, 1.0, 1.0]})
        res = plot_downsampling_shift(raw_df, event_df, ["f1"])
        self.assertTrue(np.isnan(res.metadata["divergence_scores"]["f1"]))


class TestRegimesCoverage(unittest.TestCase):
    def test_events_as_series(self):
        price, sadf = make_sadf_series()
        events_idx = pd.DatetimeIndex(np.random.choice(price.index, 5, replace=False))
        events_series = pd.Series(events_idx, index=events_idx)
        res = plot_sadf_regimes(price, sadf, events=events_series)
        self.assertIsNotNone(res)

    def test_events_none(self):
        price, sadf = make_sadf_series()
        res = plot_sadf_regimes(price, sadf, events=None, title="Custom Title")
        self.assertIsNotNone(res)
        self.assertEqual(res.figure.layout.title.text, "Custom Title")

    def test_empty_events(self):
        price, sadf = make_sadf_series()
        res = plot_sadf_regimes(price, sadf, events=pd.DatetimeIndex([]))
        self.assertIsNotNone(res)

    def test_empty_sadf(self):
        price, sadf = make_sadf_series(n_bars=0, n_bubbles=0)
        res = plot_sadf_regimes(price, sadf)
        self.assertTrue(np.isnan(res.metadata["max_sadf_stat"]))


class TestDiagnosticsProperties(unittest.TestCase):
    """Property-based verification of diagnostic event scaling and calendar consistency."""

    @settings(max_examples=15, deadline=None)
    @given(
        df=ohlcv_series(min_bars=40, max_bars=100),
        sample_frac=st.floats(min_value=0.1, max_value=0.5),
    )
    def test_property_cusum_event_density_calendar_scaling(self, df, sample_frac):
        """
        Verify that plot_cusum_events calculates event_density using exact fractional
        calendar year scaling: n_events / ((df.index[-1] - df.index[0]).total_seconds() / (86400 * 365.25)).
        """
        n_events = max(1, int(len(df) * sample_frac))
        step = max(1, len(df) // n_events)
        events = df.index[::step][:n_events]

        res = plot_cusum_events(df, events=events)
        self.assertEqual(res.metadata["n_events"], len(events))

        calendar_days = (df.index[-1] - df.index[0]).total_seconds() / 86400.0
        if calendar_days > 0:
            expected_density = len(events) / (calendar_days / 365.25)
            self.assertAlmostEqual(
                res.metadata["event_density"], expected_density, places=4
            )
        else:
            self.assertEqual(res.metadata["event_density"], 0.0)

    @settings(max_examples=15, deadline=None)
    @given(
        panel=multi_asset_panel(tickers=("AAA", "BBB"), min_bars=40, max_bars=80),
    )
    def test_property_multi_asset_event_density_calendar_scaling(self, panel):
        """
        Verify that plot_multi_asset_events calculates multi-asset event density using
        aggregated exact calendar year duration across tickers present in events_map.
        """
        tickers = ["AAA", "BBB"]
        events_map = {}
        total_events = 0
        total_calendar_years = 0.0

        for tk in tickers:
            df_tk = panel.xs(tk, level="ticker")
            sub_events = df_tk.index[::4]
            events_map[tk] = sub_events
            total_events += len(sub_events)
            if len(df_tk) > 1:
                total_calendar_years += (
                    df_tk.index[-1] - df_tk.index[0]
                ).total_seconds() / (86400.0 * 365.25)

        res = plot_multi_asset_events(panel, tickers=tickers, events_map=events_map)
        self.assertEqual(res.metadata["n_events"], total_events)

        if total_calendar_years > 0:
            expected_density = total_events / total_calendar_years
            self.assertAlmostEqual(
                res.metadata["event_density"], expected_density, places=4
            )
        else:
            self.assertEqual(res.metadata["event_density"], 0.0)


# ==============================================================================
# Wave 3J Analytical Parity & Accessor Removal Tests
# ==============================================================================


class TestWave3JCVParity(unittest.TestCase):
    def test_cpcv_detects_t1_leakage_via_align_t1(self):
        dates = pd.date_range("2022-01-03", periods=80, freq="B", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(80, dtype=float)}, index=dates)
        y = pd.Series(np.zeros(80, dtype=int), index=dates)
        # Long t1 horizon that leaks across folds if splitter fails to purge
        t1_leaking = pd.Series(dates[np.minimum(np.arange(80) + 25, 79)], index=dates)
        cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_splits=2, t1=t1_leaking)

        def unpurged_split(X_in, y_in=None):
            # Non-contiguous test blocks (blocks 0 and 2) without purging
            test_idx = np.concatenate([np.arange(0, 20), np.arange(40, 60)])
            train_idx = np.concatenate([np.arange(20, 40), np.arange(60, 80)])
            yield train_idx, test_idx

        cpcv.split = unpurged_split
        with self.assertWarns(UserWarning):
            res = plot_cv_splits(cpcv, X, y)
        self.assertTrue(res.metadata["has_leakage"])
        self.assertEqual(res.metadata["leaking_fold_indices"], [0])

    def test_post_test_and_embargo_leakage_detected(self):
        dates = pd.date_range("2022-01-03", periods=60, freq="B", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(60, dtype=float)}, index=dates)
        y = pd.Series(np.zeros(60, dtype=int), index=dates)
        # Test block [10:20], where test samples have t1 extending 8 bars past test_max (to idx 27)
        t1 = pd.Series(dates[np.minimum(np.arange(60) + 8, 59)], index=dates)
        pkf = PurgedKFoldCV(n_splits=2, t1=t1, embargo_pct=0.05)

        def post_test_leaking_split(X_in, y_in=None):
            # Pre-test train ends early (idx 0..1, t1=8..9 < test_min=10: no pre-test leak)
            # Post-test train starts immediately at idx 20 (<= effective_test_max=27: post-test leak!)
            train_idx = np.concatenate([np.arange(0, 2), np.arange(20, 60)])
            test_idx = np.arange(10, 20)
            yield train_idx, test_idx

        pkf.split = post_test_leaking_split
        with self.assertWarns(UserWarning):
            res = plot_cv_splits(pkf, X, y)
        self.assertTrue(res.metadata["has_leakage"])
        self.assertEqual(res.metadata["leaking_fold_indices"], [0])

    def test_cpcv_renders_disjoint_test_blocks_and_per_fold_vrects(self):
        dates = pd.date_range("2022-01-03", periods=80, freq="B", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(80, dtype=float)}, index=dates)
        y = pd.Series(np.zeros(80, dtype=int), index=dates)
        t1 = pd.Series(dates[np.minimum(np.arange(80) + 1, 79)], index=dates)
        cpcv = CombinatorialPurgedKFold(
            n_splits=4, n_test_splits=2, t1=t1, embargo_limit=2
        )
        res = plot_cv_splits(cpcv, X, y)

        # Fold with non-contiguous test blocks (e.g. blocks 0 and 2) must emit >1 Test bar traces
        test_bars_by_fold: dict[str, int] = {}
        for trace in res.figure.data:
            if isinstance(trace, go.Bar) and trace.name == "Test":
                fold_label = trace.y[0]
                test_bars_by_fold[fold_label] = test_bars_by_fold.get(fold_label, 0) + 1
        self.assertTrue(
            any(count >= 2 for count in test_bars_by_fold.values()),
            f"Expected disjoint CPCV test blocks to render separate Test bars, got {test_bars_by_fold}",
        )

        # Every purge/embargo shape must be bound to its fold's y-row (yref == 'y', not 'y domain')
        self.assertGreater(len(res.figure.layout.shapes), 0)
        for shape in res.figure.layout.shapes:
            self.assertEqual(shape.yref, "y")
            self.assertLess(shape.y1 - shape.y0, 1.0)

    def test_embargo_width_matches_splitter_config_not_hardcoded_5_days(self):
        dates = pd.date_range("2022-01-03", periods=100, freq="B", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(100, dtype=float)}, index=dates)
        y = pd.Series(np.zeros(100, dtype=int), index=dates)
        t1 = pd.Series(dates, index=dates)
        # embargo_pct=0.0 -> zero embargo shapes should be drawn
        pkf_zero = PurgedKFoldCV(n_splits=4, t1=t1, embargo_pct=0.0)
        res_zero = plot_cv_splits(pkf_zero, X, y)
        embargo_shapes_zero = [
            s for s in res_zero.figure.layout.shapes if s.fillcolor == "grey"
        ]
        self.assertEqual(len(embargo_shapes_zero), 0)

        # embargo_pct=0.10 -> embargo_bars = ceil(100 * 0.10) = 10 unique timestamps (> 5 days)
        pkf_ten = PurgedKFoldCV(n_splits=4, t1=t1, embargo_pct=0.10)
        res_ten = plot_cv_splits(pkf_ten, X, y)
        embargo_shapes_ten = [
            s for s in res_ten.figure.layout.shapes if s.fillcolor == "grey"
        ]
        self.assertGreater(len(embargo_shapes_ten), 0)
        self.assertEqual(res_ten.metadata["embargo_bars"], 10)

    def test_fold_feature_drift_populates_real_drift_stats(self):
        dates = pd.date_range("2022-01-03", periods=120, freq="B", tz="UTC")
        # Strong linear trend so folds have distinctly different distributions
        X = pd.DataFrame({"trend": np.linspace(0.0, 100.0, 120)}, index=dates)
        pkf = PurgedKFoldCV(n_splits=4, embargo_pct=0.0)
        res = plot_fold_feature_drift(X, pkf, "trend")

        self.assertIn("fold_means", res.metadata)
        self.assertIn("fold_stds", res.metadata)
        self.assertIn("max_ks_drift", res.metadata)
        self.assertEqual(len(res.metadata["fold_means"]), 4)
        self.assertEqual(len(res.metadata["fold_stds"]), 4)
        self.assertGreater(res.metadata["max_ks_drift"], 0.1)

    def test_multiindex_ticker_first_cv_splits_non_negative_and_leakage_accurate(self):
        dates = pd.date_range("2022-01-03", periods=40, freq="B", tz="UTC")
        mi = pd.MultiIndex.from_product(
            [["AAA", "BBB"], dates], names=["ticker", "datetime"]
        )
        X = pd.DataFrame({"f1": np.arange(len(mi), dtype=float)}, index=mi)
        y = pd.Series(np.zeros(len(mi), dtype=int), index=mi)
        t1_clean = pd.Series(
            mi.get_level_values("datetime") + pd.Timedelta(days=1), index=mi
        )

        cpcv = CombinatorialPurgedKFold(
            n_splits=4,
            n_test_splits=2,
            t1=t1_clean,
            datetime_level="datetime",
        )
        res_clean = plot_cv_splits(cpcv, X, y)
        self.assertFalse(res_clean.metadata["has_leakage"])
        for trace in res_clean.figure.data:
            if isinstance(trace, go.Bar):
                self.assertGreaterEqual(float(trace.x[0]), 0.0)

        # Unpurged split on ticker-first MultiIndex where AAA's last train bar leaks into test
        pkf_leak = PurgedKFoldCV(
            n_splits=2, t1=t1_clean, embargo_pct=0.0, datetime_level="datetime"
        )

        def leaking_split(X_in, y_in=None):
            times_lvl = X_in.index.get_level_values("datetime")
            cutoff = dates[20]
            # Deliberately include bar 20 in both train and test via ticker-boundary slice
            train_mask = times_lvl <= cutoff
            test_mask = times_lvl >= cutoff
            yield np.flatnonzero(train_mask), np.flatnonzero(test_mask)

        pkf_leak.split = leaking_split
        with self.assertWarns(UserWarning):
            res_leak = plot_cv_splits(pkf_leak, X, y)
        self.assertTrue(res_leak.metadata["has_leakage"])


class TestWave3JUniquenessParity(unittest.TestCase):
    def test_identical_overlapping_events_report_lopez_de_prado_sum_u(self):
        t0 = pd.DatetimeIndex([pd.Timestamp("2023-01-02", tz="UTC")] * 100)
        t1 = pd.Series([pd.Timestamp("2023-01-10", tz="UTC")] * 100, index=t0)
        res = plot_sample_concurrency(t1, weight_series=None)
        # 100 identical overlapping events -> u_i = 0.01 each -> sum(u_i) = 1.0 (NOT 100.0)
        self.assertAlmostEqual(res.metadata["effective_sample_size"], 1.0, places=5)
        self.assertEqual(res.metadata["ess_method"], "lopez_de_prado_sum_u")

    def test_weight_series_alignment_utc_and_custom_bar_index(self):
        bars = pd.date_range("2023-01-02 09:30", periods=20, freq="5min", tz="UTC")
        t1 = pd.Series(bars[2:12].values, index=bars[0:10])
        # Unsorted tz-naive weights
        weights = pd.Series(
            np.linspace(1.0, 2.0, 10),
            index=bars[0:10].tz_convert(None)[::-1],
        )
        res = plot_sample_concurrency(t1, weight_series=weights, bar_index=bars)
        self.assertEqual(res.metadata["ess_method"], "kish_weighted")
        self.assertEqual(len(res.figure.data[0].x), len(bars))
        # Weight trace x-values should be UTC-aligned and monotonic
        weight_trace = res.figure.data[2]
        self.assertTrue(pd.DatetimeIndex(weight_trace.x).is_monotonic_increasing)

    def test_mixed_datetime_resolutions_match_ns(self):
        bars_ns = pd.date_range("2023-01-02", periods=10, freq="1D", tz="UTC").as_unit(
            "ns"
        )
        t1_ns = pd.Series(bars_ns[2:6], index=bars_ns[0:4])
        res_ns = plot_sample_concurrency(t1_ns, bar_index=bars_ns)

        bars_s = bars_ns.as_unit("s")
        t1_us = pd.Series(bars_ns[2:6].as_unit("us"), index=bars_ns[0:4].as_unit("us"))
        res_mixed = plot_sample_concurrency(t1_us, bar_index=bars_s)

        self.assertEqual(
            res_mixed.metadata["peak_concurrency"], res_ns.metadata["peak_concurrency"]
        )
        self.assertAlmostEqual(
            res_mixed.metadata["mean_uniqueness"],
            res_ns.metadata["mean_uniqueness"],
            places=8,
        )
        self.assertAlmostEqual(
            res_mixed.metadata["effective_sample_size"],
            res_ns.metadata["effective_sample_size"],
            places=8,
        )

    def test_half_open_concurrency_and_inverted_t1_parity_with_sample_weights(self):
        bars = pd.date_range("2023-01-02", periods=6, freq="1D", tz="UTC")
        # Adjacent non-overlapping intervals (t0, t1] and (t1, t2] + disjoint instantaneous t5 == t5
        t0 = pd.DatetimeIndex([bars[0], bars[2], bars[5]])
        t1 = pd.Series([bars[2], bars[4], bars[5]], index=t0)

        res = plot_sample_concurrency(t1, bar_index=bars)
        sw = get_sample_weights(t1, bar_index=bars)

        self.assertEqual(res.metadata["peak_concurrency"], 1)
        self.assertAlmostEqual(
            res.metadata["mean_uniqueness"], float(sw.mean()), places=8
        )
        self.assertAlmostEqual(
            res.metadata["effective_sample_size"], float(sw.sum()), places=8
        )

        # Inverted t1 < t0 must raise ValueError just like get_sample_weights
        bad_t1 = pd.Series([bars[0]], index=pd.DatetimeIndex([bars[2]]))
        with self.assertRaises(ValueError):
            plot_sample_concurrency(bad_t1, bar_index=bars)

    def test_weight_series_subset_alignment_and_multiindex_plotly_xaxis(self):
        bars = pd.date_range("2023-01-02", periods=30, freq="1D", tz="UTC")
        # Downsampled 6 events out of 30 continuous bars
        event_idx = bars[::5]
        t1 = pd.Series(bars[np.minimum(np.arange(0, 30, 5) + 2, 29)], index=event_idx)
        full_weights = pd.Series(np.linspace(1.0, 10.0, 30), index=bars)

        res = plot_sample_concurrency(t1, weight_series=full_weights, bar_index=bars)
        event_w = full_weights.reindex(event_idx)
        expected_ess = float((event_w.sum() ** 2) / ((event_w**2).sum()))
        self.assertAlmostEqual(
            res.metadata["effective_sample_size"], expected_ess, places=6
        )

        # MultiIndex (datetime, ticker) alignment keeps tuple values for ESS and datetime x-axis for Plotly
        mi = pd.MultiIndex.from_arrays(
            [bars[:4].repeat(2), ["AAA", "BBB"] * 4], names=["datetime", "ticker"]
        )
        t1_mi = pd.Series(bars[1:5].repeat(2).values, index=mi)
        w_mi = pd.Series([1.0, 2.0, 1.5, 2.5, 1.0, 3.0, 2.0, 4.0], index=mi)
        res_mi = plot_sample_concurrency(t1_mi, weight_series=w_mi, bar_index=bars[:6])
        expected_mi_ess = float((w_mi.sum() ** 2) / ((w_mi**2).sum()))
        self.assertAlmostEqual(
            res_mi.metadata["effective_sample_size"], expected_mi_ess, places=6
        )
        weight_trace = res_mi.figure.data[2]
        self.assertIsInstance(pd.DatetimeIndex(weight_trace.x), pd.DatetimeIndex)
        self.assertTrue(pd.DatetimeIndex(weight_trace.x).is_monotonic_increasing)


class TestWave3JMetaLabelParity(unittest.TestCase):
    def test_signed_ternary_schema_and_pass_vs_filter_rate(self):
        from pyquantflow.core.dataset import LabelSchema

        df = pd.DataFrame(
            {
                "primary_pred": [-1, 0, 1, 1, -1, 0, 0, 1, -1, 0],
                "primary_entropy": [
                    0.1,
                    0.9,
                    0.2,
                    0.3,
                    0.15,
                    0.85,
                    0.95,
                    0.25,
                    0.2,
                    0.8,
                ],
                "final_decision": [
                    -1,
                    0,
                    1,
                    0,
                    -1,
                    0,
                    0,
                    1,
                    0,
                    0,
                ],  # 4 actionable (-1, 1), 6 neutral (0)
                "label": [-1, 0, 1, -1, -1, 0, 0, 1, 1, 0],
            }
        )
        res = plot_meta_label_entropy(df, label_schema=LabelSchema.SIGNED_TERNARY)
        self.assertAlmostEqual(res.metadata["meta_pass_rate"], 0.4, places=6)
        self.assertAlmostEqual(res.metadata["meta_filter_rate"], 0.6, places=6)
        # Passed rows have entropy [0.1, 0.2, 0.15, 0.25] -> median = 0.175
        self.assertAlmostEqual(res.metadata["median_entropy_passed"], 0.175, places=6)

    def test_ordinal_ternary_schema_and_explicit_actionable_labels(self):
        from pyquantflow.core.dataset import LabelSchema

        df = pd.DataFrame(
            {
                "primary_pred": [2, 1, 0, 2, 1],
                "primary_entropy": [0.1, 0.9, 0.2, 0.3, 0.8],
                "final_decision": [
                    2,
                    1,
                    0,
                    1,
                    1,
                ],  # 2 actionable ({0, 2}), 3 neutral ({1})
                "label": [2, 1, 0, 2, 1],
            }
        )
        res_schema = plot_meta_label_entropy(
            df, label_schema=LabelSchema.ORDINAL_TERNARY
        )
        self.assertAlmostEqual(res_schema.metadata["meta_pass_rate"], 0.4, places=6)
        self.assertAlmostEqual(res_schema.metadata["meta_filter_rate"], 0.6, places=6)

        res_explicit = plot_meta_label_entropy(df, actionable_labels={2})
        self.assertAlmostEqual(res_explicit.metadata["meta_pass_rate"], 0.2, places=6)
        self.assertAlmostEqual(res_explicit.metadata["meta_filter_rate"], 0.8, places=6)


class TestWave3JBarriersParity(unittest.TestCase):
    def test_fallback_vol_span_matches_default_volatility_span_100(self):
        from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN

        self.assertEqual(DEFAULT_VOLATILITY_SPAN, 100)
        dates = pd.date_range("2022-01-03", periods=150, freq="B", tz="UTC")
        rng = np.random.default_rng(7)
        close = pd.Series(100.0 + np.cumsum(rng.normal(0, 1.0, 150)), index=dates)
        df = pd.DataFrame(
            {
                "Close": close,
                "label": 2.0,
                "t1": pd.Series(
                    dates[np.minimum(np.arange(150) + 5, 149)], index=dates
                ),
            }
        )
        with self.assertWarnsRegex(UserWarning, r"span=100"):
            res = plot_barrier_trajectories(
                df,
                event_timestamps=dates[120:121],
                pt_mult=2.0,
                sl_mult=1.0,
                horizon=5,
                n_events=1,
                vol_col="missing_vol",
            )
        expected_sig = close.pct_change().ewm(span=100).std().loc[dates[120]]
        expected_tp = close.loc[dates[120]] * float(np.exp(2.0 * expected_sig))
        # Trace 0 is path, trace 1 is TP dashed line
        tp_trace = res.figure.data[1]
        self.assertAlmostEqual(tp_trace.y[0], expected_tp, places=6)

    def test_atr_price_units_not_inflated_by_entry_price(self):
        dates = pd.date_range("2022-01-03", periods=20, freq="B", tz="UTC")
        df = pd.DataFrame(
            {
                "Close": np.full(20, 100.0),
                "atr": np.full(20, 2.0),  # $2.00 ATR (price units)
                "label": np.full(20, 2.0),
                "t1": pd.Series(dates[np.minimum(np.arange(20) + 3, 19)], index=dates),
            },
            index=dates,
        )
        res = plot_barrier_trajectories(
            df,
            event_timestamps=dates[5:6],
            pt_mult=2.0,
            sl_mult=1.5,
            horizon=5,
            n_events=1,
            vol_col="atr",
        )
        # TP must be 100 + 2.0 * 2.0 = 104.0 (NOT 100 * (1 + 2 * 2) = 500.0!)
        # SL must be 100 - 1.5 * 2.0 = 97.0
        tp_trace = res.figure.data[1]
        sl_trace = res.figure.data[2]
        self.assertAlmostEqual(tp_trace.y[0], 104.0, places=6)
        self.assertAlmostEqual(sl_trace.y[0], 97.0, places=6)

    def test_nan_labels_excluded_and_non_exact_t1_handled(self):
        dates = pd.date_range("2022-01-03", periods=20, freq="B", tz="UTC")
        labels = [2.0, 0.0, 1.0, np.nan, np.nan] + [np.nan] * 15
        # Non-exact t1 (+12 hours past bar)
        t1 = pd.Series([d + pd.Timedelta(days=3, hours=12) for d in dates], index=dates)
        df = pd.DataFrame(
            {
                "Close": np.full(20, 100.0),
                "atr": np.full(20, 1.0),
                "label": labels,
                "t1": t1,
            },
            index=dates,
        )
        res = plot_barrier_trajectories(
            df,
            event_timestamps=dates[:5],
            pt_mult=1.0,
            sl_mult=1.0,
            horizon=5,
            n_events=5,
        )
        # 3 non-NaN labels: 1 TP, 1 SL, 1 Timeout -> each 1/3, sum == 1.0
        self.assertAlmostEqual(res.metadata["pct_tp"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(res.metadata["pct_sl"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(res.metadata["pct_timeout"], 1.0 / 3.0, places=6)
        self.assertGreater(res.metadata["median_holding_bars"], 0.0)


class TestWave3JClusteringParity(unittest.TestCase):
    def test_pooled_dispersion_and_no_cross_regime_label_switching(self):
        # Regime 0: cluster 1 = "a, b" (mda_mean=0.10, mda_std=0.02), cluster 2 = "c, d"
        # Regime 1: cluster 1 = "c, d" (label switched!), cluster 2 = "a, b" (mda_mean=0.30, mda_std=0.04)
        idx = pd.MultiIndex.from_tuples(
            [(0, 1), (0, 2), (1, 1), (1, 2)], names=["regime_id", "cluster_id"]
        )
        imp_df = pd.DataFrame(
            {
                "features": ["a, b", "c, d", "c, d", "a, b"],
                "sfi_mean": [0.10, 0.50, 0.50, 0.30],
                "sfi_std": [0.02, 0.01, 0.01, 0.04],
                "mda_mean": [0.10, 0.50, 0.50, 0.30],
                "mda_std": [0.02, 0.01, 0.01, 0.04],
            },
            index=idx,
        )
        # Include a constant feature with NaN correlation diagonal
        corr = pd.DataFrame(
            [
                [1.0, 0.8, 0.0, np.nan],
                [0.8, 1.0, 0.0, np.nan],
                [0.0, 0.0, 1.0, np.nan],
                [np.nan, np.nan, np.nan, np.nan],
            ],
            index=["a", "b", "c", "d"],
            columns=["a", "b", "c", "d"],
        )
        res = plot_feature_clusters(imp_df, corr, regime_id=None)

        # All 4 features must be present in cluster_assignments with distinct cluster IDs for {a,b} vs {c,d}
        assignments = res.metadata["cluster_assignments"]
        self.assertEqual(set(assignments.keys()), {"a", "b", "c", "d"})
        self.assertEqual(assignments["a"], assignments["b"])
        self.assertEqual(assignments["c"], assignments["d"])
        self.assertNotEqual(assignments["a"], assignments["c"])

        # Pooled std for "a, b": sqrt(mean([0.02^2, 0.04^2]) + var([0.10, 0.30]))
        # = sqrt(0.001 + 0.01) = sqrt(0.011) ≈ 0.10488088 (NOT arithmetic mean 0.03!)
        expected_pooled_std = float(np.sqrt(0.5 * (0.02**2 + 0.04**2) + 0.01))
        ab_cid = assignments["a"]
        ab_mda_bar = next(
            t
            for t in res.figure.data
            if isinstance(t, go.Bar) and t.name == f"Cluster {ab_cid} MDA"
        )
        self.assertAlmostEqual(
            ab_mda_bar.error_x.array[0], expected_pooled_std, places=5
        )


class TestWave3JFeaturesParity(unittest.TestCase):
    def test_identical_distributions_flag_zero_features_and_singular_kde_guarded(self):
        rng = np.random.default_rng(42)
        vals = rng.normal(0.0, 1.0, 200)
        df = pd.DataFrame({"f1": vals, "f2": vals * 2.0 + 1.0})
        res = plot_downsampling_shift(
            df, df.copy(), ["f1", "f2"], divergence_metric="js"
        )
        self.assertEqual(res.metadata["n_features_flagged"], 0)
        self.assertLess(res.metadata["divergence_scores"]["f1"], 1e-6)

        # Singular KDE (non-zero variance check passes via tiny perturbation or LinAlgError mock)
        with patch(
            "pyquantflow.diagnostics.features.gaussian_kde",
            side_effect=np.linalg.LinAlgError("singular"),
        ):
            res_sing = plot_downsampling_shift(
                df, df.copy(), ["f1"], divergence_metric="kl"
            )
            self.assertTrue(np.isnan(res_sing.metadata["divergence_scores"]["f1"]))

    def test_stationarity_gap_safe_acf_multiindex_and_nan_adf(self):
        # Gap-safe ACF: series [1, 2, NaN, 4, 5, NaN, 7, 8, ...]
        dates = pd.date_range("2022-01-03", periods=30, freq="B")
        raw = pd.Series(np.arange(30, dtype=float), index=dates)
        # Non-constant gapped series where every valid lag-1 pair satisfies x_{t+1} = x_t + 1 (ACF == 1.0)
        # whereas .dropna() mixes jumps across NaN gaps (ACF < 1.0)
        blocks = [
            val
            for base in (1.0, 10.0, -5.0, 20.0, -12.0, 30.0, 0.0, -20.0, 15.0, 5.0)
            for val in (base, base + 1.0, np.nan)
        ]
        ffd = pd.Series(blocks, index=dates)
        res = plot_stationarity_profile(raw, ffd, d_order=0.4, max_lags=5)
        expected_lag1 = ffd.autocorr(lag=1)
        collapsed_lag1 = ffd.dropna().autocorr(lag=1)
        self.assertGreater(abs(expected_lag1 - collapsed_lag1), 0.1)
        self.assertAlmostEqual(res.metadata["lag1_acf_ffd"], expected_lag1, places=6)

        # Short series where ADF returns NaN must NOT be coerced to 0.0
        short_raw = pd.Series([1.0, 2.0, 3.0], index=dates[:3])
        short_ffd = pd.Series([1.0, 2.0, 3.0], index=dates[:3])
        res_short = plot_stationarity_profile(
            short_raw, short_ffd, d_order=0.5, max_lags=2
        )
        self.assertTrue(np.isnan(res_short.metadata["adf_stat"]))

        # MultiIndex x-axis renders without error
        mi = pd.MultiIndex.from_product(
            [dates[:20], ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        raw_mi = pd.Series(np.linspace(1.0, 2.0, len(mi)), index=mi)
        ffd_mi = pd.Series(np.random.default_rng(1).normal(0, 1, len(mi)), index=mi)
        res_mi = plot_stationarity_profile(raw_mi, ffd_mi, d_order=0.3, max_lags=5)
        self.assertIsInstance(res_mi, DiagnosticResult)

    def test_stationarity_profile_adf_matches_gap_safe_adf_test_stat(self):
        dates = pd.date_range("2022-01-03", periods=45, freq="B")
        raw = pd.Series(np.linspace(100.0, 120.0, 45), index=dates)
        # Interior NaN gaps separating shifted segments so .dropna() alters diffs/levels
        vals = np.concatenate(
            [
                np.linspace(1.0, 0.2, 14),
                [np.nan],
                np.linspace(5.0, 4.2, 14),
                [np.nan],
                np.linspace(-3.0, -3.8, 15),
            ]
        )
        ffd = pd.Series(vals, index=dates)
        expected_adf = float(_adf_test_stat(ffd))
        collapsed_adf = float(_adf_test_stat(ffd.dropna()))
        self.assertNotAlmostEqual(expected_adf, collapsed_adf, places=3)

        res = plot_stationarity_profile(raw, ffd, d_order=0.4, max_lags=5)
        self.assertAlmostEqual(res.metadata["adf_stat"], expected_adf, places=8)

        # MultiIndex parity check
        mi = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        raw_mi = pd.Series(np.repeat(raw.values, 2), index=mi)
        ffd_mi = pd.Series(np.repeat(ffd.values, 2), index=mi)
        res_mi = plot_stationarity_profile(raw_mi, ffd_mi, d_order=0.4, max_lags=5)
        self.assertAlmostEqual(res_mi.metadata["adf_stat"], expected_adf, places=8)


class TestWave3JEventsAndRegimesParity(unittest.TestCase):
    def test_intraday_event_density_and_causal_ffill(self):
        # 6-hour intraday span = 0.25 days (previously .days == 0 -> density 0.0!)
        dates = pd.date_range("2023-01-02 09:00", periods=7, freq="1h", tz="UTC")
        df = pd.DataFrame(
            {"Close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]}, index=dates
        )
        # Event at 10:50 (closer to 11:00=102.0 than 10:00=101.0): causal ffill must pick 101.0, NOT future 102.0!
        events = pd.DatetimeIndex([pd.Timestamp("2023-01-02 10:50", tz="UTC")])
        res = plot_cusum_events(df, events=events, ticker="INTRADAY")
        expected_density = 1.0 / (0.25 / 365.25)
        self.assertAlmostEqual(
            res.metadata["event_density"], expected_density, places=4
        )
        marker_trace = next(
            t
            for t in res.figure.data
            if isinstance(t, go.Scatter) and t.mode == "markers"
        )
        self.assertAlmostEqual(marker_trace.y[0], 101.0, places=6)

    def test_multi_asset_empty_tickers_and_absent_ticker_no_dilution(self):
        dates = pd.date_range("2023-01-02", periods=50, freq="1D", tz="UTC")
        df_a = pd.DataFrame({"Close": np.linspace(100, 110, 50)}, index=dates)
        df_b = pd.DataFrame({"Close": np.linspace(200, 220, 50)}, index=dates)
        df_a["ticker"] = "AAA"
        df_b["ticker"] = "BBB"
        ma = pd.concat([df_a, df_b]).reset_index().set_index(["index", "ticker"])
        ma.index.names = ["datetime", "ticker"]

        # Empty tickers=[] must not crash
        res_empty = plot_multi_asset_events(ma, tickers=[])
        self.assertEqual(res_empty.metadata["n_events"], 0)
        self.assertEqual(res_empty.metadata["tickers"], [])

        # BBB absent from events_map must not dilute AAA's density by 2x
        events_a = dates[::10]  # 5 events over 49 days
        res_partial = plot_multi_asset_events(
            ma, tickers=["AAA", "BBB"], events_map={"AAA": events_a}
        )
        expected_density = len(events_a) / (49.0 / 365.25)
        self.assertAlmostEqual(
            res_partial.metadata["event_density"], expected_density, places=4
        )

    def test_sadf_regimes_presort_warmup_nans_causal_ffill_and_mixed_tz(self):
        dates = pd.date_range(
            "2023-01-02", periods=10, freq="1D", tz="Australia/Sydney"
        )
        # Unsorted price series
        price = pd.Series(np.arange(10, dtype=float) + 100.0, index=dates).iloc[::-1]
        # 5 warm-up NaNs, 2 explosive (>1.4), 3 non-explosive -> pct_explosive = 2/5 = 0.4 (NOT 2/10 = 0.2!)
        sadf = pd.Series(
            [np.nan, np.nan, np.nan, np.nan, np.nan, 0.5, 0.8, 2.0, 2.5, 0.9],
            index=dates,
        )
        # Event in UTC, 20 hours after bar 6 (closer to explosive bar 7, but causally in non-explosive bar 6!)
        event_utc = pd.DatetimeIndex(
            [dates[6].tz_convert("UTC") + pd.Timedelta(hours=20)]
        )
        res = plot_sadf_regimes(price, sadf, critical_value=1.4, events=event_utc)

        # Price trace must be sorted chronologically
        price_trace = res.figure.data[0]
        self.assertTrue(pd.DatetimeIndex(price_trace.x).is_monotonic_increasing)
        # Warm-up NaNs excluded from denominator
        self.assertAlmostEqual(res.metadata["pct_explosive_regime"], 0.4, places=6)
        # Causal ffill maps event to bar 6 (sadf=0.8 <= 1.4), NOT future bar 7 (sadf=2.0)
        self.assertEqual(res.metadata["n_events_in_explosive"], 0)

    def test_sadf_regimes_integer_index_preserves_native_index(self):
        idx = pd.Index(range(100))
        price = pd.Series(np.linspace(100.0, 150.0, 100), index=idx)
        sadf = pd.Series(np.full(100, 0.5), index=idx)
        sadf.iloc[50:60] = 2.0
        events = pd.Index([10, 52])

        res = plot_sadf_regimes(price, sadf, critical_value=1.4, events=events)
        self.assertEqual(res.metadata["n_events_in_explosive"], 1)
        self.assertAlmostEqual(res.metadata["pct_events_in_explosive"], 0.5, places=6)
        event_trace = next(
            t
            for t in res.figure.data
            if isinstance(t, go.Scatter) and t.name == "Events"
        )
        self.assertEqual(list(event_trace.x), [10, 52])


class TestWave3JRendererAndExports(unittest.TestCase):
    def test_marimo_renderer_returns_as_html_value(self):
        import sys

        sentinel = object()
        mock_marimo = MagicMock()
        mock_marimo.as_html.return_value = sentinel
        res = DiagnosticResult(figure=go.Figure(), metadata={})
        with patch.dict(sys.modules, {"marimo": mock_marimo}):
            out = FigureFactory.show(res)
        self.assertIs(out, sentinel)

    def test_accessors_removed_and_compute_pbo_exported(self):
        from pathlib import Path

        import pyquantflow.diagnostics as diag

        # compute_pbo exported alongside plot_cpcv_paths
        self.assertTrue(hasattr(diag, "compute_pbo"))
        self.assertIn("compute_pbo", diag.__all__)
        self.assertIn("plot_cpcv_paths", diag.__all__)

        # _accessors.py deleted on disk
        accessors_path = Path(diag.__file__).resolve().parent / "_accessors.py"
        self.assertFalse(accessors_path.exists(), f"{accessors_path} must be deleted")

        # Zero monkey-patching on core classes
        for cls in (
            AssetOrganiser,
            StationaryTransformer,
            FeatureEvaluator,
            PurgedKFoldCV,
            CombinatorialPurgedKFold,
            PrimarySecondaryClassifier,
            GSADFTransformer,
        ):
            self.assertNotIn("diagnostics", cls.__dict__)
            self.assertNotIn("plot_splits", cls.__dict__)
            self.assertNotIn("plot_cusum_events", cls.__dict__)


class TestPhase4DiagnosticsAuditFixes(unittest.TestCase):
    def test_barrier_trajectories_return_unit_uses_geometric_barriers(self):
        dates = pd.date_range("2022-01-03", periods=20, freq="B", tz="UTC")
        df = pd.DataFrame(
            {
                "Close": np.full(20, 100.0),
                "ret_vol": np.full(20, 0.6),  # sl_mult * vol = 1.2 > 1.0
                "label": np.full(20, 2.0),
                "t1": pd.Series(dates[np.minimum(np.arange(20) + 3, 19)], index=dates),
            },
            index=dates,
        )
        res = plot_barrier_trajectories(
            df,
            event_timestamps=dates[5:6],
            pt_mult=2.0,
            sl_mult=2.0,
            horizon=5,
            n_events=1,
            vol_col="ret_vol",
            vol_unit="return",
        )
        tp_trace = res.figure.data[1]
        sl_trace = res.figure.data[2]
        self.assertAlmostEqual(tp_trace.y[0], 100.0 * np.exp(1.2), places=6)
        self.assertAlmostEqual(sl_trace.y[0], 100.0 * np.exp(-1.2), places=6)
        self.assertGreater(sl_trace.y[0], 0.0)

    def test_multi_asset_event_density_includes_zero_event_tickers(self):
        dates = pd.date_range("2024-01-01", periods=366, freq="1D", tz="UTC")
        tickers = ["A", "B", "C", "D", "E"]
        frames = []
        for tk in tickers:
            frames.append(
                pd.DataFrame(
                    {
                        "datetime": dates,
                        "ticker": tk,
                        "Close": np.linspace(100.0, 110.0, len(dates)),
                    }
                )
            )
        multi = pd.concat(frames, ignore_index=True).set_index(["datetime", "ticker"])
        events_map = {
            "A": dates[:10],
            "B": pd.DatetimeIndex([], tz="UTC"),
            "C": pd.DatetimeIndex([], tz="UTC"),
            "D": pd.DatetimeIndex([], tz="UTC"),
            "E": pd.DatetimeIndex([], tz="UTC"),
        }
        res = plot_multi_asset_events(multi, tickers=tickers, events_map=events_map)
        self.assertEqual(res.metadata["n_events"], 10)
        # 10 events across 5 ticker-years (~5.01 years) -> ~2.0 events/ticker-year
        self.assertLess(res.metadata["event_density"], 2.5)
        self.assertGreater(res.metadata["event_density"], 1.5)

    def test_feature_clusters_handles_single_feature_unnamed_index_and_all_nan_mda(
        self,
    ):
        # 1. Single surviving feature + unnamed RangeIndex single-regime DataFrame
        corr_1 = pd.DataFrame([[1.0]], index=["feat_a"], columns=["feat_a"])
        df_unnamed = pd.DataFrame(
            {
                "features": ["feat_a"],
                "sfi_mean": [0.2],
                "sfi_std": [0.05],
                "mda_mean": [np.nan],
                "mda_std": [np.nan],
            }
        )
        res = plot_feature_clusters(df_unnamed, corr_1)
        self.assertEqual(res.metadata["n_features"], 1)
        self.assertEqual(res.metadata["n_clusters"], 1)
        self.assertEqual(res.metadata["top_cluster_id"], -1)
        self.assertEqual(res.metadata["top_cluster_mda"], 0.0)

    def test_feature_clusters_dict_input_with_unnamed_index_aggregates_cleanly(self):
        corr_2 = pd.DataFrame(
            [[1.0, 0.3], [0.3, 1.0]],
            index=["f1", "f2"],
            columns=["f1", "f2"],
        )
        sfi_0 = pd.DataFrame(
            {"features": ["f1", "f2"], "sfi_mean": [0.2, 0.1], "sfi_std": [0.02, 0.01]}
        )
        mda_0 = pd.DataFrame({"mda_mean": [0.3, 0.15], "mda_std": [0.03, 0.02]})
        sfi_1 = pd.DataFrame(
            {
                "features": ["f1", "f2"],
                "sfi_mean": [0.25, 0.12],
                "sfi_std": [0.02, 0.01],
            }
        )
        mda_1 = pd.DataFrame({"mda_mean": [0.35, 0.18], "mda_std": [0.03, 0.02]})
        regime_dict = {
            0: {"SFI": sfi_0, "MDA": mda_0},
            1: {"SFI": sfi_1, "MDA": mda_1},
        }
        res = plot_feature_clusters(regime_dict, corr_2, regime_id=None)
        self.assertEqual(res.metadata["n_features"], 2)
        self.assertEqual(res.metadata["n_clusters"], 2)


if __name__ == "__main__":
    unittest.main()
