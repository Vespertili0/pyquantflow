import inspect
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.features.dualgatepipeline import DualGatePipelineFactory
from pyquantflow.data.labels.factory import TrendScanningLabelFactory
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.feature_evaluation import FeatureEvaluator

pytestmark = pytest.mark.offline


def _make_offline_daily_map(
    n: int = 300,
    tz: str = "Australia/Sydney",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2023-01-01", periods=n, freq="1D", tz=tz)
    daily_map: dict[str, pd.DataFrame] = {}

    for ticker in ["AAPL", "MSFT"]:
        returns = rng.normal(0.0005, 0.01, n)
        close = 100.0 * np.cumprod(1.0 + returns)
        high = close * (1.0 + np.abs(rng.normal(0.0, 0.005, n)))
        low = close * (1.0 - np.abs(rng.normal(0.0, 0.005, n)))
        open_ = (high + low) / 2.0
        volume = rng.integers(1000, 100000, n).astype(float)

        df = pd.DataFrame(
            {
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": volume,
                "feat1": rng.standard_normal(n).cumsum(),
                "feat2": rng.standard_normal(n),
            },
            index=dates,
        )
        df.index.name = "datetime"
        daily_map[ticker] = df

    return daily_map


class TestDualGatePipeline(unittest.TestCase):
    """Offline tests verifying DualGatePipelineFactory orchestration, UTC alignment, and leakage removal."""

    def setUp(self):
        self.clean_daily_map = _make_offline_daily_map(n=300, tz="UTC", seed=42)

    def test_dual_gate_pipeline_execution_normalises_to_utc(self):
        """Verify pipeline normalises mixed/non-UTC panels to canonical UTC."""
        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )

        ao = AssetOrganiser(
            data_map=self.clean_daily_map,
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )

        evaluator = FeatureEvaluator(
            features=["feat1", "feat2"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )

        factory = DualGatePipelineFactory(
            price_col="Close",
            filter_col="Close",
        )

        ao, importance_df = factory.execute(
            organiser=ao,
            evaluator=evaluator,
            target_events_train=80,
            target_labels=["label", "t1", "weight"],
        )

        self.assertIsNotNone(ao.multi_asset)
        self.assertEqual(ao.multi_asset.index.names, ["datetime", "ticker"])
        self.assertEqual(
            str(ao.multi_asset.index.get_level_values("datetime").tz),
            "UTC",
        )

        self.assertIn("label", ao.multi_asset.columns)
        self.assertIn("t1", ao.multi_asset.columns)
        self.assertIn("weight", ao.multi_asset.columns)
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            self.assertIn(col, ao.multi_asset.columns)

        self.assertIsNotNone(importance_df)
        self.assertFalse(importance_df.empty)

    def test_dual_gate_pipeline_with_precomputed_indicators(self):
        """Verify pipeline executes with pre-computed FFD and SADF indicators under UTC."""
        from pyquantflow.data.features.indicator import FRACTIONAL_DIFF, SADF_JAX

        for df in self.clean_daily_map.values():
            df["ffd_close"] = FRACTIONAL_DIFF(df["Close"], d=0.4, thres=1e-2)
            df["sadf_close"] = SADF_JAX(df["Close"], min_length=20)

        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )

        ao = AssetOrganiser(
            data_map=self.clean_daily_map,
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )

        evaluator = FeatureEvaluator(
            features=["feat1", "feat2", "ffd_close", "sadf_close"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )

        factory = DualGatePipelineFactory(
            price_col="Close",
            filter_col="Close",
        )

        ao, importance_df = factory.execute(
            organiser=ao,
            evaluator=evaluator,
            target_events_train=80,
            target_labels=["label", "t1", "weight"],
        )

        self.assertIsNotNone(ao.multi_asset)
        self.assertEqual(ao.multi_asset.index.names, ["datetime", "ticker"])
        self.assertEqual(
            str(ao.multi_asset.index.get_level_values("datetime").tz),
            "UTC",
        )
        self.assertIn("ffd_close", ao.multi_asset.columns)
        self.assertIn("sadf_close", ao.multi_asset.columns)
        self.assertIsNotNone(importance_df)

    def test_dualgatepipeline_default_target_labels(self):
        """Verify DualGatePipelineFactory.execute defaults target_labels to None."""
        factory = DualGatePipelineFactory()
        sig = inspect.signature(factory.execute)
        self.assertIsNone(sig.parameters["target_labels"].default)

    def test_dualgate_purges_t1_overlapping_cutoff_from_gate2(self):
        """Gate 2 evaluation must strictly purge rows with dt >= cutoff OR t1 >= cutoff."""
        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 25],
            bins=[-2.0, 2.0],
        )
        cutoff = "2023-06-01"
        ao = AssetOrganiser(
            data_map=self.clean_daily_map,
            cutoff_date=cutoff,
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )
        evaluator = FeatureEvaluator(
            features=["feat1", "feat2"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )
        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")

        captured_dfs: list[pd.DataFrame] = []
        orig_eval = evaluator.evaluate_importance

        def _spy_eval(*args, **kwargs):
            df_arg = kwargs.get("df", args[0] if args else None)
            captured_dfs.append(df_arg.copy())
            return orig_eval(*args, **kwargs)

        with patch.object(evaluator, "evaluate_importance", side_effect=_spy_eval):
            factory.execute(
                organiser=ao,
                evaluator=evaluator,
                target_events_train=80,
            )

        self.assertEqual(len(captured_dfs), 1)
        eval_df = captured_dfs[0]
        cutoff_ts = pd.Timestamp(cutoff, tz="UTC")
        dt_vals = pd.to_datetime(eval_df.index.get_level_values("datetime"), utc=True)
        t1_vals = pd.to_datetime(eval_df["t1"], utc=True)
        self.assertTrue((dt_vals < cutoff_ts).all())
        self.assertTrue((t1_vals < cutoff_ts).all())

    def test_dualgate_fails_fast_on_empty_purged_train(self):
        """Empty purged training partition must raise ValueError instead of falling back to full panel."""
        label_factory = TrendScanningLabelFactory(
            windows=[10, 20],
            bins=[-2.0, 2.0],
        )
        # Cutoff right after start so no label horizon t1 finishes before cutoff
        ao = AssetOrganiser(
            data_map=self.clean_daily_map,
            cutoff_date="2023-01-05",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )
        evaluator = FeatureEvaluator(
            features=["feat1", "feat2"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )
        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")

        with self.assertRaises(ValueError):
            factory.execute(
                organiser=ao,
                evaluator=evaluator,
                target_events_train=50,
            )

    def test_dualgate_resolves_target_labels_dynamically_and_rejects_contradictory_flags(
        self,
    ):
        """Verify dynamic target_labels resolution and log_loss flag consistency checks."""
        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )
        ao = AssetOrganiser(
            data_map=self.clean_daily_map,
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="custom_w",
            label_factory=label_factory,
        )
        evaluator = FeatureEvaluator(
            features=["feat1", "feat2"],
            target_col="label",
            weight_col="custom_w",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )
        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")

        # Contradictory flags for default log_loss must raise ValueError
        with self.assertRaises(ValueError):
            factory.execute(
                organiser=ao,
                evaluator=evaluator,
                target_events_train=80,
                needs_proba=False,
            )

        with self.assertRaises(ValueError):
            factory.execute(
                organiser=ao,
                evaluator=evaluator,
                target_events_train=80,
                greater_is_better=True,
            )

        # Valid execution with target_labels=None resolves ["label", "t1", "custom_w"] dynamically
        ao_out, imp_df = factory.execute(
            organiser=ao,
            evaluator=evaluator,
            target_events_train=80,
            target_labels=None,
        )
        self.assertIn("custom_w", ao_out.multi_asset.columns)
        self.assertIsNotNone(imp_df)

    def test_dualgate_passes_selected_features_and_preserves_original_features(self):
        """Gate 1 pruned features must not enter Gate 2 and evaluator.features must stay unmutated."""
        for df in self.clean_daily_map.values():
            df["const_drop"] = 42.0

        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )
        ao1 = AssetOrganiser(
            data_map={k: v.copy() for k, v in self.clean_daily_map.items()},
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )
        ao2 = AssetOrganiser(
            data_map={k: v.copy() for k, v in self.clean_daily_map.items()},
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )

        ev1 = FeatureEvaluator(
            features=["feat1", "const_drop"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=0.05,
        )
        ev2 = FeatureEvaluator(
            features=["feat1", "const_drop"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=0.05,
        )

        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")
        ao1, imp1 = factory.execute(
            organiser=ao1, evaluator=ev1, target_events_train=80
        )
        ao2, imp2 = factory.execute(
            organiser=ao2, evaluator=ev2, target_events_train=80
        )

        self.assertEqual(ev1.features, ["feat1", "const_drop"])
        self.assertEqual(ev1.selected_features_, ["feat1"])
        self.assertNotIn("const_drop", ao1.multi_asset.columns)
        self.assertNotIn("const_drop", " ".join(imp1["features"].astype(str).tolist()))
        pd.testing.assert_frame_equal(imp1, imp2)

    def test_gate2_forwards_t1_when_evaluator_t1_col_is_none(self):
        """DualGatePipelineFactory must forward resolved_t1 to Gate 2 even when evaluator.t1_col is None."""
        from pyquantflow.data.labels import TrendScanningLabelFactory

        observed_t1_in_cv: list[bool] = []

        class SpyPurgedCV(PurgedKFoldCV):
            def split(self, X, y=None, groups=None, t1=None):
                observed_t1_in_cv.append(t1 is not None)
                return super().split(X, y=y, groups=groups, t1=t1)

        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )
        ao = AssetOrganiser(
            data_map={k: v.copy() for k, v in self.clean_daily_map.items()},
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )
        ev = FeatureEvaluator(
            features=["feat1"],
            target_col="label",
            weight_col="weight",
            t1_col=None,
            cv=SpyPurgedCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=0.05,
        )
        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")
        factory.execute(organiser=ao, evaluator=ev, target_events_train=80, t1_col="t1")
        self.assertTrue(observed_t1_in_cv)
        self.assertTrue(all(observed_t1_in_cv))

    def test_gate2_forwards_track_a_weights_when_evaluator_weight_col_is_none(self):
        """Track A weights must be re-attached and forwarded to Gate 2 even if evaluator.weight_col is None."""
        from sklearn.base import BaseEstimator, ClassifierMixin

        captured_eval_calls: list[tuple[pd.DataFrame, str | None]] = []
        captured_fit_sw: list[np.ndarray | None] = []

        class SpyProbClassifier(ClassifierMixin, BaseEstimator):
            def fit(self, X, y, sample_weight=None):
                captured_fit_sw.append(
                    None
                    if sample_weight is None
                    else np.asarray(sample_weight, dtype=float)
                )
                self.classes_ = np.sort(np.unique(y))
                return self

            def predict_proba(self, X):
                n = len(X)
                k = len(self.classes_)
                return np.full((n, k), 1.0 / k, dtype=float)

        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )
        ao = AssetOrganiser(
            data_map={k: v.copy() for k, v in self.clean_daily_map.items()},
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )
        ev = FeatureEvaluator(
            features=["feat1"],
            target_col="label",
            weight_col=None,
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )
        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")
        orig_eval = ev.evaluate_importance

        def _spy_eval(*args, **kwargs):
            df_arg = kwargs.get("df", args[0] if args else None)
            captured_eval_calls.append((df_arg.copy(), kwargs.get("weight_col")))
            return orig_eval(*args, **kwargs)

        with patch.object(ev, "evaluate_importance", side_effect=_spy_eval):
            factory.execute(
                organiser=ao,
                evaluator=ev,
                target_events_train=80,
                estimator=SpyProbClassifier(),
                balance_classes=False,
            )

        self.assertEqual(len(captured_eval_calls), 1)
        eval_df, passed_weight_col = captured_eval_calls[0]
        self.assertIn("weight", eval_df.columns)
        self.assertEqual(passed_weight_col, "weight")
        self.assertTrue(captured_fit_sw)
        self.assertTrue(all(sw is not None for sw in captured_fit_sw))
        self.assertTrue(any(np.std(sw) > 0.0 for sw in captured_fit_sw))

    def test_execute_forwards_resolved_t1_to_build_learning_pipeline(self):
        """DualGatePipelineFactory must forward resolved_t1 (from evaluator.t1_col) to build_learning_pipeline."""
        label_factory = TrendScanningLabelFactory(
            windows=[5, 10, 20],
            bins=[-2.0, 2.0],
        )
        ao = AssetOrganiser(
            data_map={k: v.copy() for k, v in self.clean_daily_map.items()},
            cutoff_date="2023-07-01",
            target_features=["label"],
            weight_col="weight",
            label_factory=label_factory,
        )
        ev = FeatureEvaluator(
            features=["feat1"],
            target_col="label",
            weight_col="weight",
            t1_col="t1",
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.01),
            ffd_thres=1e-2,
            memory_threshold=-1.0,
        )
        factory = DualGatePipelineFactory(price_col="Close", filter_col="Close")
        orig_build = ao.build_learning_pipeline
        seen_t1_args: list[str | None] = []

        def _spy_build(*args, **kwargs):
            seen_t1_args.append(kwargs.get("t1_col"))
            return orig_build(*args, **kwargs)

        with patch.object(ao, "build_learning_pipeline", side_effect=_spy_build):
            factory.execute(
                organiser=ao,
                evaluator=ev,
                target_events_train=80,
                t1_col=None,
            )

        self.assertEqual(seen_t1_args, ["t1"])


if __name__ == "__main__":
    unittest.main()
