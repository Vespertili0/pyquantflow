"""Offline unit tests for ``pyquantflow.model.manager``."""

from __future__ import annotations

import functools
import importlib
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, fbeta_score, log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pyquantflow.core import LabelSchema, QuantDataset, TrainTestSplit
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.manager import (
    BaseModelEngine,
    ClassifierEngine,
    PipelineResult,
)
from pyquantflow.model.training import HyperparameterOptimiser
from tests import oracles

pytestmark = pytest.mark.offline
optuna.logging.set_verbosity(optuna.logging.WARNING)


class _NoProbaEstimator(BaseEstimator, ClassifierMixin):
    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class _CallableMetric:
    def __call__(self, y_true, y_pred):
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


class TestBaseModelEngine(unittest.TestCase):
    def test_abstract_method_validate_enforcement(self):
        class DummyModelEngine(BaseModelEngine):
            def register_mlflow_evaluation(
                self,
                model,
                params,
                metrics,
                experiment_name=None,
                run_name=None,
            ):
                pass

        with self.assertRaisesRegex(
            TypeError, "Can't instantiate abstract class DummyModelEngine.*validate"
        ):
            DummyModelEngine()


class TestClassifierEngineMockMLFlowError(unittest.TestCase):
    def test_mlflow_import_error(self):
        orig_mod = sys.modules.pop("pyquantflow.model.manager", None)

        old_mlflow = sys.modules.get("mlflow", None)
        sys.modules["mlflow"] = None  # type: ignore[assignment]

        try:
            with self.assertLogs("pyquantflow.model.manager", level="WARNING") as cm:
                importlib.import_module("pyquantflow.model.manager")

            self.assertTrue(any("mlflow not found" in log for log in cm.output))
        finally:
            if old_mlflow is not None:
                sys.modules["mlflow"] = old_mlflow
            else:
                sys.modules.pop("mlflow", None)

            if orig_mod is not None:
                sys.modules["pyquantflow.model.manager"] = orig_mod
            elif "pyquantflow.model.manager" in sys.modules:
                importlib.reload(sys.modules["pyquantflow.model.manager"])


class TestClassifierEngineHardening:
    @staticmethod
    def _make_split() -> TrainTestSplit:
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=45).binary
        cutoff = pd.Timestamp("2023-02-01", tz="UTC")
        dt = ds.X.index.get_level_values("datetime")
        train_mask = np.asarray((dt < cutoff) & (ds.t1 < cutoff))
        test_mask = np.asarray(dt >= cutoff)
        return TrainTestSplit(
            train=ds.iloc[train_mask],
            test=ds.iloc[test_mask],
            cutoff_date=cutoff,
        )

    def test_validate_partial_and_callable_metrics_no_name_crash(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=15).binary
        model = LogisticRegression().fit(ds.X, ds.y)
        engine = ClassifierEngine(HyperparameterOptimiser("val_test"))

        partial_metric = functools.partial(fbeta_score, beta=0.5, zero_division=0)
        res_partial = engine.validate(model, ds.X, ds.y, metric=partial_metric)
        assert "fbeta_score" in res_partial
        assert np.isfinite(res_partial["fbeta_score"])

        res_callable = engine.validate(model, ds.X, ds.y, metric=_CallableMetric())
        assert "_CallableMetric" in res_callable
        assert np.isfinite(res_callable["_CallableMetric"])

    def test_validate_needs_proba_and_sample_weight_enforcement(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=15).binary
        no_proba = _NoProbaEstimator().fit(ds.X, ds.y)
        engine = ClassifierEngine(HyperparameterOptimiser("val_err"))

        with pytest.raises(TypeError, match="predict_proba"):
            engine.validate(no_proba, ds.X, ds.y, needs_proba=True)

        with pytest.warns(UserWarning, match="sample_weight"):
            engine.validate(
                no_proba,
                ds.X,
                ds.y,
                metric=_CallableMetric(),
                sample_weight=ds.sample_weight.to_numpy(),
            )

    def test_run_pipeline_with_train_test_split_returns_pipeline_result(self):
        split = self._make_split()
        cv = PurgedKFoldCV(n_splits=3, t1=None, embargo_pct=0.0)
        engine = ClassifierEngine(HyperparameterOptimiser("split_pipe"))

        with patch.object(engine, "register_mlflow_evaluation") as mock_reg:
            result = engine.run_pipeline(
                split,
                model_factory=lambda t: LogisticRegression(
                    C=t.suggest_float("C", 0.1, 1.0)
                ),
                cv=cv,
                metric=accuracy_score,
                n_trials=2,
            )

        assert isinstance(result, PipelineResult)
        assert result.best_estimator is engine.best_estimator_
        assert isinstance(result.best_params, dict)
        assert np.isfinite(result.best_cv_score)
        assert "accuracy_score" in result.validation_metrics
        assert isinstance(result.study, optuna.Study)
        assert cv.t1 is None
        mock_reg.assert_called_once()

    def test_run_pipeline_accepts_split_kwarg_and_legacy_kwargs(self):
        split = self._make_split()
        cv = PurgedKFoldCV(n_splits=2, t1=None, embargo_pct=0.0)
        engine = ClassifierEngine(HyperparameterOptimiser("split_kw"))

        with patch.object(engine, "register_mlflow_evaluation"):
            res_kw = engine.run_pipeline(
                split=split,
                model_factory=lambda _t: DummyClassifier(strategy="most_frequent"),
                cv=cv,
                metric=accuracy_score,
                n_trials=1,
            )
        assert isinstance(res_kw, PipelineResult)

        # Legacy **payload calling pattern
        train_df = split.train.X.copy()
        train_df["t1"] = split.train.t1
        train_df["weight"] = split.train.sample_weight
        test_df = split.test.X.copy()
        test_df["t1"] = split.test.t1
        test_df["weight"] = split.test.sample_weight

        engine_legacy = ClassifierEngine(HyperparameterOptimiser("legacy_kw"))
        with patch.object(engine_legacy, "register_mlflow_evaluation"):
            res_leg = engine_legacy.run_pipeline(
                X_train=train_df,
                y_train=split.train.y,
                X_test=test_df,
                y_test=split.test.y,
                features=list(split.train.feature_names),
                model_factory=lambda _t: DummyClassifier(strategy="most_frequent"),
                cv=cv,
                weight_col="weight",
                t1_col="t1",
                metric=accuracy_score,
                n_trials=1,
            )
        assert isinstance(res_leg, PipelineResult)
        assert cv.t1 is None

    def test_run_pipeline_all_pruned_study_raises_gracefully(self):
        split = self._make_split()
        cv = PurgedKFoldCV(n_splits=2, embargo_pct=0.0)

        def _always_prune(_trial):
            raise optuna.exceptions.TrialPruned()

        engine = ClassifierEngine(HyperparameterOptimiser("pruned_study"))
        with pytest.raises(RuntimeError, match="pruned|completed"):
            engine.run_pipeline(
                split,
                model_factory=_always_prune,
                cv=cv,
                n_trials=2,
            )

    def test_register_mlflow_evaluation_index_safe_trusted_types_and_safe_explainer(
        self,
    ):
        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        X_np = np.arange(20, dtype=float).reshape(10, 2)
        y_dt = pd.Series([0, 1] * 5, index=dates, name="target")
        model = LogisticRegression().fit(X_np, y_dt)

        engine = ClassifierEngine(HyperparameterOptimiser("mlflow_reg"))

        captured: dict = {}
        fake_mlflow = MagicMock()
        fake_model_info = MagicMock()
        fake_model_info.model_uri = "models:/test/1"

        def _capture_log_model(*args, **kwargs):
            captured["skops_trusted_types"] = kwargs.get("skops_trusted_types")
            return fake_model_info

        def _capture_evaluate(uri, eval_data, **kwargs):
            captured["eval_data"] = eval_data.copy()
            captured["evaluator_config"] = kwargs.get("evaluator_config")
            return MagicMock()

        fake_mlflow.sklearn.log_model.side_effect = _capture_log_model
        fake_mlflow.models.evaluate.side_effect = _capture_evaluate

        with (
            patch("pyquantflow.model.manager.mlflow", fake_mlflow),
            patch("pyquantflow.model.manager.infer_signature", return_value=None),
        ):
            engine.register_mlflow_evaluation(
                model=model,
                params={"C": 1.0},
                metrics={"f1_score": 0.8},
                experiment_name="exp",
                run_name="run",
                X=X_np,
                y=y_dt,
            )

        # Index-safe: no NaNs when X is ndarray (RangeIndex) and y has DatetimeIndex
        assert "eval_data" in captured
        assert captured["eval_data"]["label"].notna().all()
        np.testing.assert_array_equal(
            captured["eval_data"]["label"].to_numpy(), y_dt.to_numpy()
        )

        # Safe default explainer_config (no O(2^p) exact SHAP by default)
        assert captured["evaluator_config"]["log_explainer"] is False
        assert captured["evaluator_config"].get("explainer_type") != "exact"

        # Custom classifiers included in skops_trusted_types
        trusted = captured["skops_trusted_types"]
        assert "pyquantflow.model.classifier.PrimarySecondaryClassifier" in trusted
        assert "pyquantflow.model.classifier.IchimokuBaselineClassifier" in trusted

    def test_validate_multiclass_missing_class_preserves_full_probability_simplex(self):
        rng = np.random.default_rng(7)
        X_tr = pd.DataFrame(
            {"f1": rng.normal(size=30), "f2": rng.normal(size=30)},
        )
        y_tr = pd.Series([0, 1, 2] * 10, name="target")
        model = LogisticRegression(max_iter=200).fit(X_tr, y_tr)

        X_te = pd.DataFrame(
            {"f1": rng.normal(size=6), "f2": rng.normal(size=6)},
        )
        # Hold-out omits class 1 (Timeout) entirely
        y_te = pd.Series([0, 2, 0, 2, 0, 2], name="target")

        engine = ClassifierEngine(HyperparameterOptimiser("val_missing_cls"))
        res = engine.validate(model, X_te, y_te, metric=log_loss, needs_proba=True)

        expected = float(
            log_loss(y_te, model.predict_proba(X_te), labels=model.classes_)
        )
        assert res["log_loss"] == pytest.approx(expected)

        # QuantDataset with ORDINAL_TERNARY schema when model only saw [0, 2]
        y_tr_partial = pd.Series([0, 2] * 10, name="target")
        X_tr_partial = X_tr.iloc[:20]
        partial_model = LogisticRegression(max_iter=200).fit(X_tr_partial, y_tr_partial)
        ds_te = QuantDataset(
            X=X_te,
            y=y_te,
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        res_ds = engine.validate(
            partial_model, ds_te, metric=log_loss, needs_proba=True
        )
        raw_p = partial_model.predict_proba(X_te)
        expected_3col = np.column_stack([raw_p[:, 0], np.zeros(len(X_te)), raw_p[:, 1]])
        expected_ds = float(log_loss(y_te, expected_3col, labels=[0, 1, 2]))
        assert res_ds["log_loss"] == pytest.approx(expected_ds)

    def test_validate_single_class_y_test_with_log_loss_multiclass_and_binary(self):
        rng = np.random.default_rng(11)
        X_tr = pd.DataFrame({"f1": rng.normal(size=30), "f2": rng.normal(size=30)})
        X_te = pd.DataFrame({"f1": rng.normal(size=4), "f2": rng.normal(size=4)})
        engine = ClassifierEngine(HyperparameterOptimiser("val_single_cls"))

        # Multiclass model evaluated on single-class [0]
        y_tr_multi = pd.Series([0, 1, 2] * 10, name="target")
        multi_model = LogisticRegression(max_iter=200).fit(X_tr, y_tr_multi)
        y_te_single = pd.Series([0, 0, 0, 0], name="target")

        res_multi = engine.validate(
            multi_model, X_te, y_te_single, metric=log_loss, needs_proba=True
        )
        expected_multi = float(
            log_loss(y_te_single, multi_model.predict_proba(X_te), labels=[0, 1, 2])
        )
        assert np.isfinite(res_multi["log_loss"])
        assert res_multi["log_loss"] == pytest.approx(expected_multi)

        # Binary model evaluated on single-class [0]
        y_tr_bin = pd.Series([0, 1] * 15, name="target")
        bin_model = LogisticRegression(max_iter=200).fit(X_tr, y_tr_bin)
        res_bin = engine.validate(
            bin_model, X_te, y_te_single, metric=log_loss, needs_proba=True
        )
        expected_bin = float(
            log_loss(y_te_single, bin_model.predict_proba(X_te)[:, 1], labels=[0, 1])
        )
        assert np.isfinite(res_bin["log_loss"])
        assert res_bin["log_loss"] == pytest.approx(expected_bin)

    def test_validate_binary_non_zero_one_classes_log_loss_matches_sklearn(self):
        X = pd.DataFrame({"f1": [-2.0, -1.0, 1.0, 2.0]})
        y = pd.Series([1, 1, 2, 2], name="target")
        model = LogisticRegression().fit(X, y)

        engine = ClassifierEngine(HyperparameterOptimiser("val_bin_12"))
        res = engine.validate(model, X, y, metric=log_loss, needs_proba=True)
        expected = float(log_loss(y, model.predict_proba(X), labels=[1, 2]))
        assert res["log_loss"] == pytest.approx(expected)

    def test_register_mlflow_evaluation_sets_label_list_for_missing_holdout_class(
        self, tmp_path, monkeypatch
    ):
        import mlflow

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        rng = np.random.default_rng(19)
        X_tr = pd.DataFrame({"f1": rng.normal(size=30), "f2": rng.normal(size=30)})
        y_tr = pd.Series([0, 1, 2] * 10, name="label")
        model = LogisticRegression(max_iter=200).fit(X_tr, y_tr)

        # Hold-out omits class 1 entirely (only [0, 2] present in y_te)
        X_te = pd.DataFrame({"f1": rng.normal(size=10), "f2": rng.normal(size=10)})
        y_te = pd.Series([0, 2] * 5, name="label")

        engine = ClassifierEngine(HyperparameterOptimiser("mlflow_missing_cls"))
        prev_uri = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
        try:
            engine.register_mlflow_evaluation(
                model=model,
                params={"max_iter": 200},
                metrics={"log_loss": 0.5},
                experiment_name="missing_cls_exp",
                run_name="missing_cls_run",
                X=X_te,
                y=y_te,
            )
            runs = mlflow.search_runs(experiment_names=["missing_cls_exp"])
            assert len(runs) == 1
            assert runs.iloc[0]["metrics.log_loss"] == pytest.approx(0.5)
        finally:
            mlflow.set_tracking_uri(prev_uri)


@pytest.mark.offline
def test_classifier_engine_weight_free_pipeline_warns_instead_of_crashing():
    ds = oracles.oracle_d_two_ticker_label_schemas(n_days=30).binary
    split = TrainTestSplit(
        train=ds.iloc[:40],
        test=ds.iloc[40:],
        cutoff_date=ds.timestamps.max(),
    )
    engine = ClassifierEngine(HyperparameterOptimiser("engine_knn_sw_warn"))
    with pytest.warns(UserWarning, match="sample_weight"):
        res = engine.run_pipeline(
            split=split,
            model_factory=lambda _t: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(n_neighbors=3)),
                ]
            ),
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            n_trials=1,
        )
    assert isinstance(res, PipelineResult)
    assert "accuracy" in res.validation_metrics
