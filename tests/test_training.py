"""Offline unit and property tests for ``pyquantflow.model.training``."""

from __future__ import annotations

import warnings
from typing import ClassVar

import numpy as np
import optuna
import pandas as pd
import pytest
from hypothesis import given, settings
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pyquantflow.core import LabelSchema, QuantDataset
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.training import (
    HyperparameterOptimiser,
    _build_sample_weight_fit_params,
)
from tests import oracles
from tests.strategies import quant_dataset_strategy

pytestmark = pytest.mark.offline
optuna.logging.set_verbosity(optuna.logging.WARNING)


class _StatefulLeakageProbe(BaseEstimator, ClassifierMixin):
    """Detects whether the optimiser clones the estimator per fold."""

    shared_fit_counts: ClassVar[list[int]] = []

    def __init__(self, marker: int = 0) -> None:
        self.marker = marker

    def fit(self, X, y, sample_weight=None):
        prior = getattr(self, "_fold_calls", 0)
        self._fold_calls = prior + 1
        _StatefulLeakageProbe.shared_fit_counts.append(self._fold_calls)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])

    def predict_proba(self, X):
        return np.tile([1.0 / len(self.classes_)], (len(X), len(self.classes_)))


class _NoProbaEstimator(BaseEstimator, ClassifierMixin):
    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class TestHyperparameterOptimiser:
    def test_clones_model_per_cv_fold(self):
        _StatefulLeakageProbe.shared_fit_counts = []
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=20).binary
        cv = PurgedKFoldCV(n_splits=3, embargo_pct=0.0)
        opt = HyperparameterOptimiser(study_name="clone_test")
        opt.run(
            ds,
            model_factory=lambda _t: _StatefulLeakageProbe(),
            cv=cv,
            metric=accuracy_score,
            n_trials=1,
        )
        # Every single fold must see _fold_calls == 1 (fresh clone!)
        assert _StatefulLeakageProbe.shared_fit_counts == [1, 1, 1]

    def test_accepts_quant_dataset_and_passes_t1_without_mutating_cv(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=25).binary
        cv = PurgedKFoldCV(n_splits=3, t1=None, embargo_pct=0.0)

        opt = HyperparameterOptimiser(study_name="qd_t1_test")
        study = opt.run(
            ds,
            model_factory=lambda t: LogisticRegression(
                C=t.suggest_float("C", 0.1, 1.0)
            ),
            cv=cv,
            metric=accuracy_score,
            n_trials=2,
        )
        assert len(study.trials) == 2
        assert cv.t1 is None

    def test_legacy_dataframe_with_t1_col_does_not_mutate_cv(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=25).binary
        df = ds.X.copy()
        df["t1"] = ds.t1
        df["weight"] = ds.sample_weight
        cv = PurgedKFoldCV(n_splits=3, t1=None, embargo_pct=0.0)

        opt = HyperparameterOptimiser(study_name="legacy_t1_test")
        study = opt.run(
            df,
            ds.y,
            features=list(ds.feature_names),
            model_factory=lambda _t: LogisticRegression(),
            cv=cv,
            weight_col="weight",
            t1_col="t1",
            metric=accuracy_score,
            n_trials=1,
        )
        assert len(study.trials) == 1
        assert cv.t1 is None

    def test_t1_with_standard_sklearn_splitter_fails_loudly(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=20).binary
        cv = KFold(n_splits=3)
        opt = HyperparameterOptimiser(study_name="bad_cv_t1")
        with pytest.raises(TypeError, match="t1"):
            opt.run(
                ds,
                model_factory=lambda _t: LogisticRegression(),
                cv=cv,
                n_trials=1,
            )

    def test_2d_y_single_column_works_and_multi_column_raises(self):
        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.linspace(-1, 1, 20)}, index=dates)
        y_1col = pd.DataFrame({"target": [0, 1] * 10}, index=dates)
        y_2col = pd.DataFrame({"y1": [0, 1] * 10, "y2": [1, 0] * 10}, index=dates)

        opt = HyperparameterOptimiser(study_name="y_2d_test")
        study = opt.run(
            X,
            y_1col,
            features=["f1"],
            model_factory=lambda _t: LogisticRegression(),
            cv=KFold(n_splits=2),
            balance_classes=True,
            n_trials=1,
        )
        assert len(study.trials) == 1

        with pytest.raises(ValueError, match="1-dimensional|1D|column"):
            opt.run(
                X,
                y_2col,
                features=["f1"],
                model_factory=lambda _t: LogisticRegression(),
                cv=KFold(n_splits=2),
                balance_classes=True,
                n_trials=1,
            )

    def test_balance_classes_defaults_false_and_warns_with_needs_proba(self):
        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.linspace(-1, 1, 20), "w": np.ones(20)}, index=dates)
        y = pd.Series([0, 0, 1, 0, 1] * 4, index=dates)

        captured_weights: list[np.ndarray | None] = []

        class _WeightSpy(BaseEstimator, ClassifierMixin):
            def fit(self, X, y, sample_weight=None):
                captured_weights.append(
                    None if sample_weight is None else np.asarray(sample_weight).copy()
                )
                self.classes_ = np.unique(y)
                return self

            def predict(self, X):
                return np.zeros(len(X), dtype=int)

            def predict_proba(self, X):
                return np.tile([0.75, 0.25], (len(X), 1))

        opt = HyperparameterOptimiser(study_name="bal_default")
        opt.run(
            X,
            y,
            features=["f1"],
            model_factory=lambda _t: _WeightSpy(),
            cv=KFold(n_splits=2),
            weight_col="w",
            metric=roc_auc_score,
            needs_proba=True,
            n_trials=1,
        )
        # Default balance_classes=False must preserve uniform weights=1.0
        for w in captured_weights:
            assert w is not None
            np.testing.assert_allclose(w, 1.0)

        with pytest.warns(UserWarning, match="balance_classes"):
            opt.run(
                X,
                y,
                features=["f1"],
                model_factory=lambda _t: _WeightSpy(),
                cv=KFold(n_splits=2),
                metric=roc_auc_score,
                needs_proba=True,
                balance_classes=True,
                n_trials=1,
            )

    def test_sample_weight_rejection_warns_or_fails_never_silent(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=20).binary
        cv = PurgedKFoldCV(n_splits=2, embargo_pct=0.0)

        def unweighted_only_metric(y_true, y_pred):
            return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

        opt = HyperparameterOptimiser(study_name="sw_warn")
        with pytest.warns(UserWarning, match="sample_weight"):
            opt.run(
                ds,
                model_factory=lambda _t: LogisticRegression(),
                cv=cv,
                metric=unweighted_only_metric,
                n_trials=1,
            )

        def strict_reject_metric(y_true, y_pred, sample_weight=None):
            if sample_weight is not None:
                raise TypeError("explicitly rejects sample_weight")
            return 0.0

        with pytest.raises(TypeError, match="explicitly rejects sample_weight"):
            opt.run(
                ds,
                model_factory=lambda _t: LogisticRegression(),
                cv=cv,
                metric=strict_reject_metric,
                n_trials=1,
            )

    def test_needs_proba_no_silent_fallback_and_single_class_fold_alignment(self):
        dates = pd.date_range("2023-01-01", periods=12, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.linspace(-1, 1, 12)}, index=dates)
        # First 6 rows all 0s, last 6 rows [0, 1, 2, 0, 1, 2]
        y = pd.Series([0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 1, 2], index=dates)
        ds = QuantDataset(X=X, y=y, label_schema=LabelSchema.ORDINAL_TERNARY)

        opt = HyperparameterOptimiser(study_name="proba_err")
        with pytest.raises(TypeError, match="predict_proba"):
            opt.run(
                ds,
                model_factory=lambda _t: _NoProbaEstimator(),
                cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
                metric=log_loss,
                needs_proba=True,
                n_trials=1,
            )

        # Single-class fold (fold 0 train has only [0] or fold 1 train has [0, 1, 2])
        # must align proba columns to global classes [0, 1, 2] cleanly
        study = opt.run(
            ds,
            model_factory=lambda _t: DummyClassifier(strategy="most_frequent"),
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            metric=log_loss,
            needs_proba=True,
            n_trials=1,
        )
        assert np.isfinite(study.best_value)

    def test_empty_fold_scores_guard(self):
        class _ZeroSplitCV:
            def split(self, X, y=None, groups=None):
                return iter(())

        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(10, dtype=float)}, index=dates)
        y = pd.Series([0, 1] * 5, index=dates)
        opt = HyperparameterOptimiser(study_name="empty_cv")
        with pytest.raises(ValueError, match="zero folds|empty"):
            opt.run(
                X,
                y,
                features=["f1"],
                model_factory=lambda _t: LogisticRegression(),
                cv=_ZeroSplitCV(),  # type: ignore[arg-type]
                n_trials=1,
            )

    def test_optuna_study_isolation_default_and_explicit_resume(self, monkeypatch):
        calls = []
        real_create = optuna.create_study

        def _spy_create_study(*args, **kwargs):
            calls.append(kwargs.get("load_if_exists"))
            return real_create(*args, **kwargs)

        monkeypatch.setattr(optuna, "create_study", _spy_create_study)
        HyperparameterOptimiser(study_name="iso_default")
        HyperparameterOptimiser(study_name="iso_resume", resume=True)
        assert calls == [False, True]

    @settings(max_examples=10, deadline=None)
    @given(ds=quant_dataset_strategy(min_samples=18, max_samples=30))
    def test_hypothesis_quant_dataset_optimisation_and_no_cv_mutation(
        self, ds: QuantDataset
    ):
        cv = PurgedKFoldCV(n_splits=3, t1=None, embargo_pct=0.0)
        opt = HyperparameterOptimiser(study_name="hyp_opt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study = opt.run(
                ds,
                model_factory=lambda _t: DummyClassifier(strategy="most_frequent"),
                cv=cv,
                metric=f1_score,
                metric_kwargs={"average": "weighted", "zero_division": 0},
                n_trials=1,
            )
        assert len(study.trials) == 1
        assert cv.t1 is None

    def test_binary_single_class_validation_fold_with_log_loss_and_needs_proba(self):
        dates = pd.date_range("2023-01-01", periods=12, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.linspace(-1.0, 1.0, 12)}, index=dates)

        # Fold 0 validation slice [0..3] contains only class 0, while all 3 training folds see [0, 1]
        y_bin = pd.Series([0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0], index=dates)
        opt = HyperparameterOptimiser(
            study_name="bin_single_fold", direction="minimize"
        )
        study = opt.run(
            X,
            y_bin,
            features=["f1"],
            model_factory=lambda _t: LogisticRegression(),
            cv=KFold(n_splits=3),
            metric=log_loss,
            needs_proba=True,
            n_trials=1,
        )
        assert np.isfinite(study.best_value)

        # Signed binary {-1, 1} where fold 0 validation slice [0..3] contains only -1
        y_signed = pd.Series([-1, -1, -1, -1, 1, -1, 1, -1, 1, -1, 1, -1], index=dates)
        opt_signed = HyperparameterOptimiser(
            study_name="bin_signed_single_fold", direction="minimize"
        )
        study_signed = opt_signed.run(
            X,
            y_signed,
            features=["f1"],
            model_factory=lambda _t: LogisticRegression(),
            cv=KFold(n_splits=3),
            metric=log_loss,
            needs_proba=True,
            n_trials=1,
        )
        assert np.isfinite(study_signed.best_value)

        # Also verify DummyClassifier on 2-fold split where fold 0 val is all 0 and fold 1 train is all 0
        opt_dummy = HyperparameterOptimiser(
            study_name="bin_dummy_single_fold", direction="minimize"
        )
        study_dummy = opt_dummy.run(
            X.iloc[:10],
            pd.Series([0, 0, 0, 0, 0, 0, 1, 0, 1, 0], index=dates[:10]),
            features=["f1"],
            model_factory=lambda _t: DummyClassifier(strategy="prior"),
            cv=KFold(n_splits=2),
            metric=log_loss,
            needs_proba=True,
            n_trials=1,
        )
        assert np.isfinite(study_dummy.best_value)

    def test_binary_non_zero_one_classes_log_loss_matches_sklearn(self):
        dates = pd.date_range("2023-01-01", periods=12, freq="1D", tz="UTC")
        X = pd.DataFrame(
            {"f1": [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0] * 2},
            index=dates,
        )
        y = pd.Series([1, 1, 1, 2, 2, 2] * 2, index=dates)
        cv = KFold(n_splits=2)

        expected_scores = []
        for tr, va in cv.split(X, y):
            m = LogisticRegression().fit(X.iloc[tr], y.iloc[tr])
            expected_scores.append(
                float(log_loss(y.iloc[va], m.predict_proba(X.iloc[va]), labels=[1, 2]))
            )

        opt = HyperparameterOptimiser(study_name="bin_12_ll", direction="minimize")
        study = opt.run(
            X,
            y,
            features=["f1"],
            model_factory=lambda _t: LogisticRegression(),
            cv=cv,
            metric=log_loss,
            needs_proba=True,
            n_trials=1,
        )
        assert study.best_value == pytest.approx(float(np.mean(expected_scores)))

    def test_weight_free_pipeline_warns_instead_of_crashing(self):
        ds = oracles.oracle_d_two_ticker_label_schemas(n_days=20).binary
        cv = PurgedKFoldCV(n_splits=2, embargo_pct=0.0)
        nested_knn = Pipeline(
            [
                ("outer", StandardScaler()),
                (
                    "inner",
                    Pipeline([("knn", KNeighborsClassifier(n_neighbors=3))]),
                ),
            ]
        )
        with pytest.warns(UserWarning, match="sample_weight"):
            assert _build_sample_weight_fit_params(nested_knn, np.ones(5)) == {}

        nested_lr = Pipeline(
            [
                ("outer", StandardScaler()),
                ("inner", Pipeline([("lr", LogisticRegression())])),
            ]
        )
        assert "inner__lr__sample_weight" in _build_sample_weight_fit_params(
            nested_lr, np.ones(5)
        )

        opt = HyperparameterOptimiser(study_name="knn_sw_warn")
        with pytest.warns(UserWarning, match="sample_weight"):
            study = opt.run(
                ds,
                model_factory=lambda _t: Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("knn", KNeighborsClassifier(n_neighbors=3)),
                    ]
                ),
                cv=cv,
                metric=accuracy_score,
                n_trials=1,
            )
        assert np.isfinite(study.best_value)
