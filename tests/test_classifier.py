"""Offline unit and property tests for ``pyquantflow.model.classifier``."""

from __future__ import annotations

import unittest
import warnings
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.core import LabelSchema
from pyquantflow.model.classifier import (
    BaseQuantClassifier,
    IchimokuBaselineClassifier,
    PrimarySecondaryClassifier,
    derive_meta_labels,
)
from tests import oracles

pytestmark = pytest.mark.offline


class _NoProbaEstimator(BaseEstimator, ClassifierMixin):
    """Minimal fitted estimator with no predict_proba for validation checks."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class TestDeriveMetaLabels(unittest.TestCase):
    """Verify explicit meta-label derivation across all LabelSchema variants."""

    def test_binary_schema_marks_only_true_positives(self):
        oof = np.array([0, 1, 0, 1])
        y = np.array([0, 1, 1, 0])
        meta = derive_meta_labels(oof, y, LabelSchema.BINARY)
        np.testing.assert_array_equal(meta, np.array([0, 1, 0, 0]))

    def test_signed_ternary_marks_both_long_and_short_agreements(self):
        oof = np.array([1, -1, 0, 1, -1, 0])
        y = np.array([1, -1, 0, -1, 1, 1])
        meta = derive_meta_labels(oof, y, LabelSchema.SIGNED_TERNARY)
        # Only (+1, +1) and (-1, -1) are actionable successes; (0, 0) is neutral -> 0
        np.testing.assert_array_equal(meta, np.array([1, 1, 0, 0, 0, 0]))

    def test_ordinal_ternary_marks_only_tp_2_not_timeout_1_or_sl_0(self):
        oof = np.array([0, 1, 2, 2, 1, 0])
        y = np.array([0, 1, 2, 1, 2, 2])
        meta = derive_meta_labels(oof, y, LabelSchema.ORDINAL_TERNARY)
        # Only (2, 2) -> 1; (0, 0) SL and (1, 1) Timeout must remain 0
        np.testing.assert_array_equal(meta, np.array([0, 0, 1, 0, 0, 0]))

    def test_oracle_d_schemas_compatibility(self):
        bundle = oracles.oracle_d_two_ticker_label_schemas(n_days=20)
        y_ord = bundle.ordinal_ternary.y.to_numpy()
        meta_ord = derive_meta_labels(y_ord, y_ord, LabelSchema.ORDINAL_TERNARY)
        np.testing.assert_array_equal(meta_ord, (y_ord == 2).astype(int))

        y_sig = bundle.signed_ternary.y.to_numpy()
        meta_sig = derive_meta_labels(y_sig, y_sig, LabelSchema.SIGNED_TERNARY)
        np.testing.assert_array_equal(meta_sig, (np.abs(y_sig) == 1).astype(int))

    def test_mismatched_lengths_or_invalid_schema_raises(self):
        with pytest.raises(ValueError, match="length"):
            derive_meta_labels([0, 1], [0, 1, 0], LabelSchema.BINARY)
        with pytest.raises(ValueError):
            derive_meta_labels([0, 1], [0, 1], "unknown_schema")

    @settings(max_examples=25, deadline=None)
    @given(
        pairs=st.lists(
            st.tuples(
                st.sampled_from([-1, 0, 1]),
                st.sampled_from([-1, 0, 1]),
            ),
            min_size=1,
            max_size=50,
        )
    )
    def test_hypothesis_signed_ternary_meta_label_symmetry(self, pairs):
        oof = np.array([p[0] for p in pairs], dtype=int)
        y = np.array([p[1] for p in pairs], dtype=int)
        meta_pos = derive_meta_labels(oof, y, LabelSchema.SIGNED_TERNARY)
        meta_neg = derive_meta_labels(-oof, -y, LabelSchema.SIGNED_TERNARY)
        np.testing.assert_array_equal(meta_pos, meta_neg)
        assert np.all(meta_pos[(oof == 0) | (y == 0)] == 0)


class TestPrimarySecondaryClassifierInferenceOnly:
    """Tests for inference-only PrimarySecondaryClassifier contract."""

    @staticmethod
    def _make_df(n: int = 40) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return pd.DataFrame(
            {
                "f1": rng.normal(size=n),
                "f2": rng.normal(size=n),
                "f3": rng.normal(size=n),
            }
        )

    def test_inference_only_contract_no_fit_no_prefitted_no_init_fitted_attrs(self):
        assert not hasattr(PrimarySecondaryClassifier, "fit")
        prim = LogisticRegression()
        sec = LogisticRegression()
        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1", "f2"],
            secondary_features=["f2", "f3"],
        )
        assert not hasattr(clf, "prefitted")
        fitted_attrs = [
            k for k in vars(clf) if k.endswith("_") and not k.startswith("__")
        ]
        assert fitted_attrs == []

        with pytest.raises(TypeError):
            PrimarySecondaryClassifier(  # type: ignore[call-arg]
                primary_model=prim,
                secondary_model=sec,
                primary_features=["f1"],
                secondary_features=["f2"],
                prefitted=True,
            )

    def test_diagnostics_magicmock_construction_does_not_fail_in_init(self):
        clf = PrimarySecondaryClassifier(
            MagicMock(),
            MagicMock(),
            primary_features=["a"],
            secondary_features=["a"],
        )
        assert clf.include_primary_pred is True
        assert clf.label_schema == LabelSchema.BINARY

    def test_unfitted_sub_estimators_raise_not_fitted_at_inference(self):
        X = self._make_df(20)
        prim = LogisticRegression()
        sec = LogisticRegression()
        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1", "f2"],
            secondary_features=["f2", "f3"],
        )
        for fn in (
            lambda: clf.predict(X),
            lambda: clf.predict_proba(X),
            lambda: clf.transform(X),
            lambda: clf.classes_,
            lambda: clf.n_features_in_,
        ):
            with pytest.raises(NotFittedError):
                fn()

    def test_include_primary_pred_explicit_feature_construction(self):
        X = self._make_df(40)
        y_prim = np.tile([0, 1], 20)
        y_sec = np.tile([0, 1], 20)
        prim = DecisionTreeClassifier(random_state=0).fit(X[["f1", "f2"]], y_prim)

        # include_primary_pred=False: [f2, f3, primary_entropy] -> 3 features
        sec_df_no_pred = X[["f2", "f3"]].copy()
        sec_df_no_pred["primary_entropy"] = np.full(40, 0.5)
        sec_no_pred = LogisticRegression(random_state=0).fit(sec_df_no_pred, y_sec)
        clf_no_pred = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec_no_pred,
            primary_features=["f1", "f2"],
            secondary_features=["f2", "f3"],
            include_primary_pred=False,
        )
        out_no_pred = clf_no_pred.transform(X)
        assert "final_decision" in out_no_pred.columns

        # include_primary_pred=True: [f2, f3, primary_pred, primary_entropy] -> 4 features
        sec_df_with_pred = X[["f2", "f3"]].copy()
        sec_df_with_pred["primary_pred"] = y_prim
        sec_df_with_pred["primary_entropy"] = np.full(40, 0.5)
        sec_with_pred = LogisticRegression(random_state=0).fit(sec_df_with_pred, y_sec)
        clf_with_pred = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec_with_pred,
            primary_features=["f1", "f2"],
            secondary_features=["f2", "f3"],
            include_primary_pred=True,
        )
        out_with_pred = clf_with_pred.transform(X)
        assert "final_decision" in out_with_pred.columns
        np.testing.assert_array_equal(clf_with_pred.classes_, np.array([0, 1]))
        assert clf_with_pred.n_features_in_ == 3

    def test_build_secondary_features_preserves_dataframe_schema_and_index(self):
        dates = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
        idx = pd.MultiIndex.from_arrays(
            [dates, ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"]],
            names=["datetime", "ticker"],
        )
        X = pd.DataFrame(
            {
                "f1": np.linspace(0.1, 0.6, 6),
                "f2": np.linspace(1.0, 2.0, 6),
                "regime": ["bull", "bear", "bull", "bear", "bull", "bear"],
            },
            index=idx,
        )
        X_before = X.copy(deep=True)
        entropy_vals = np.linspace(0.1, 0.6, 6).reshape(-1, 1)
        primary_preds = np.array([1, 0, 1, 0, 1, 0])

        clf_with = PrimarySecondaryClassifier(
            primary_model=MagicMock(),
            secondary_model=MagicMock(),
            primary_features=["f1"],
            secondary_features=["f2", "regime"],
            include_primary_pred=True,
        )
        sec_with = clf_with._build_secondary_features(X, entropy_vals, primary_preds)
        assert isinstance(sec_with, pd.DataFrame)
        assert sec_with.index.equals(X.index)
        assert list(sec_with.columns) == [
            "f2",
            "regime",
            "primary_pred",
            "primary_entropy",
        ]
        assert sec_with["regime"].dtype == X["regime"].dtype
        np.testing.assert_array_equal(
            sec_with["primary_pred"].to_numpy(), primary_preds
        )
        np.testing.assert_allclose(
            sec_with["primary_entropy"].to_numpy(), entropy_vals.ravel()
        )

        clf_without = PrimarySecondaryClassifier(
            primary_model=MagicMock(),
            secondary_model=MagicMock(),
            primary_features=["f1"],
            secondary_features=["f2", "regime"],
            include_primary_pred=False,
        )
        sec_without = clf_without._build_secondary_features(
            X, entropy_vals, primary_preds
        )
        assert isinstance(sec_without, pd.DataFrame)
        assert sec_without.index.equals(X.index)
        assert list(sec_without.columns) == ["f2", "regime", "primary_entropy"]
        assert "primary_pred" not in sec_without.columns
        pd.testing.assert_frame_equal(X, X_before, check_exact=True)

    def test_column_transformer_secondary_estimator_predict_and_predict_proba_without_warnings(
        self,
    ):
        rng = np.random.default_rng(123)
        n = 48
        dates = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
        X = pd.DataFrame(
            {
                "f1": rng.normal(size=n),
                "f2": rng.normal(size=n),
                "f3": rng.normal(size=n),
                "regime_tag": np.tile(["bull", "bear", "flat"], n // 3),
            },
            index=dates,
        )
        y_prim = (X["f1"] > 0.0).astype(int).to_numpy()
        y_sec = ((X["f2"] + X["f3"]) > 0.0).astype(int).to_numpy()

        prim = LogisticRegression(random_state=0).fit(X[["f1", "f2"]], y_prim)

        prim_probs = prim.predict_proba(X[["f1", "f2"]])
        prim_entropy = PrimarySecondaryClassifier._calculate_entropy(prim_probs).ravel()
        prim_preds = prim.predict(X[["f1", "f2"]])

        # Secondary pipeline selects string-named numeric & categorical columns via ColumnTransformer
        for include_pred, sec_cols in (
            (True, ["f2", "primary_pred", "primary_entropy"]),
            (False, ["f2", "primary_entropy"]),
        ):
            X_sec_train = X[["f2", "regime_tag"]].copy()
            if include_pred:
                X_sec_train["primary_pred"] = prim_preds
            X_sec_train["primary_entropy"] = prim_entropy

            pre = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), sec_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), ["regime_tag"]),
                ],
                remainder="drop",
            )
            sec = Pipeline(
                [("prep", pre), ("clf", LogisticRegression(random_state=0))]
            ).fit(X_sec_train, y_sec)

            clf = PrimarySecondaryClassifier(
                primary_model=prim,
                secondary_model=sec,
                primary_features=["f1", "f2"],
                secondary_features=["f2", "regime_tag"],
                include_primary_pred=include_pred,
                label_schema=LabelSchema.BINARY,
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                preds = clf.predict(X)
                probas = clf.predict_proba(X)
                transformed = clf.transform(X)

            feature_warnings = [
                w
                for w in caught
                if "feature names" in str(w.message).lower()
                or "valid feature names" in str(w.message).lower()
            ]
            assert feature_warnings == []
            assert preds.shape == (n,)
            assert set(np.unique(preds)).issubset({0, 1})
            assert probas.shape == (n, 2)
            assert np.all((probas >= 0.0) & (probas <= 1.0))
            np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-12)
            assert transformed.index.equals(X.index)
            np.testing.assert_array_equal(
                transformed["final_decision"].to_numpy(), preds
            )

    def test_single_class_zero_secondary_yields_zero_confidence(self):
        X = self._make_df(30)
        prim = DummyClassifier(strategy="constant", constant=1).fit(
            X[["f1"]], np.ones(30, dtype=int)
        )
        sec = DummyClassifier(strategy="constant", constant=0).fit(
            np.column_stack([X[["f2"]].to_numpy(), np.ones((30, 2))]),
            np.zeros(30, dtype=int),
        )
        assert list(sec.classes_) == [0]

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            include_primary_pred=True,
            label_schema=LabelSchema.BINARY,
        )
        transformed = clf.transform(X)
        np.testing.assert_array_equal(transformed["secondary_proba"].to_numpy(), 0.0)
        np.testing.assert_array_equal(transformed["final_decision"].to_numpy(), 0)
        np.testing.assert_array_equal(clf.predict(X), np.zeros(30, dtype=int))

        probas = clf.predict_proba(X)
        assert probas.shape == (30, 2)
        np.testing.assert_allclose(probas, np.tile([1.0, 0.0], (30, 1)))

    def test_signed_ternary_short_and_rejection_semantics(self):
        X = self._make_df(20)
        prim = DummyClassifier(strategy="constant", constant=-1).fit(
            X[["f1"]], np.full(20, -1, dtype=int)
        )
        sec_accept = DummyClassifier(strategy="constant", constant=1).fit(
            np.column_stack([X[["f2"]].to_numpy(), np.zeros((20, 2))]),
            np.ones(20, dtype=int),
        )
        clf_acc = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec_accept,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.SIGNED_TERNARY,
        )
        np.testing.assert_array_equal(clf_acc.predict(X), np.full(20, -1))
        probas_acc = clf_acc.predict_proba(X)
        assert probas_acc.shape == (20, 3)
        np.testing.assert_allclose(probas_acc.sum(axis=1), 1.0)
        np.testing.assert_allclose(probas_acc[0], [1.0, 0.0, 0.0])

        sec_reject = DummyClassifier(strategy="constant", constant=0).fit(
            np.column_stack([X[["f2"]].to_numpy(), np.zeros((20, 2))]),
            np.zeros(20, dtype=int),
        )
        clf_rej = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec_reject,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.SIGNED_TERNARY,
        )
        np.testing.assert_array_equal(clf_rej.predict(X), np.zeros(20, dtype=int))
        probas_rej = clf_rej.predict_proba(X)
        # Rejected directional mass transfers into neutral 0 (middle column)
        np.testing.assert_allclose(probas_rej[0], [0.0, 1.0, 0.0])

    def test_ordinal_ternary_decision_and_probability_calibration_semantics(self):
        X = self._make_df(15)
        # Primary predicts [0 (SL), 1 (Timeout), 2 (TP)] equally across rows
        y_prim = np.tile([0, 1, 2], 5)
        prim = LogisticRegression(random_state=0).fit(X[["f1", "f2"]], y_prim)

        # Case 1: secondary rejects everything (sec_conf == 0.0)
        sec_rej = DummyClassifier(strategy="constant", constant=0).fit(
            np.column_stack([X[["f3"]].to_numpy(), np.zeros((15, 2))]),
            np.zeros(15, dtype=int),
        )
        clf_rej = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec_rej,
            primary_features=["f1", "f2"],
            secondary_features=["f3"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        preds_rej = clf_rej.predict(X)
        # Rejected TP (2) or SL (0) or Timeout (1) MUST map to neutral 1 (never 0 SL!)
        np.testing.assert_array_equal(preds_rej, np.ones(15, dtype=int))

        raw_prim_probas = prim.predict_proba(X[["f1", "f2"]])
        cal_probas_rej = clf_rej.predict_proba(X)
        assert cal_probas_rej.shape == (15, 3)
        np.testing.assert_allclose(cal_probas_rej.sum(axis=1), 1.0)
        assert not np.any(np.all(cal_probas_rej == 0.0, axis=1))
        # SL probability (col 0) MUST NOT be inflated; rejected TP (col 2) moves to Timeout (col 1)
        np.testing.assert_allclose(cal_probas_rej[:, 0], raw_prim_probas[:, 0])
        np.testing.assert_allclose(
            cal_probas_rej[:, 1], raw_prim_probas[:, 1] + raw_prim_probas[:, 2]
        )
        np.testing.assert_allclose(cal_probas_rej[:, 2], 0.0)

        out_df = clf_rej.transform(X)
        for col in (
            "primary_pred",
            "primary_proba",
            "primary_entropy",
            "secondary_pred",
            "secondary_proba",
            "final_decision",
            "primary_proba_0",
            "primary_proba_1",
            "primary_proba_2",
        ):
            assert col in out_df.columns
        np.testing.assert_allclose(out_df["primary_proba"], out_df["primary_proba_2"])
        np.testing.assert_array_equal(out_df["final_decision"], preds_rej)

        # Case 2: primary predicts Timeout (1), secondary accepts (1) -> final_decision == 1 (non-actionable)
        prim_timeout = DummyClassifier(strategy="constant", constant=1).fit(
            X[["f1"]], np.ones(15, dtype=int)
        )
        sec_acc = DummyClassifier(strategy="constant", constant=1).fit(
            np.column_stack([X[["f3"]].to_numpy(), np.zeros((15, 2))]),
            np.ones(15, dtype=int),
        )
        clf_to = PrimarySecondaryClassifier(
            primary_model=prim_timeout,
            secondary_model=sec_acc,
            primary_features=["f1"],
            secondary_features=["f3"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        np.testing.assert_array_equal(clf_to.predict(X), np.ones(15, dtype=int))

    def test_schema_mismatch_raises_value_error(self):
        X = self._make_df(15)
        prim_3 = LogisticRegression(random_state=0).fit(
            X[["f1", "f2"]], np.tile([0, 1, 2], 5)
        )
        sec = DummyClassifier(strategy="constant", constant=1).fit(
            np.column_stack([X[["f3"]].to_numpy(), np.zeros((15, 2))]),
            np.ones(15, dtype=int),
        )
        clf = PrimarySecondaryClassifier(
            primary_model=prim_3,
            secondary_model=sec,
            primary_features=["f1", "f2"],
            secondary_features=["f3"],
            label_schema=LabelSchema.BINARY,
        )
        with pytest.raises(ValueError, match="label_schema"):
            clf.predict_proba(X)

    @settings(max_examples=25, deadline=None)
    @given(
        schema=st.sampled_from(
            [
                LabelSchema.BINARY,
                LabelSchema.SIGNED_TERNARY,
                LabelSchema.ORDINAL_TERNARY,
            ]
        ),
        raw_weights=st.lists(
            st.floats(min_value=0.01, max_value=10.0), min_size=3, max_size=3
        ),
        conf_a=st.floats(min_value=0.0, max_value=1.0),
        conf_b=st.floats(min_value=0.0, max_value=1.0),
    )
    def test_hypothesis_calibrated_proba_simplex_and_sl_monotonicity(
        self, schema, raw_weights, conf_a, conf_b
    ):
        low_conf, high_conf = min(conf_a, conf_b), max(conf_a, conf_b)
        n_classes = len(schema.allowed_values)
        weights = np.array(raw_weights[:n_classes], dtype=float)
        p_vec = (weights / weights.sum()).reshape(1, -1)

        classes = np.array(sorted(schema.allowed_values))

        class _FixedProbaModel(BaseEstimator, ClassifierMixin):
            def __init__(self, probs, cls):
                self.probs = probs
                self.cls = cls
                self.is_fitted_ = True

            def fit(self, X, y=None):
                self.is_fitted_ = True
                return self

            @property
            def classes_(self):
                return self.cls

            def predict(self, X):
                return np.full(len(X), self.cls[int(np.argmax(self.probs[0]))])

            def predict_proba(self, X):
                return np.repeat(self.probs, len(X), axis=0)

        prim = _FixedProbaModel(p_vec, classes)

        def _run_with_conf(conf: float) -> np.ndarray:
            sec_probs = np.array([[1.0 - conf, conf]])
            sec = _FixedProbaModel(sec_probs, np.array([0, 1]))
            clf = PrimarySecondaryClassifier(
                primary_model=prim,
                secondary_model=sec,
                primary_features=["f1"],
                secondary_features=["f2"],
                label_schema=schema,
            )
            X = pd.DataFrame({"f1": [0.5], "f2": [0.5]})
            return clf.predict_proba(X)

        cal_low = _run_with_conf(low_conf)
        cal_high = _run_with_conf(high_conf)

        for cal in (cal_low, cal_high):
            assert cal.shape == (1, n_classes)
            assert np.all(np.isfinite(cal))
            assert np.all((cal >= -1e-12) & (cal <= 1.0 + 1e-12))
            np.testing.assert_allclose(cal.sum(axis=1), 1.0, atol=1e-9)
            assert not np.all(cal == 0.0)

        if schema is LabelSchema.ORDINAL_TERNARY:
            # SL (col 0) must be non-increasing when confidence drops; Timeout (col 1) non-decreasing
            assert cal_low[0, 0] <= cal_high[0, 0] + 1e-12
            assert cal_low[0, 1] >= cal_high[0, 1] - 1e-12


class TestIchimokuBaselineClassifier:
    """Offline tests for IchimokuBaselineClassifier column tracking & proba invariants."""

    def test_fit_records_regime_col_idx_for_ndarray_inference(self):
        df = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0, 103.0],
                "ichimoku_regime": [0, 1, 0, 1],
                "Close": [101.0, 102.0, 103.0, 104.0],
            }
        )
        clf = IchimokuBaselineClassifier(regime_col="ichimoku_regime")
        clf.fit(df, np.array([0, 1, 0, 1]))
        assert clf.regime_col_idx_ == 1

        # Stripped numpy array must read column 1 (regime), NOT column 0 (Open = 100..103)!
        arr = df.to_numpy()
        preds = clf.predict(arr)
        np.testing.assert_array_equal(preds, np.array([0, 1, 0, 1]))

        probas = clf.predict_proba(arr)
        np.testing.assert_allclose(probas.sum(axis=1), 1.0)
        np.testing.assert_allclose(probas[:, 1], np.array([0.0, 1.0, 0.0, 1.0]))

    def test_ndarray_without_fitted_col_idx_or_int_raises_value_error(self):
        clf = IchimokuBaselineClassifier(regime_col="ichimoku_regime")
        arr = np.array([[0, 1], [1, 0]])
        with pytest.raises(ValueError, match="column"):
            clf.predict(arr)

        # Fit on DataFrame missing regime_col then pass ndarray -> raises ValueError
        df_missing = pd.DataFrame({"Open": [100.0, 101.0], "Close": [101.0, 102.0]})
        clf.fit(df_missing)
        with pytest.raises(ValueError, match="column"):
            clf.predict(arr)

    def test_explicit_int_regime_col_works_on_ndarray(self):
        arr = np.array([[99.0, 0.0], [98.0, 1.0], [97.0, 1.0]])
        clf = IchimokuBaselineClassifier(regime_col=1)
        np.testing.assert_array_equal(clf.predict(arr), np.array([0, 1, 1]))
        with pytest.raises(ValueError):
            IchimokuBaselineClassifier(regime_col=5).predict(arr)

    def test_predict_missing_col_dataframe_raises_key_error(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        clf = IchimokuBaselineClassifier().fit(df)
        with pytest.raises(KeyError):
            clf.predict(df)

    def test_predict_proba_rows_always_sum_to_one_with_out_of_class_values(self):
        # y_train only has {0, 1}, but regime_col at inference has {-1, 0, 1, 2}
        df_train = pd.DataFrame({"ichimoku_regime": [0, 1, 0, 1]})
        clf = IchimokuBaselineClassifier().fit(df_train, np.array([0, 1, 0, 1]))

        df_test = pd.DataFrame({"ichimoku_regime": [0, 1, 2, -1]})
        probas = clf.predict_proba(df_test)
        assert probas.shape == (4, 2)
        assert np.all((probas >= 0.0) & (probas <= 1.0))
        np.testing.assert_allclose(probas.sum(axis=1), 1.0)

        # Multi-class {0, 1, 2} with unexpected 99
        df_mc = pd.DataFrame({"ichimoku_regime": [0, 1, 2, 99]})
        clf_mc = IchimokuBaselineClassifier().fit(df_mc, np.array([0, 1, 2, 0]))
        probas_mc = clf_mc.predict_proba(df_mc)
        assert probas_mc.shape == (4, 3)
        assert np.all((probas_mc >= 0.0) & (probas_mc <= 1.0))
        np.testing.assert_allclose(probas_mc.sum(axis=1), 1.0)

    def test_predict_handles_warmup_nans_without_int64_min_corruption(self):
        df = pd.DataFrame({"ichimoku_regime": [np.nan, np.nan, 0.0, 1.0]})
        clf = IchimokuBaselineClassifier().fit(df, np.array([0, 0, 0, 1]))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            preds_df = clf.predict(df)
            preds_arr = clf.predict(df.to_numpy())
            probas = clf.predict_proba(df)

        assert not caught
        np.testing.assert_array_equal(preds_df, np.array([0, 0, 0, 1]))
        np.testing.assert_array_equal(preds_arr, np.array([0, 0, 0, 1]))
        np.testing.assert_allclose(probas.sum(axis=1), 1.0)

    def test_ordinal_ternary_proba_class_idx_neutral_raises_value_error(self):
        X = pd.DataFrame({"f1": [0.1, 0.2, 0.3], "f2": [1.0, 2.0, 3.0]})
        prim = DummyClassifier(strategy="prior").fit(X[["f1"]], [0, 1, 2])
        sec = DummyClassifier(strategy="prior").fit(
            np.column_stack([X[["f2"]].to_numpy(), [0, 1, 2], [0.5, 0.5, 0.5]]),
            [0, 0, 1],
        )
        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
            proba_class_idx=1,
        )
        with pytest.raises(ValueError, match="neutral"):
            clf.predict_proba(X)


class TestBaseQuantClassifier(unittest.TestCase):
    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            BaseQuantClassifier()  # type: ignore[abstract]
