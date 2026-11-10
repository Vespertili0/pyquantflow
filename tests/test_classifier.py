import os
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from pyquantflow.data.database import DatabaseManager
from pyquantflow.model.classifier import (
    IchimokuBaselineClassifier,
    PrimarySecondaryClassifier,
)


class TestPrimarySecondaryClassifier(unittest.TestCase):
    """Unit tests for the PrimarySecondaryClassifier meta-modelling class."""

    def setUp(self):
        source_db_path = os.path.join(os.path.dirname(__file__), "stocks.db")
        self.ohlc_data = None

        if os.path.exists(source_db_path):
            try:
                db_manager = DatabaseManager(db_path=source_db_path)
                for ticker in ["FMG.AX", "CBA.AX"]:
                    df = db_manager.get_data(ticker)
                    if not df.empty and len(df) >= 150:
                        self.ohlc_data = df
                        break
                db_manager.conn.close()
            except Exception:
                pass

        if self.ohlc_data is None:
            self.ohlc_data = self.generate_synthetic_ohlc()

        # Construct realistic features and targets for meta-labelling testing
        df = self.ohlc_data.copy()
        df["feat_1"] = df["Close"].pct_change(5)
        df["feat_2"] = df["Close"].rolling(10).std()
        df["feat_3"] = df["Close"].rolling(20).mean() / df["Close"]
        df = df.dropna()

        # Create binary labels
        # Primary target: 1 if future 5-day return > 0, else 0
        df["y_primary"] = (df["Close"].shift(-5) > df["Close"]).astype(int)
        # Secondary target: 1 if return was positive AND absolute return was larger than 1%
        df["y_secondary"] = (df["Close"].shift(-5) > df["Close"] * 1.01).astype(int)
        df = df.dropna()

        self.X = df[["feat_1", "feat_2", "feat_3"]]
        self.y = df[["y_primary", "y_secondary"]]

    def generate_synthetic_ohlc(self, n=200, seed=42):
        """Generates synthetic OHLC data as fallback."""
        np.random.seed(seed)
        dates = pd.date_range(start="2023-01-01", periods=n, freq="D")
        returns = np.random.normal(0, 0.01, n)
        price_path = 100 * np.cumprod(1 + returns)
        high = price_path * (1 + np.abs(np.random.normal(0, 0.005, n)))
        low = price_path * (1 - np.abs(np.random.normal(0, 0.005, n)))
        open_ = (high + low) / 2 + np.random.normal(0, 0.002, n)
        high = np.maximum(high, np.maximum(open_, price_path))
        low = np.minimum(low, np.minimum(open_, price_path))
        volume = np.random.randint(1000, 100000, n)
        df = pd.DataFrame(
            {
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": price_path,
                "Volume": volume,
            },
            index=dates,
        )
        return df

    def test_instantiation_prefitted_true(self):
        """Test instantiation with prefitted=True attribute propagation."""
        primary = RandomForestClassifier(n_estimators=10, random_state=42)
        secondary = LogisticRegression(random_state=42)

        clf = PrimarySecondaryClassifier(
            primary_model=primary,
            secondary_model=secondary,
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            prefitted=True,
        )

        self.assertTrue(clf.prefitted)
        self.assertIs(clf.primary_model_, primary)
        self.assertIs(clf.secondary_model_, secondary)

    def test_instantiation_prefitted_false(self):
        """Test instantiation with prefitted=False marks attributes as None."""
        primary = RandomForestClassifier(n_estimators=10, random_state=42)
        secondary = LogisticRegression(random_state=42)

        clf = PrimarySecondaryClassifier(
            primary_model=primary,
            secondary_model=secondary,
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            prefitted=False,
        )

        self.assertFalse(clf.prefitted)
        self.assertIsNone(clf.primary_model_)
        self.assertIsNone(clf.secondary_model_)

    def test_calculate_entropy(self):
        """Test internal Shannon entropy computation on candidate probabilities."""
        clf = PrimarySecondaryClassifier(
            primary_model=None,
            secondary_model=None,
            primary_features=[],
            secondary_features=[],
        )

        # Test case 1: Uniform distribution (maximum uncertainty)
        # H = - (0.5 * ln(0.5) + 0.5 * ln(0.5)) = ln(2) ~ 0.693147
        probas = np.array([[0.5, 0.5]])
        entropy_val = clf._calculate_entropy(probas)
        self.assertEqual(entropy_val.shape, (1, 1))
        self.assertAlmostEqual(entropy_val[0, 0], np.log(2.0))

        # Test case 2: Certain distribution (zero uncertainty)
        probas_certain = np.array([[1.0, 0.0], [0.0, 1.0]])
        entropy_val_certain = clf._calculate_entropy(probas_certain)
        self.assertEqual(entropy_val_certain.shape, (2, 1))
        self.assertAlmostEqual(entropy_val_certain[0, 0], 0.0)
        self.assertAlmostEqual(entropy_val_certain[1, 0], 0.0)

    def test_fit_and_predict_workflows(self):
        """Test standard fit, predict, and predict_proba workflows."""
        clf = PrimarySecondaryClassifier(
            primary_model=RandomForestClassifier(n_estimators=10, random_state=42),
            secondary_model=LogisticRegression(random_state=42),
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            cv_generator=KFold(n_splits=3, shuffle=False),
            prefitted=False,
        )

        # Fit models
        clf.fit(self.X, self.y)
        self.assertFalse(clf.prefitted)
        self.assertIsNotNone(clf.primary_model_)
        self.assertIsNotNone(clf.secondary_model_)

        # Predict
        preds = clf.predict(self.X)
        self.assertIsInstance(preds, np.ndarray)
        self.assertEqual(len(preds), len(self.X))

        # Predict proba
        probas = clf.predict_proba(self.X)
        self.assertIsInstance(probas, np.ndarray)
        self.assertEqual(probas.shape, (len(self.X), 2))
        np.testing.assert_array_almost_equal(probas.sum(axis=1), np.ones(len(self.X)))

    def test_fit_with_sample_weight(self):
        """Test fitting workflow with sample_weight propagation."""
        clf = PrimarySecondaryClassifier(
            primary_model=RandomForestClassifier(n_estimators=10, random_state=42),
            secondary_model=LogisticRegression(random_state=42),
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            cv_generator=KFold(n_splits=3, shuffle=False),
            prefitted=False,
        )

        weights = np.ones(len(self.X))
        weights[:10] = 2.0

        # Fit with weights
        clf.fit(self.X, self.y, sample_weight=weights)

        preds = clf.predict(self.X)
        self.assertEqual(len(preds), len(self.X))

    def test_fit_numpy_target_arrays(self):
        """Test that fit method accepts targets as raw numpy arrays."""
        clf = PrimarySecondaryClassifier(
            primary_model=RandomForestClassifier(n_estimators=10, random_state=42),
            secondary_model=LogisticRegression(random_state=42),
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            cv_generator=KFold(n_splits=3, shuffle=False),
            prefitted=False,
        )

        y_arr = self.y.values
        clf.fit(self.X, y_arr)

        preds = clf.predict(self.X)
        self.assertEqual(len(preds), len(self.X))

    def test_transform_enrichment(self):
        """Test transformation workflow enriches dataset with model outputs."""
        clf = PrimarySecondaryClassifier(
            primary_model=RandomForestClassifier(n_estimators=10, random_state=42),
            secondary_model=LogisticRegression(random_state=42),
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            cv_generator=KFold(n_splits=3, shuffle=False),
            prefitted=False,
        )

        clf.fit(self.X, self.y)
        res = clf.transform(self.X)

        self.assertIsInstance(res, pd.DataFrame)
        self.assertEqual(len(res), len(self.X))

        expected_cols = [
            "primary_pred",
            "primary_proba",
            "primary_entropy",
            "secondary_proba",
            "final_decision",
        ]
        for col in expected_cols:
            self.assertIn(col, res.columns)


class TestIchimokuBaselineClassifier(unittest.TestCase):
    """Unit tests for the stateless IchimokuBaselineClassifier."""

    def _make_X(self, n=50, regime_values=None):
        """
        Creates a synthetic feature DataFrame with an ``ichimoku_regime`` column.
        """
        np.random.seed(42)
        if regime_values is None:
            regime_values = np.random.randint(0, 2, n)
        return pd.DataFrame(
            {
                "feat_a": np.random.randn(n),
                "feat_b": np.random.randn(n),
                "ichimoku_regime": regime_values,
            }
        )

    def test_fit_is_stateless_and_returns_self(self):
        """fit() must return self and set classes_ without altering state."""
        clf = IchimokuBaselineClassifier()
        X = self._make_X()
        y = np.random.randint(0, 2, len(X))

        result = clf.fit(X, y)

        self.assertIs(result, clf)
        np.testing.assert_array_equal(clf.classes_, np.array([0, 1]))

    def test_predict_extracts_regime_column(self):
        """predict() must return the ichimoku_regime column as integers."""
        regime = np.array([1, 0, 1, 1, 0])
        X = self._make_X(n=5, regime_values=regime)

        clf = IchimokuBaselineClassifier()
        clf.fit(X)
        preds = clf.predict(X)

        self.assertIsInstance(preds, np.ndarray)
        self.assertEqual(preds.dtype, int)
        np.testing.assert_array_equal(preds, regime)

    def test_predict_proba_shape_and_row_sums(self):
        """predict_proba() must return (N, 2) array with rows summing to 1."""
        regime = np.array([1, 0, 1, 0, 1])
        X = self._make_X(n=5, regime_values=regime)

        clf = IchimokuBaselineClassifier()
        clf.fit(X)
        probas = clf.predict_proba(X)

        self.assertEqual(probas.shape, (5, 2))
        np.testing.assert_array_almost_equal(probas.sum(axis=1), np.ones(5))

        # Class 1 probability should match the regime signal exactly
        np.testing.assert_array_equal(probas[:, 1], regime.astype(float))

    def test_predict_raises_on_missing_column(self):
        """predict() must raise KeyError when regime column is absent."""
        X = pd.DataFrame({"feat_a": [1.0, 2.0], "feat_b": [3.0, 4.0]})
        clf = IchimokuBaselineClassifier()
        clf.fit(X)

        with self.assertRaises(KeyError):
            clf.predict(X)

    def test_custom_regime_col_name(self):
        """Classifier honours a custom regime_col parameter."""
        X = pd.DataFrame({"feat": [1.0, 2.0, 3.0], "my_regime": [0, 1, 0]})
        clf = IchimokuBaselineClassifier(regime_col="my_regime")
        clf.fit(X)
        preds = clf.predict(X)

        np.testing.assert_array_equal(preds, np.array([0, 1, 0]))

    def test_predict_1d_numpy_array(self):
        """predict() with a 1-D NumPy array must return the array cast to int."""
        regime = np.array([0, 1, 1, 0, 1])
        clf = IchimokuBaselineClassifier()
        clf.fit(self._make_X())

        preds = clf.predict(regime)

        self.assertIsInstance(preds, np.ndarray)
        np.testing.assert_array_equal(preds, regime.astype(int))

    def test_predict_2d_numpy_array_default_col_0(self):
        """
        predict() with a 2-D NumPy array and a string regime_col must fall
        back to column index 0.
        """
        regime_col_0 = np.array([1, 0, 1, 0, 1])
        other_col = np.array([5, 6, 7, 8, 9])
        X_np = np.column_stack([regime_col_0, other_col])

        clf = IchimokuBaselineClassifier(regime_col="ichimoku_regime")
        clf.fit(self._make_X())

        preds = clf.predict(X_np)
        np.testing.assert_array_equal(preds, regime_col_0.astype(int))

    def test_predict_2d_numpy_array_integer_regime_col(self):
        """
        When regime_col is an integer, predict() uses it as the positional
        column index in a 2-D NumPy array.
        """
        other_col = np.array([5, 6, 7, 8, 9])
        regime_col_1 = np.array([0, 1, 0, 1, 0])
        X_np = np.column_stack([other_col, regime_col_1])

        clf = IchimokuBaselineClassifier(regime_col=1)
        clf.fit(self._make_X())

        preds = clf.predict(X_np)
        np.testing.assert_array_equal(preds, regime_col_1.astype(int))

    def test_predict_raises_value_error_ndarray_col_out_of_bounds(self):
        """
        predict() must raise ValueError when a 2-D NumPy array has fewer
        columns than the requested integer regime_col index.
        """
        X_np = np.array([[1, 0], [0, 1], [1, 1]])  # Only 2 columns
        clf = IchimokuBaselineClassifier(regime_col=5)  # Index 5 out of bounds
        clf.fit(self._make_X())

        with self.assertRaises(ValueError):
            clf.predict(X_np)

    def test_predict_raises_type_error_invalid_input(self):
        """predict() must raise TypeError for unsupported input types."""
        clf = IchimokuBaselineClassifier()
        clf.fit(self._make_X())

        with self.assertRaises(TypeError):
            clf.predict([[1, 0], [0, 1]])  # Plain list — not ndarray or DataFrame

    def test_predict_proba_with_numpy_input(self):
        """
        predict_proba() must accept a 2-D NumPy array input and return an
        (N, 2) probability matrix whose rows sum to 1.
        """
        regime_col_0 = np.array([1, 0, 1, 0, 1])
        other_col = np.array([9, 8, 7, 6, 5])
        X_np = np.column_stack([regime_col_0, other_col])

        clf = IchimokuBaselineClassifier(regime_col="ichimoku_regime")
        clf.fit(self._make_X())

        probas = clf.predict_proba(X_np)

        self.assertEqual(probas.shape, (5, 2))
        np.testing.assert_array_almost_equal(probas.sum(axis=1), np.ones(5))
        # Class-1 probability must match regime column (col 0 by string fallback)
        np.testing.assert_array_equal(probas[:, 1], regime_col_0.astype(float))


class TestBaseQuantClassifier(unittest.TestCase):
    """Verifies that BaseQuantClassifier cannot be instantiated directly."""

    def test_cannot_instantiate_abstract_class(self):
        """
        BaseQuantClassifier is abstract; directly instantiating it must
        raise TypeError due to unimplemented abstract methods.
        """
        from pyquantflow.model.classifier import BaseQuantClassifier

        with self.assertRaises(TypeError):
            BaseQuantClassifier()  # type: ignore[abstract]


class TestPrimarySecondaryClassifierExtended(unittest.TestCase):
    """
    Additional tests for PrimarySecondaryClassifier covering branches not
    exercised by TestPrimarySecondaryClassifier.
    """

    def _make_fitted_clf(self):
        """
        Returns a PrimarySecondaryClassifier that is marked prefitted=True
        with pre-trained RandomForest and LogisticRegression models.
        """
        np.random.seed(0)
        n = 100
        dates = pd.date_range("2023-01-01", periods=n, freq="D")
        X = pd.DataFrame(
            {
                "feat_1": np.random.randn(n),
                "feat_2": np.random.randn(n),
                "feat_3": np.random.randn(n),
            },
            index=dates,
        )
        y = pd.DataFrame(
            {
                "y_primary": np.random.randint(0, 2, n),
                "y_secondary": np.random.randint(0, 2, n),
            },
            index=dates,
        )

        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        primary = RandomForestClassifier(n_estimators=5, random_state=0)
        secondary = LogisticRegression(random_state=0)

        # Train them separately so we can pass them in as prefitted
        primary.fit(X[["feat_1", "feat_2"]], y["y_primary"])

        oof_entropy = np.full((n, 1), 0.5)  # dummy entropy
        X_sec_train = np.hstack([X[["feat_2", "feat_3"]].values, oof_entropy])
        secondary.fit(X_sec_train, y["y_secondary"])

        clf = PrimarySecondaryClassifier(
            primary_model=primary,
            secondary_model=secondary,
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            prefitted=True,
        )
        return clf, X

    def test_predict_prefitted_no_fit_called(self):
        """
        predict() must work correctly when prefitted=True and fit() was never
        called on the PrimarySecondaryClassifier instance itself.
        """
        clf, X = self._make_fitted_clf()

        preds = clf.predict(X)

        self.assertIsInstance(preds, np.ndarray)
        self.assertEqual(len(preds), len(X))
        # Predictions must be binary
        self.assertTrue(set(preds).issubset({0, 1}))

    def test_predict_proba_prefitted_no_fit_called(self):
        """
        predict_proba() must work correctly when prefitted=True without
        calling fit() first.
        """
        clf, X = self._make_fitted_clf()

        probas = clf.predict_proba(X)

        self.assertIsInstance(probas, np.ndarray)
        self.assertEqual(probas.shape, (len(X), 2))
        np.testing.assert_array_almost_equal(probas.sum(axis=1), np.ones(len(X)))

    def test_fit_oof_entropy_nan_fill(self):
        """
        When a CV split leaves some validation rows without entropy (NaN),
        the ffill/bfill path in fit() must resolve those gaps before fitting
        the secondary model.

        We use a custom CV generator that produces a single fold covering
        only part of the dataset, leaving the remaining rows without
        predictions (NaN in oof_entropy).
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        np.random.seed(1)
        n = 50
        X = pd.DataFrame(
            {
                "feat_1": np.random.randn(n),
                "feat_2": np.random.randn(n),
                "feat_3": np.random.randn(n),
            }
        )
        y = pd.DataFrame(
            {
                "y_primary": np.random.randint(0, 2, n),
                "y_secondary": np.random.randint(0, 2, n),
            }
        )

        class PartialCVGenerator:
            """
            A CV generator that produces only one split covering the first
            half for training and the second quarter for validation — leaving
            the final quarter as NaN in oof_entropy.
            """

            def split(self, X, y=None, groups=None):
                n = len(X)
                train_idx = np.arange(0, n // 2)
                val_idx = np.arange(n // 2, 3 * n // 4)
                yield train_idx, val_idx

        clf = PrimarySecondaryClassifier(
            primary_model=RandomForestClassifier(n_estimators=5, random_state=1),
            secondary_model=LogisticRegression(random_state=1),
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            cv_generator=PartialCVGenerator(),
            prefitted=False,
        )

        # This must not raise — the ffill/bfill should handle the NaN gap
        clf.fit(X, y)

        preds = clf.predict(X)
        self.assertEqual(len(preds), n)


class TestIchimokuBaselineClassifierMultiClass(unittest.TestCase):
    """Verify ARCH-04: IchimokuBaselineClassifier handles multi-class targets."""

    def _make_X(self, n=30, regime_values=None):
        np.random.seed(0)
        if regime_values is None:
            regime_values = np.random.randint(0, 3, n)
        return pd.DataFrame(
            {
                "feat_a": np.random.randn(n),
                "ichimoku_regime": regime_values,
            }
        )

    def test_fit_derives_classes_from_y(self):
        """classes_ must match the unique values in y when y is provided."""
        y = np.array([0, 1, 2, 0, 1, 2])
        X = self._make_X(n=len(y))
        clf = IchimokuBaselineClassifier()
        clf.fit(X, y)
        np.testing.assert_array_equal(clf.classes_, np.array([0, 1, 2]))

    def test_fit_fallback_binary_when_y_is_none(self):
        """classes_ must be [0, 1] when y is None."""
        clf = IchimokuBaselineClassifier()
        clf.fit(self._make_X())
        np.testing.assert_array_equal(clf.classes_, np.array([0, 1]))

    def test_predict_proba_multiclass_shape(self):
        """predict_proba must return (n_samples, 3) for a 3-class target."""
        regime_values = np.array([0, 1, 2, 0, 1])
        X = self._make_X(n=len(regime_values), regime_values=regime_values)
        y = np.array([0, 1, 2, 0, 1])
        clf = IchimokuBaselineClassifier()
        clf.fit(X, y)
        probas = clf.predict_proba(X)
        self.assertEqual(probas.shape, (5, 3))
        np.testing.assert_array_almost_equal(probas.sum(axis=1), np.ones(5))

    def test_predict_proba_multiclass_values(self):
        """Each row must be a one-hot vector matching the predicted class."""
        regime_values = np.array([0, 1, 2])
        X = self._make_X(n=3, regime_values=regime_values)
        y = np.array([0, 1, 2])
        clf = IchimokuBaselineClassifier()
        clf.fit(X, y)
        probas = clf.predict_proba(X)
        # classes_ = [0, 1, 2] -> col i = P(class == i)
        np.testing.assert_array_equal(probas[0], [1.0, 0.0, 0.0])  # regime=0
        np.testing.assert_array_equal(probas[1], [0.0, 1.0, 0.0])  # regime=1
        np.testing.assert_array_equal(probas[2], [0.0, 0.0, 1.0])  # regime=2

    def test_binary_fast_path_unchanged(self):
        """Binary output must remain a (n, 2) column_stack, unaffected by the refactor."""
        regime_values = np.array([1, 0, 1, 0, 1])
        X = self._make_X(n=5, regime_values=regime_values)
        clf = IchimokuBaselineClassifier()
        clf.fit(X)  # y=None -> classes_ = [0, 1]
        probas = clf.predict_proba(X)
        self.assertEqual(probas.shape, (5, 2))
        np.testing.assert_array_equal(probas[:, 1], regime_values.astype(float))


class TestPrimarySecondaryClassifierMultiClass(unittest.TestCase):
    """Verify ARCH-05: PrimarySecondaryClassifier.transform handles multi-class models."""

    def _build_multiclass_clf(self):
        """
        Returns a PrimarySecondaryClassifier (proba_class_idx=2) wrapping
        two RandomForestClassifiers pre-trained on a 3-class {0,1,2} target.
        """
        np.random.seed(7)
        n = 90
        X = pd.DataFrame(
            {
                "feat_1": np.random.randn(n),
                "feat_2": np.random.randn(n),
                "feat_3": np.random.randn(n),
            }
        )
        y_primary = np.tile([0, 1, 2], n // 3)
        y_secondary = np.tile([0, 1, 2], n // 3)

        primary = RandomForestClassifier(n_estimators=5, random_state=7)
        secondary = RandomForestClassifier(n_estimators=5, random_state=7)

        oof_entropy = np.full((n, 1), 0.5)
        X_sec = np.hstack([X[["feat_2", "feat_3"]].values, oof_entropy])

        primary.fit(X[["feat_1", "feat_2"]], y_primary)
        secondary.fit(X_sec, y_secondary)

        clf = PrimarySecondaryClassifier(
            primary_model=primary,
            secondary_model=secondary,
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            prefitted=True,
            proba_class_idx=2,
        )
        return clf, X

    def test_transform_multiclass_expands_proba_columns(self):
        """transform() must add primary_proba_{0,1,2} and secondary_proba_{0,1,2}."""
        clf, X = self._build_multiclass_clf()
        result = clf.transform(X)
        for i in range(3):
            self.assertIn(f"primary_proba_{i}", result.columns)
            self.assertIn(f"secondary_proba_{i}", result.columns)

    def test_transform_multiclass_focal_proba_column(self):
        """primary_proba must equal primary_proba_{proba_class_idx} (=2)."""
        clf, X = self._build_multiclass_clf()
        result = clf.transform(X)
        np.testing.assert_array_almost_equal(
            result["primary_proba"].values,
            result["primary_proba_2"].values,
        )
        np.testing.assert_array_almost_equal(
            result["secondary_proba"].values,
            result["secondary_proba_2"].values,
        )

    def test_transform_binary_does_not_expand_columns(self):
        """transform() must NOT add _0/_1 columns for binary models (backward compat)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import KFold

        np.random.seed(0)
        n = 100
        X = pd.DataFrame(
            {
                "feat_1": np.random.randn(n),
                "feat_2": np.random.randn(n),
                "feat_3": np.random.randn(n),
            }
        )
        y = pd.DataFrame(
            {
                "y_primary": np.random.randint(0, 2, n),
                "y_secondary": np.random.randint(0, 2, n),
            }
        )
        clf = PrimarySecondaryClassifier(
            primary_model=RandomForestClassifier(n_estimators=5, random_state=0),
            secondary_model=LogisticRegression(random_state=0),
            primary_features=["feat_1", "feat_2"],
            secondary_features=["feat_2", "feat_3"],
            cv_generator=KFold(n_splits=3),
            prefitted=False,
        )
        clf.fit(X, y)
        result = clf.transform(X)

        self.assertNotIn("primary_proba_0", result.columns)
        self.assertNotIn("primary_proba_1", result.columns)
        self.assertNotIn("secondary_proba_0", result.columns)
        self.assertNotIn("secondary_proba_1", result.columns)
        self.assertIn("primary_proba", result.columns)
        self.assertIn("secondary_proba", result.columns)


class TestPrimarySecondaryClassifierRemediations(unittest.TestCase):
    """Verifies Package B remediations: directional consistency, timeout non-actionability, calibrated probabilities."""

    def test_short_directional_consistency_predict(self):
        """When primary predicts short (-1) and secondary confirms (1), final prediction must be -1."""
        from sklearn.dummy import DummyClassifier

        n = 20
        X = pd.DataFrame({"f1": range(n), "f2": range(n)})
        prim = DummyClassifier(strategy="constant", constant=-1).fit(
            X[["f1"]], [-1] * n
        )
        sec = DummyClassifier(strategy="constant", constant=1).fit(
            np.column_stack([X[["f2"]].values, np.zeros(n)]), [1] * n
        )

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            prefitted=True,
        )
        preds = clf.predict(X)
        np.testing.assert_array_equal(preds, np.full(n, -1))

    def test_secondary_reject_predict_zero(self):
        """When secondary rejects trade (0), final prediction must be 0 regardless of primary direction."""
        from sklearn.dummy import DummyClassifier

        n = 20
        X = pd.DataFrame({"f1": range(n), "f2": range(n)})
        prim = DummyClassifier(strategy="constant", constant=-1).fit(
            X[["f1"]], [-1] * n
        )
        sec = DummyClassifier(strategy="constant", constant=0).fit(
            np.column_stack([X[["f2"]].values, np.zeros(n)]), [0] * n
        )

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            prefitted=True,
        )
        preds = clf.predict(X)
        np.testing.assert_array_equal(preds, np.zeros(n))

    def test_timeout_label_one_is_non_actionable(self):
        """Auto meta-labelling must treat timeouts (label 1) as non-actionable (0), not positive trade successes."""
        from sklearn.dummy import DummyClassifier

        n = 30
        X = pd.DataFrame({"f1": range(n), "f2": range(n)})
        y = np.ones(n, dtype=int)  # All timeouts

        prim = DummyClassifier(strategy="constant", constant=1)
        sec = DummyClassifier(strategy="constant", constant=1)

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
        )
        clf.fit(X, y)
        self.assertNotIn(1, clf.secondary_model_.classes_)


if __name__ == "__main__":
    unittest.main()
