"""Meta-label derivation, inference-only combiners, and baseline classifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from pyquantflow.core import LabelSchema, QuantDataset


def derive_meta_labels(
    oof_preds: pd.Series | np.ndarray | Sequence[int | float],
    y_primary: pd.Series | np.ndarray | Sequence[int | float],
    label_schema: LabelSchema | str = LabelSchema.BINARY,
) -> np.ndarray:
    """
    Derive binary meta-labels (``0`` = reject / non-actionable, ``1`` = accept)
    from primary out-of-fold predictions and ground-truth primary labels.

    Parameters
    ----------
    oof_preds : array-like of shape (n_samples,)
        Out-of-fold predictions emitted by the primary estimator.
    y_primary : array-like of shape (n_samples,)
        Ground-truth primary target labels conforming to ``label_schema``.
    label_schema : LabelSchema or str, default LabelSchema.BINARY
        Explicit supervised label encoding schema:

        - ``BINARY`` (``{0, 1}``): marks ``(oof == 1) & (y == 1)`` as ``1``.
        - ``SIGNED_TERNARY`` (``{-1, 0, 1}``): marks accurate directional trades
          ``((oof == 1) & (y == 1)) | ((oof == -1) & (y == -1))`` as ``1``;
          neutral ``0`` outcomes remain ``0``.
        - ``ORDINAL_TERNARY`` (``{0: SL, 1: Timeout, 2: TP}``): marks only
          profitable take-profit execution ``(oof == 2) & (y == 2)`` as ``1``.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(n_samples,)`` with values in ``{0, 1}``.
    """
    schema = LabelSchema(label_schema)
    oof = np.asarray(oof_preds).ravel()
    y = np.asarray(y_primary).ravel()

    if len(oof) != len(y):
        raise ValueError(
            f"oof_preds and y_primary must have equal length, got {len(oof)} and {len(y)}."
        )

    if len(oof) == 0:
        return np.array([], dtype=int)

    oof_f = oof.astype(np.float64, copy=False)
    y_f = y.astype(np.float64, copy=False)
    if not (np.isfinite(oof_f).all() and np.isfinite(y_f).all()):
        raise ValueError("oof_preds and y_primary must contain only finite values.")

    if schema is LabelSchema.BINARY:
        mask = (oof_f == 1) & (y_f == 1)
    elif schema is LabelSchema.SIGNED_TERNARY:
        mask = ((oof_f == 1) & (y_f == 1)) | ((oof_f == -1) & (y_f == -1))
    else:  # LabelSchema.ORDINAL_TERNARY
        mask = (oof_f == 2) & (y_f == 2)

    return mask.astype(int)


class BaseQuantClassifier(ABC, BaseEstimator, ClassifierMixin, TransformerMixin):
    """
    Abstract base class for quantitative classifiers used in the pipeline.

    Ensures that custom classifiers implement scikit-learn-compatible
    ``fit``, ``transform``, ``predict``, and ``predict_proba`` interfaces.
    """

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> BaseQuantClassifier:
        """Fit the classifier on training features and targets."""

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``X`` enriched with model predictions and auxiliary outputs."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict discrete class labels for ``X``."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for ``X``."""


class PrimarySecondaryClassifier(BaseEstimator, ClassifierMixin, TransformerMixin):
    """
    Inference-only combiner for separately trained primary and secondary
    meta-labelling estimators.

    Combines a fitted directional/outcome ``primary_model`` with a fitted binary
    ``secondary_model`` (meta-filter trained on secondary features plus primary
    uncertainty/prediction), calibrating class probabilities and gating final
    decisions according to the explicit ``label_schema``.

    Parameters
    ----------
    primary_model : fitted estimator
        Pre-fitted primary classifier predicting outcomes in ``label_schema``.
    secondary_model : fitted estimator
        Pre-fitted binary meta-classifier predicting trade acceptance ``{0, 1}``.
    primary_features : sequence of str
        Ordered feature column names consumed by ``primary_model``.
    secondary_features : sequence of str
        Ordered feature column names consumed by ``secondary_model`` (before
        appending primary prediction and Shannon entropy).
    include_primary_pred : bool, default True
        Whether ``primary_pred`` is stacked before ``primary_entropy`` when
        constructing inputs for ``secondary_model``.
    label_schema : LabelSchema or str, default LabelSchema.BINARY
        Supervised label schema governing focal actionable classes, neutral
        hold values, and probability mass transfer.
    proba_class_idx : int or None, default None
        Optional explicit focal column index within the canonical class grid.
        When ``None``, resolved automatically from ``label_schema`` (``1`` for
        binary / signed ternary, ``2`` for ordinal ternary take-profit).
    """

    def __init__(
        self,
        primary_model,
        secondary_model,
        primary_features: Sequence[str],
        secondary_features: Sequence[str],
        include_primary_pred: bool = True,
        label_schema: LabelSchema | str = LabelSchema.BINARY,
        proba_class_idx: int | None = None,
    ) -> None:
        # Validate label_schema eagerly without mutating the constructor parameter
        LabelSchema(label_schema)
        self.primary_model = primary_model
        self.secondary_model = secondary_model
        self.primary_features = primary_features
        self.secondary_features = secondary_features
        self.include_primary_pred = include_primary_pred
        self.label_schema = label_schema
        self.proba_class_idx = proba_class_idx

    def _resolve_label_schema(self) -> LabelSchema:
        return LabelSchema(self.label_schema)

    def _validate_fitted(self) -> None:
        if self.primary_model is None or self.secondary_model is None:
            raise NotFittedError(
                "PrimarySecondaryClassifier requires fitted primary_model and secondary_model."
            )

        for name, est in (
            ("primary_model", self.primary_model),
            ("secondary_model", self.secondary_model),
        ):
            if isinstance(est, BaseEstimator) or hasattr(est, "__sklearn_tags__"):
                check_is_fitted(est)
            else:
                if not (hasattr(est, "predict") and hasattr(est, "predict_proba")):
                    raise NotFittedError(
                        f"{name} must implement predict and predict_proba."
                    )
                if (
                    any("fit" in cls.__dict__ for cls in type(est).__mro__)
                    and hasattr(est, "fit")
                    and hasattr(est, "__dict__")
                ):
                    has_fitted_attr = any(
                        k.endswith("_") and not k.startswith("__") for k in vars(est)
                    )
                    if not has_fitted_attr:
                        raise NotFittedError(f"{name} is not fitted.")

    @property
    def classes_(self) -> np.ndarray:
        """Canonical sorted class labels permitted by ``label_schema``."""
        self._validate_fitted()
        schema = self._resolve_label_schema()
        return np.array(sorted(schema.allowed_values), dtype=int)

    @property
    def n_features_in_(self) -> int:
        """Count of unique features consumed across primary and secondary models."""
        self._validate_fitted()
        unique_feats = list(
            dict.fromkeys([*self.primary_features, *self.secondary_features])
        )
        return len(unique_feats)

    @staticmethod
    def _extract_dataframe(X: pd.DataFrame | QuantDataset) -> pd.DataFrame:
        if isinstance(X, QuantDataset):
            return X.X
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"PrimarySecondaryClassifier expects a pd.DataFrame or QuantDataset, "
                f"got {type(X).__name__}."
            )
        return X

    @staticmethod
    def _calculate_entropy(probas: np.ndarray) -> np.ndarray:
        return entropy(probas, axis=1).reshape(-1, 1)

    def _build_secondary_features(
        self,
        X: pd.DataFrame,
        proba_entropy: np.ndarray,
        primary_preds: np.ndarray,
    ) -> pd.DataFrame:
        sec_df = X[list(self.secondary_features)].copy()
        if self.include_primary_pred:
            sec_df["primary_pred"] = np.asarray(primary_preds).ravel()
        sec_df["primary_entropy"] = np.asarray(proba_entropy).ravel()
        return sec_df

    @staticmethod
    def _extract_valid_classes(est) -> np.ndarray | None:
        raw_classes = getattr(est, "classes_", None)
        if raw_classes is None or not isinstance(
            raw_classes, (np.ndarray, list, tuple, pd.Index, pd.Series)
        ):
            return None
        arr = np.asarray(raw_classes)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(
                f"Estimator {type(est).__name__}.classes_ must be a non-empty 1D sequence, "
                f"got shape {arr.shape}."
            )
        if np.issubdtype(arr.dtype, np.bool_) or any(
            isinstance(c, (bool, np.bool_)) for c in arr
        ):
            raise ValueError(
                f"Estimator {type(est).__name__}.classes_ must use integer labels, "
                f"got boolean values."
            )
        try:
            numeric = arr.astype(np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Estimator {type(est).__name__}.classes_ contains non-numeric class labels: "
                f"{arr.tolist()}."
            ) from exc
        if not np.isfinite(numeric).all() or not np.all(np.floor(numeric) == numeric):
            raise ValueError(
                f"Estimator {type(est).__name__}.classes_ must contain finite integral values, "
                f"got {arr.tolist()}."
            )
        return numeric.astype(int)

    def _align_primary_probas(
        self, raw_probas: np.ndarray, schema: LabelSchema
    ) -> tuple[np.ndarray, np.ndarray]:
        canonical_classes = np.array(sorted(schema.allowed_values), dtype=int)
        raw_classes_arr = self._extract_valid_classes(self.primary_model)

        if raw_classes_arr is None:
            if raw_probas.shape[1] != len(canonical_classes):
                raise ValueError(
                    f"Primary probability width {raw_probas.shape[1]} does not match "
                    f"label_schema '{schema.value}' classes {canonical_classes.tolist()}."
                )
            return raw_probas.astype(float, copy=True), canonical_classes

        invalid = {int(c) for c in raw_classes_arr} - schema.allowed_values
        if invalid:
            raise ValueError(
                f"Primary model classes {raw_classes_arr.tolist()} are incompatible "
                f"with label_schema '{schema.value}' (allowed: {sorted(schema.allowed_values)})."
            )

        aligned = np.zeros((len(raw_probas), len(canonical_classes)), dtype=float)
        class_to_col = {int(c): idx for idx, c in enumerate(canonical_classes)}
        for src_idx, cls_val in enumerate(raw_classes_arr):
            aligned[:, class_to_col[int(cls_val)]] = raw_probas[:, src_idx]
        return aligned, canonical_classes

    def _extract_secondary_confidence(
        self, sec_probas: np.ndarray, n_samples: int
    ) -> np.ndarray:
        sec_classes_arr = self._extract_valid_classes(self.secondary_model)
        if sec_classes_arr is None:
            if sec_probas.ndim == 1:
                return sec_probas.astype(float, copy=True)
            if sec_probas.shape[1] > 1:
                return sec_probas[:, 1].astype(float, copy=True)
            return sec_probas[:, 0].astype(float, copy=True)

        matches = np.where(sec_classes_arr == 1)[0]
        if len(matches) == 0:
            # Degenerate single-class [0] secondary model must emit 0.0 acceptance probability
            return np.zeros(n_samples, dtype=float)

        pos_idx = int(matches[0])
        if sec_probas.ndim == 1:
            return sec_probas.astype(float, copy=True)
        return sec_probas[:, pos_idx].astype(float, copy=True)

    def _resolve_focal_col(
        self, canonical_classes: np.ndarray, schema: LabelSchema
    ) -> int:
        if self.proba_class_idx is not None:
            if 0 <= self.proba_class_idx < len(canonical_classes):
                if (
                    schema is LabelSchema.ORDINAL_TERNARY
                    and canonical_classes[self.proba_class_idx] == schema.neutral_value
                ):
                    raise ValueError(
                        f"proba_class_idx={self.proba_class_idx} targets the neutral "
                        f"Timeout class ({schema.neutral_value}) in '{schema.value}' schema."
                    )
                return int(self.proba_class_idx)
            raise ValueError(
                f"proba_class_idx={self.proba_class_idx} out of bounds for "
                f"{len(canonical_classes)} classes."
            )
        focal_value = 2 if schema is LabelSchema.ORDINAL_TERNARY else 1
        return int(np.where(canonical_classes == focal_value)[0][0])

    def _calibrate_probas(
        self,
        aligned_probas: np.ndarray,
        canonical_classes: np.ndarray,
        sec_conf: np.ndarray,
        schema: LabelSchema,
    ) -> np.ndarray:
        calibrated = aligned_probas.astype(float, copy=True)
        neutral_col = int(np.where(canonical_classes == schema.neutral_value)[0][0])

        if schema is LabelSchema.BINARY:
            focal_col = self._resolve_focal_col(canonical_classes, schema)
            other_col = 1 - focal_col
            calibrated[:, focal_col] = aligned_probas[:, focal_col] * sec_conf
            calibrated[:, other_col] = 1.0 - calibrated[:, focal_col]
        elif schema is LabelSchema.SIGNED_TERNARY:
            neg_col = int(np.where(canonical_classes == -1)[0][0])
            pos_col = int(np.where(canonical_classes == 1)[0][0])
            rejected = (aligned_probas[:, neg_col] + aligned_probas[:, pos_col]) * (
                1.0 - sec_conf
            )
            calibrated[:, neg_col] = aligned_probas[:, neg_col] * sec_conf
            calibrated[:, pos_col] = aligned_probas[:, pos_col] * sec_conf
            calibrated[:, neutral_col] = aligned_probas[:, neutral_col] + rejected
        else:  # LabelSchema.ORDINAL_TERNARY
            focal_col = self._resolve_focal_col(canonical_classes, schema)
            if focal_col != neutral_col:
                rejected = aligned_probas[:, focal_col] * (1.0 - sec_conf)
                calibrated[:, focal_col] = aligned_probas[:, focal_col] * sec_conf
                calibrated[:, neutral_col] = aligned_probas[:, neutral_col] + rejected

        return np.clip(calibrated, 0.0, 1.0)

    @staticmethod
    def _combine_decisions(
        primary_preds: np.ndarray,
        sec_preds: np.ndarray,
        schema: LabelSchema,
    ) -> np.ndarray:
        prim = np.asarray(primary_preds).ravel()
        sec = np.asarray(sec_preds).ravel()
        accepted = sec == 1
        actionable = np.array(sorted(schema.actionable_values), dtype=int)
        return np.where(
            accepted & np.isin(prim, actionable), prim, schema.neutral_value
        ).astype(int)

    def transform(self, X: pd.DataFrame | QuantDataset) -> pd.DataFrame:
        """
        Enrich the input DataFrame with primary, secondary, and calibrated
        meta-labelling outputs.
        """
        self._validate_fitted()
        schema = self._resolve_label_schema()
        X_df = self._extract_dataframe(X)
        X_out = X_df.copy()

        X_prim = X_df[list(self.primary_features)]
        primary_preds = np.asarray(self.primary_model.predict(X_prim)).ravel()
        raw_probas = np.asarray(self.primary_model.predict_proba(X_prim))
        aligned_probas, canonical_classes = self._align_primary_probas(
            raw_probas, schema
        )

        focal_col = self._resolve_focal_col(canonical_classes, schema)
        prim_entropy = self._calculate_entropy(aligned_probas)

        X_out["primary_pred"] = primary_preds
        X_out["primary_proba"] = aligned_probas[:, focal_col]
        if aligned_probas.shape[1] > 2:
            for i in range(aligned_probas.shape[1]):
                X_out[f"primary_proba_{i}"] = aligned_probas[:, i]
        X_out["primary_entropy"] = prim_entropy.ravel()

        X_secondary = self._build_secondary_features(X_df, prim_entropy, primary_preds)
        sec_probas = np.asarray(self.secondary_model.predict_proba(X_secondary))
        sec_conf = self._extract_secondary_confidence(sec_probas, len(X_df))
        sec_preds = np.asarray(self.secondary_model.predict(X_secondary)).ravel()

        calibrated = self._calibrate_probas(
            aligned_probas, canonical_classes, sec_conf, schema
        )

        X_out["secondary_pred"] = sec_preds
        X_out["secondary_proba"] = sec_conf
        X_out["calibrated_proba"] = calibrated[:, focal_col]
        if calibrated.shape[1] > 2:
            for i in range(calibrated.shape[1]):
                X_out[f"calibrated_proba_{i}"] = calibrated[:, i]
        X_out["final_decision"] = self._combine_decisions(
            primary_preds, sec_preds, schema
        )

        return X_out

    def predict(self, X: pd.DataFrame | QuantDataset) -> np.ndarray:
        """Predict meta-gated discrete decisions conforming to ``label_schema``."""
        self._validate_fitted()
        schema = self._resolve_label_schema()
        X_df = self._extract_dataframe(X)

        X_prim = X_df[list(self.primary_features)]
        primary_preds = np.asarray(self.primary_model.predict(X_prim)).ravel()
        raw_probas = np.asarray(self.primary_model.predict_proba(X_prim))
        aligned_probas, _ = self._align_primary_probas(raw_probas, schema)
        prim_entropy = self._calculate_entropy(aligned_probas)

        X_secondary = self._build_secondary_features(X_df, prim_entropy, primary_preds)
        sec_preds = np.asarray(self.secondary_model.predict(X_secondary)).ravel()
        return self._combine_decisions(primary_preds, sec_preds, schema)

    def predict_proba(self, X: pd.DataFrame | QuantDataset) -> np.ndarray:
        """Predict calibrated class probability matrix gated by the secondary model."""
        self._validate_fitted()
        schema = self._resolve_label_schema()
        X_df = self._extract_dataframe(X)

        X_prim = X_df[list(self.primary_features)]
        primary_preds = np.asarray(self.primary_model.predict(X_prim)).ravel()
        raw_probas = np.asarray(self.primary_model.predict_proba(X_prim))
        aligned_probas, canonical_classes = self._align_primary_probas(
            raw_probas, schema
        )
        prim_entropy = self._calculate_entropy(aligned_probas)

        X_secondary = self._build_secondary_features(X_df, prim_entropy, primary_preds)
        sec_probas = np.asarray(self.secondary_model.predict_proba(X_secondary))
        sec_conf = self._extract_secondary_confidence(sec_probas, len(X_df))

        return self._calibrate_probas(
            aligned_probas, canonical_classes, sec_conf, schema
        )


class IchimokuBaselineClassifier(BaseEstimator, ClassifierMixin):
    """
    A stateless, rules-based baseline classifier driven by the pre-computed
    ``ichimoku_regime`` column in the feature matrix.

    Implements the scikit-learn estimator API so it can be evaluated inside
    ``StrategyLab`` cross-validation loops exactly like an ML model.

    Parameters
    ----------
    regime_col : str or int, default "ichimoku_regime"
        Column name or integer position holding pre-computed Ichimoku regime
        signals.
    """

    def __init__(self, regime_col: str | int = "ichimoku_regime") -> None:
        self.regime_col = regime_col

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y=None,
        sample_weight=None,
    ) -> IchimokuBaselineClassifier:
        """
        Store ``classes_`` and record the positional index of ``regime_col``
        when ``X`` is a DataFrame so downstream NumPy array inference resolves
        the exact column rather than assuming position 0.
        """
        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            if isinstance(self.regime_col, int) and not isinstance(
                self.regime_col, bool
            ):
                if self.regime_col < 0 or self.regime_col >= X.shape[1]:
                    raise ValueError(
                        f"regime_col index {self.regime_col} out of bounds for "
                        f"DataFrame with {X.shape[1]} columns."
                    )
                self.regime_col_idx_: int | None = int(self.regime_col)
            elif self.regime_col in X.columns:
                loc = X.columns.get_loc(self.regime_col)
                if not isinstance(loc, (int, np.integer)):
                    raise ValueError(  # noqa: TRY004
                        f"regime_col '{self.regime_col}' resolves ambiguously in X.columns."
                    )
                self.regime_col_idx_ = int(loc)
            else:
                self.regime_col_idx_ = None
        else:
            arr = np.asarray(X)
            if arr.ndim == 2:
                self.n_features_in_ = arr.shape[1]
            if isinstance(self.regime_col, int) and not isinstance(
                self.regime_col, bool
            ):
                self.regime_col_idx_ = int(self.regime_col)
            else:
                self.regime_col_idx_ = None

        if y is not None:
            self.classes_ = np.unique(np.asarray(y).ravel())
        else:
            self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _coerce_regime_to_int(values: pd.Series | np.ndarray) -> np.ndarray:
        """Convert regime signals to integer array, mapping warm-up NaNs to 0."""
        arr = np.asarray(values, dtype=float)
        return np.where(np.isfinite(arr), arr, 0.0).astype(int)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Return the ``regime_col`` signal as an integer prediction array.
        """
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                return self._coerce_regime_to_int(X)
            if isinstance(self.regime_col, int) and not isinstance(
                self.regime_col, bool
            ):
                col_idx = int(self.regime_col)
            else:
                fitted_idx = getattr(self, "regime_col_idx_", None)
                if fitted_idx is None:
                    raise ValueError(
                        "IchimokuBaselineClassifier cannot infer the regime column "
                        "position for a 2D NumPy array without a fitted DataFrame "
                        "column index or an explicit integer regime_col."
                    )
                col_idx = fitted_idx

            if col_idx < 0 or col_idx >= X.shape[1]:
                raise ValueError(
                    f"IchimokuBaselineClassifier: NumPy array has {X.shape[1]} "
                    f"column(s) but regime column index {col_idx} was requested."
                )
            return self._coerce_regime_to_int(X[:, col_idx])

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"IchimokuBaselineClassifier expects a pd.DataFrame or "
                f"np.ndarray. Received {type(X).__name__}."
            )
        if isinstance(self.regime_col, int) and not isinstance(self.regime_col, bool):
            if self.regime_col < 0 or self.regime_col >= X.shape[1]:
                raise ValueError(
                    f"regime_col index {self.regime_col} out of bounds for "
                    f"DataFrame with {X.shape[1]} columns."
                )
            return self._coerce_regime_to_int(X.iloc[:, self.regime_col])
        if self.regime_col in X.columns:
            return self._coerce_regime_to_int(X[self.regime_col])
        raise KeyError(
            f"Column '{self.regime_col}' not found in X. "
            "Ensure AssetOrganiser.apply_ichimoku_regime() has been called."
        )

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Return a valid probability matrix whose rows always lie in ``[0, 1]``
        and sum to ``1.0``, falling back to a uniform distribution over
        ``classes_`` if any predicted value lies outside ``classes_``.
        """
        classes = np.asarray(getattr(self, "classes_", np.array([0, 1])))
        if len(classes) == 0:
            raise ValueError("IchimokuBaselineClassifier has empty classes_.")

        preds = self.predict(X)
        probas = np.column_stack([(preds == c).astype(float) for c in classes])
        row_sums = probas.sum(axis=1)
        out_of_class = row_sums == 0.0
        if np.any(out_of_class):
            probas[out_of_class] = 1.0 / len(classes)
        return probas


__all__ = [
    "BaseQuantClassifier",
    "IchimokuBaselineClassifier",
    "PrimarySecondaryClassifier",
    "derive_meta_labels",
]
