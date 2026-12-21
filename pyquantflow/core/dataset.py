"""
Typed immutable dataset contracts for pyquantflow.

Separates pure feature matrices (``X``) from targets (``y``), horizon bounds
(``t1``), sample weights (``sample_weight``), and explicit label schemas
(``LabelSchema``). Eliminates ambient-metadata leakage and silent purging
failures across data, feature evaluation, cross-validation, and modelling
boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from .defaults import DEFAULT_DATETIME_LEVEL, RESERVED_METADATA_COLUMNS
from .panel import (
    normalise_utc_index,
    normalise_utc_timestamp,
    normalise_utc_timestamps,
)


class LabelSchema(StrEnum):
    """Explicit enumeration of supported supervised label encodings."""

    BINARY = "binary"
    SIGNED_TERNARY = "signed_ternary"
    ORDINAL_TERNARY = "ordinal_ternary"

    @property
    def allowed_values(self) -> frozenset[int]:
        """Set of valid integer class values for this schema."""
        if self is LabelSchema.BINARY:
            return frozenset({0, 1})
        if self is LabelSchema.SIGNED_TERNARY:
            return frozenset({-1, 0, 1})
        return frozenset({0, 1, 2})

    @property
    def actionable_values(self) -> frozenset[int]:
        """Subset of class values representing actionable directional trades."""
        if self is LabelSchema.BINARY:
            return frozenset({1})
        if self is LabelSchema.SIGNED_TERNARY:
            return frozenset({-1, 1})
        # Ordinal ternary (Triple Barrier): 0=SL, 1=Timeout (non-actionable), 2=TP
        return frozenset({0, 2})

    @property
    def neutral_value(self) -> int:
        """Canonical non-actionable / neutral class value for this schema."""
        if self is LabelSchema.ORDINAL_TERNARY:
            return 1
        return 0

    def validate_labels(self, y: pd.Series) -> None:
        """Validate that all observed labels in ``y`` conform to this schema."""
        if pd.api.types.is_bool_dtype(y.dtype):
            raise ValueError(
                f"Label series must use numeric integer encoding for schema '{self.value}', got bool dtype."
            )
        if not pd.api.types.is_numeric_dtype(y.dtype):
            raise ValueError(
                f"Label series must be numeric for schema '{self.value}', got dtype '{y.dtype}'."
            )

        arr = y.to_numpy(dtype=np.float64, copy=False)
        if len(arr) == 0:
            return
        if not np.isfinite(arr).all():
            raise ValueError(
                f"Label series contains NaN or infinite values under schema '{self.value}'."
            )
        if not np.all(np.floor(arr) == arr):
            raise ValueError(
                f"Label series contains non-integral values under schema '{self.value}'."
            )

        observed = {int(v) for v in np.unique(arr)}
        invalid = observed - self.allowed_values
        if invalid:
            raise ValueError(
                f"Observed labels {sorted(observed)} violate label_schema '{self.value}' "
                f"(allowed: {sorted(self.allowed_values)}, invalid: {sorted(invalid)})."
            )


class _ILocIndexer:
    """Positional indexer slicing all fields of a ``QuantDataset`` atomically."""

    def __init__(self, dataset: QuantDataset) -> None:
        self._ds = dataset

    def __getitem__(self, key: Any) -> QuantDataset:
        # Preserve 2D DataFrame / 1D Series shape when given a scalar integer index
        if isinstance(key, (int, np.integer)):
            norm_key: Any = [int(key)]
        else:
            norm_key = key

        return QuantDataset(
            X=self._ds.X.iloc[norm_key],
            y=self._ds.y.iloc[norm_key] if self._ds.y is not None else None,
            t1=self._ds.t1.iloc[norm_key] if self._ds.t1 is not None else None,
            sample_weight=(
                self._ds.sample_weight.iloc[norm_key]
                if self._ds.sample_weight is not None
                else None
            ),
            label_schema=self._ds.label_schema,
            reserved_columns=self._ds.reserved_columns,
        )


class _LocIndexer:
    """Label-based indexer slicing all fields of a ``QuantDataset`` atomically."""

    def __init__(self, dataset: QuantDataset) -> None:
        self._ds = dataset

    def __getitem__(self, key: Any) -> QuantDataset:
        X_sub = self._ds.X.loc[key]
        is_single_row = isinstance(X_sub, pd.Series)
        loc_key: Any = [key] if is_single_row else key
        if is_single_row:
            X_sub = self._ds.X.loc[loc_key]

        def _slice_series(s: pd.Series | None) -> pd.Series | None:
            if s is None:
                return None
            sub = s.loc[loc_key]
            if not isinstance(sub, pd.Series):
                return pd.Series([sub], index=X_sub.index, name=s.name)
            return sub

        return QuantDataset(
            X=X_sub,
            y=_slice_series(self._ds.y),
            t1=_slice_series(self._ds.t1),
            sample_weight=_slice_series(self._ds.sample_weight),
            label_schema=self._ds.label_schema,
            reserved_columns=self._ds.reserved_columns,
        )


def _extract_datetime_index_if_present(
    index: pd.Index, datetime_level: str = DEFAULT_DATETIME_LEVEL
) -> pd.DatetimeIndex | None:
    """Return UTC-normalised entry timestamps if ``index`` carries datetimes, else None."""
    if isinstance(index, pd.MultiIndex):
        if datetime_level in index.names:
            return normalise_utc_index(index.get_level_values(datetime_level))
        return None
    if isinstance(index, pd.DatetimeIndex):
        return normalise_utc_index(index)
    return None


@dataclass(frozen=True)
class QuantDataset:
    """
    Immutable, validated container separating features from targets and metadata.

    Parameters
    ----------
    X : pd.DataFrame
        Pure numeric/tabular feature matrix. Must not contain reserved or
        supplied metadata columns.
    y : pd.Series, optional
        Supervised target series aligned to ``X.index``.
    t1 : pd.Series, optional
        Label resolution timestamps aligned to ``X.index``. Automatically
        normalised to UTC (``datetime64[ns, UTC]``).
    sample_weight : pd.Series, optional
        Non-negative, finite sample weights aligned to ``X.index``.
    label_schema : LabelSchema or str, optional
        Explicit label encoding schema (``"binary"``, ``"signed_ternary"``,
        or ``"ordinal_ternary"``). Required whenever ``y`` is provided.
    reserved_columns : frozenset[str], default RESERVED_METADATA_COLUMNS
        Column names prohibited from appearing inside ``X.columns``.
    """

    X: pd.DataFrame
    y: pd.Series | None = None
    t1: pd.Series | None = None
    sample_weight: pd.Series | None = None
    label_schema: LabelSchema | str | None = None
    reserved_columns: frozenset[str] = RESERVED_METADATA_COLUMNS

    def __post_init__(self) -> None:
        if not isinstance(self.X, pd.DataFrame):
            raise TypeError(f"X must be a pd.DataFrame, got {type(self.X).__name__}.")

        X_copy = self.X.copy(deep=True)
        object.__setattr__(self, "X", X_copy)

        reserved = frozenset(self.reserved_columns)
        object.__setattr__(self, "reserved_columns", reserved)

        # Normalise label_schema
        schema: LabelSchema | None = None
        if self.label_schema is not None:
            schema = LabelSchema(self.label_schema)
        object.__setattr__(self, "label_schema", schema)

        # Validate metadata container types and build forbidden column name set
        forbidden: set[str] = set(reserved)
        for field_name, meta_series in (
            ("y", self.y),
            ("t1", self.t1),
            ("sample_weight", self.sample_weight),
        ):
            if meta_series is not None:
                if not isinstance(meta_series, pd.Series):
                    raise TypeError(
                        f"{field_name} must be a pd.Series, got {type(meta_series).__name__}."
                    )
                if isinstance(meta_series.name, str):
                    forbidden.add(meta_series.name)

        overlap = set(X_copy.columns) & forbidden
        if overlap:
            raise ValueError(
                f"Feature matrix X contains reserved or supplied metadata columns: {sorted(overlap)}."
            )

        # Validate y
        if self.y is not None:
            if not self.y.index.equals(X_copy.index):
                raise ValueError("y index must exactly match X.index.")
            if schema is None:
                raise ValueError(
                    "label_schema must be explicitly specified when y is provided."
                )
            y_copy = self.y.copy(deep=True)
            schema.validate_labels(y_copy)
            object.__setattr__(self, "y", y_copy)

        # Validate and UTC-normalise t1
        if self.t1 is not None:
            if not self.t1.index.equals(X_copy.index):
                raise ValueError("t1 index must exactly match X.index.")
            t1_utc = normalise_utc_timestamps(self.t1)

            # Enforce causal horizon ordering t1 >= t0 when X carries datetimes
            entry_dt = _extract_datetime_index_if_present(X_copy.index)
            if entry_dt is not None and len(t1_utc) > 0:
                valid = t1_utc.notna().to_numpy()
                if valid.any():
                    t1_valid = pd.DatetimeIndex(t1_utc.iloc[valid])
                    t0_valid = entry_dt[valid]
                    if (t1_valid < t0_valid).any():
                        raise ValueError(
                            "Causal horizon violation: t1 contains timestamps strictly earlier than entry time t0."
                        )
            object.__setattr__(self, "t1", t1_utc)

        # Validate sample_weight
        if self.sample_weight is not None:
            if not self.sample_weight.index.equals(X_copy.index):
                raise ValueError("sample_weight index must exactly match X.index.")
            if pd.api.types.is_bool_dtype(
                self.sample_weight.dtype
            ) or not pd.api.types.is_numeric_dtype(self.sample_weight.dtype):
                raise ValueError(
                    f"sample_weight must be numeric, got dtype '{self.sample_weight.dtype}'."
                )
            w_copy = self.sample_weight.astype(np.float64, copy=True)
            vals = w_copy.to_numpy(copy=False)
            if len(vals) > 0:
                if not np.isfinite(vals).all():
                    raise ValueError("sample_weight contains NaN or infinite values.")
                if (vals < 0.0).any():
                    raise ValueError(
                        "sample_weight must be non-negative (found values < 0)."
                    )
            object.__setattr__(self, "sample_weight", w_copy)

    def __len__(self) -> int:
        return len(self.X)

    @property
    def index(self) -> pd.Index:
        """Row index shared across ``X``, ``y``, ``t1``, and ``sample_weight``."""
        return self.X.index

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Ordered tuple of feature column names in ``X``."""
        return tuple(self.X.columns)

    @property
    def n_samples(self) -> int:
        """Number of observations (rows) in the dataset."""
        return len(self.X)

    @property
    def n_features(self) -> int:
        """Number of feature columns in ``X``."""
        return self.X.shape[1]

    @property
    def iloc(self) -> _ILocIndexer:
        """Positional indexer slicing all aligned fields atomically."""
        return _ILocIndexer(self)

    @property
    def loc(self) -> _LocIndexer:
        """Label-based indexer slicing all aligned fields atomically."""
        return _LocIndexer(self)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        feature_cols: Sequence[str],
        target_col: str | None = None,
        t1_col: str | None = None,
        weight_col: str | None = None,
        label_schema: LabelSchema | str | None = None,
        reserved_columns: frozenset[str] = RESERVED_METADATA_COLUMNS,
    ) -> QuantDataset:
        """
        Construct a validated ``QuantDataset`` by extracting typed views from a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Source DataFrame containing feature and optional metadata columns.
        feature_cols : Sequence[str]
            Ordered feature column names extracted into ``X``.
        target_col : str or None, default None
            Optional target column name extracted into ``y``.
        t1_col : str or None, default None
            Optional horizon timestamp column name extracted into ``t1``.
        weight_col : str or None, default None
            Optional sample-weight column name extracted into ``sample_weight``.
        label_schema : LabelSchema or str or None, default None
            Explicit label schema (required when ``target_col`` is provided).
        reserved_columns : frozenset[str], default RESERVED_METADATA_COLUMNS
            Column names prohibited from appearing inside ``X.columns``.

        Returns
        -------
        QuantDataset
            Validated immutable dataset container.

        Raises
        ------
        TypeError
            If ``df`` is not a ``pd.DataFrame``.
        KeyError
            If any requested column in ``feature_cols`` is absent from ``df``.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be a pd.DataFrame, got {type(df).__name__}.")

        missing_feats = [c for c in feature_cols if c not in df.columns]
        if missing_feats:
            raise KeyError(f"Feature columns missing from DataFrame: {missing_feats}")

        X = df[list(feature_cols)]
        y = df[target_col] if target_col is not None else None
        t1 = df[t1_col] if t1_col is not None else None
        sample_weight = df[weight_col] if weight_col is not None else None

        return cls(
            X=X,
            y=y,
            t1=t1,
            sample_weight=sample_weight,
            label_schema=label_schema,
            reserved_columns=reserved_columns,
        )


def _normalise_index_for_overlap(index: pd.Index) -> pd.Index:
    """Normalise datetime-like indices to UTC so overlap checks catch mixed-TZ collisions."""
    if isinstance(index, pd.DatetimeIndex):
        return normalise_utc_index(index)
    if isinstance(index, pd.MultiIndex):
        if DEFAULT_DATETIME_LEVEL in index.names:
            return normalise_utc_index(index, datetime_level=DEFAULT_DATETIME_LEVEL)
        arrays = [index.get_level_values(i) for i in range(index.nlevels)]
        changed = False
        for i, lvl in enumerate(arrays):
            if isinstance(lvl, pd.DatetimeIndex):
                arrays[i] = normalise_utc_index(lvl)
                changed = True
        if changed:
            return pd.MultiIndex.from_arrays(arrays, names=list(index.names))
        return index
    if len(index) > 0 and (
        index.dtype == object or pd.api.types.is_string_dtype(index.dtype)
    ):
        try:
            return normalise_utc_index(index)
        except (TypeError, ValueError):
            return index
    return index


@dataclass(frozen=True)
class TrainTestSplit:
    """
    Immutable, leakage-verified train/test pair of ``QuantDataset`` instances.

    Parameters
    ----------
    train : QuantDataset
        Non-empty training partition.
    test : QuantDataset
        Hold-out test partition sharing identical ``feature_names`` and
        ``label_schema`` with ``train``.
    cutoff_date : pd.Timestamp or str or None, default None
        Optional chronological boundary enforcing ``train < cutoff_date``,
        ``train.t1 < cutoff_date``, and ``test >= cutoff_date`` in UTC.
    """

    train: QuantDataset
    test: QuantDataset
    cutoff_date: pd.Timestamp | str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.train, QuantDataset):
            raise TypeError(
                f"train must be a QuantDataset, got {type(self.train).__name__}."
            )
        if not isinstance(self.test, QuantDataset):
            raise TypeError(
                f"test must be a QuantDataset, got {type(self.test).__name__}."
            )
        if len(self.train) == 0:
            raise ValueError("TrainTestSplit train dataset must not be empty.")
        if self.train.feature_names != self.test.feature_names:
            raise ValueError(
                f"Feature column mismatch between train {self.train.feature_names} "
                f"and test {self.test.feature_names}."
            )
        if self.train.label_schema != self.test.label_schema:
            raise ValueError(
                f"LabelSchema mismatch between train ({self.train.label_schema}) "
                f"and test ({self.test.label_schema})."
            )

        train_idx_norm = _normalise_index_for_overlap(self.train.index)
        test_idx_norm = _normalise_index_for_overlap(self.test.index)
        overlap = train_idx_norm.intersection(test_idx_norm)
        if len(overlap) > 0:
            raise ValueError(
                f"TrainTestSplit has {len(overlap)} overlapping index entries between train and test."
            )

        if self.cutoff_date is not None:
            cutoff = normalise_utc_timestamp(self.cutoff_date)
            if pd.isna(cutoff):
                raise ValueError("cutoff_date cannot be NaT.")
            object.__setattr__(self, "cutoff_date", cutoff)

            train_dt = _extract_datetime_index_if_present(self.train.index)
            if train_dt is not None and (train_dt >= cutoff).any():
                raise ValueError(
                    f"Temporal leakage: train contains observations at or after cutoff_date {cutoff.isoformat()}."
                )

            if self.train.t1 is not None:
                if self.train.t1.isna().any():
                    raise ValueError(
                        "Horizon leakage risk: train.t1 contains missing/NaT timestamps."
                    )
                if (self.train.t1 >= cutoff).any():
                    raise ValueError(
                        f"Horizon leakage: train.t1 extends to or past cutoff_date {cutoff.isoformat()}."
                    )

            if len(self.test) > 0:
                test_dt = _extract_datetime_index_if_present(self.test.index)
                if test_dt is not None and (test_dt < cutoff).any():
                    raise ValueError(
                        f"Temporal leakage: test contains observations earlier than cutoff_date {cutoff.isoformat()}."
                    )


__all__ = [
    "LabelSchema",
    "QuantDataset",
    "TrainTestSplit",
]
