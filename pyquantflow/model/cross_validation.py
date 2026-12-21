"""Temporal purged and combinatorial purged cross-validators for panel FinML data."""

import math
from collections.abc import Generator
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

from pyquantflow.core.defaults import DEFAULT_DATETIME_LEVEL
from pyquantflow.core.panel import align_t1_to_X, normalise_utc_timestamps


def _validate_int_param(
    value: object,
    name: str,
    *,
    min_value: int,
    max_exclusive: int | None = None,
) -> int:
    """Validate an integer hyperparameter, rejecting booleans and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(  # noqa: TRY004
            f"{name} must be an integer, got {type(value).__name__}: {value!r}."
        )
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {int_val}.")
    if max_exclusive is not None and int_val >= max_exclusive:
        raise ValueError(f"{name} must be < {max_exclusive}, got {int_val}.")
    return int_val


def _validate_embargo_pct(value: object) -> float:
    """Validate embargo_pct lies in [0.0, 1.0) and is finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(  # noqa: TRY004
            f"embargo_pct must be a finite float in [0.0, 1.0), got {type(value).__name__}: {value!r}."
        )
    float_val = float(value)
    if not math.isfinite(float_val) or not (0.0 <= float_val < 1.0):
        raise ValueError(
            f"embargo_pct must be a finite float in [0.0, 1.0), got {value!r}."
        )
    return float_val


def _extract_times_index(
    X: pd.DataFrame | pd.Series, datetime_level: str | int
) -> pd.Index:
    """Extract the datetime index or MultiIndex level from ``X``."""
    idx = X.index
    if isinstance(idx, pd.MultiIndex):
        return idx.get_level_values(datetime_level)
    return idx


def _prepare_temporal_arrays(
    X: pd.DataFrame | pd.Series,
    t1: pd.Series | str | None,
    datetime_level: str | int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Normalise observation timestamps ``t0`` and optional horizon timestamps ``t1``
    to UTC-aligned numpy ``datetime64`` arrays with a common unit.

    When ``t1 is None`` and ``X`` uses a non-boolean integer ordinal index
    (e.g., ``RangeIndex``), returns ordinal coordinates directly without
    epoch-nanosecond coercion. Supplying ``t1`` with an integer index continues
    to raise ``TypeError``.

    Returns ``(times_arr, unique_times, t1_arr, effective_t1_arr)``.
    For observations where ``t1`` is ``NaT``, ``effective_t1_arr`` falls back to
    ``t0`` so that any ``NaT``-horizon training sample whose ``t0`` lies within
    ``[test_min, effective_test_max]`` is strictly purged.
    """
    raw_times = _extract_times_index(X, datetime_level)
    is_integer_ordinal = pd.api.types.is_integer_dtype(
        raw_times.dtype
    ) and not pd.api.types.is_bool_dtype(raw_times.dtype)
    if is_integer_ordinal and t1 is None:
        if raw_times.isna().any():
            raise ValueError("X integer index contains missing (NA) values.")
        times_arr = raw_times.to_numpy()
        unique_times = np.sort(np.unique(times_arr))
        return times_arr, unique_times, None, None

    times_arr = normalise_utc_timestamps(raw_times).dt.tz_convert(None).to_numpy()
    if np.isnat(times_arr).any():
        raise ValueError("X datetime index contains NaT timestamps.")

    if t1 is not None:
        aligned_t1 = align_t1_to_X(X, t1, datetime_level=datetime_level)
        t1_arr = aligned_t1.dt.tz_convert(None).to_numpy()
        common_dtype = np.result_type(times_arr.dtype, t1_arr.dtype)
        times_arr = times_arr.astype(common_dtype, copy=False)
        t1_arr = t1_arr.astype(common_dtype, copy=False)
        effective_t1_arr: np.ndarray | None = np.where(
            np.isnat(t1_arr), times_arr, t1_arr
        )
    else:
        t1_arr = None
        effective_t1_arr = None

    unique_times = np.sort(np.unique(times_arr))
    return times_arr, unique_times, t1_arr, effective_t1_arr


class PurgedKFoldCV(BaseCrossValidator):
    """
    sklearn-compatible Purged K-Fold cross-validator with embargo.

    This cross-validator splits time-series data while preventing temporal leakage
    by purging observations in the training set whose evaluation period overlaps
    with the test set, and optionally embargoing periods after the test set.

    Supports single-asset and multi-asset datasets (via MultiIndex) as well as
    per-call ``t1`` routing via ``split(X, y, groups, t1=...)`` and scikit-learn
    metadata routing (``set_split_request(t1=True)``).

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds. Must be an integer >= 2.
    t1 : pd.Series or str, optional
        Event end times (aligned to ``X`` via ``pyquantflow.core.panel.align_t1_to_X``).
        If a string is passed, it is treated as the column name in ``X`` containing
        event end times. If None, purging is disabled unless per-call ``t1`` is
        supplied to ``split``.
    embargo_pct : float, default=0.01
        Fraction of the dataset's unique timestamps to embargo after each test fold
        to prevent subsequent train-fold leakage. Must lie in ``[0.0, 1.0)``.
    datetime_level : str or int, default="datetime"
        Name or index of the datetime level in a MultiIndex. Ignored if ``X``
        has a standard single-level index.
    """

    def __init__(
        self,
        n_splits: int = 5,
        t1: pd.Series | str | None = None,
        embargo_pct: float = 0.01,
        datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
    ) -> None:
        _validate_int_param(n_splits, "n_splits", min_value=2)
        _validate_embargo_pct(embargo_pct)
        self.n_splits = n_splits
        self.t1 = t1
        self.embargo_pct = embargo_pct
        self.datetime_level = datetime_level

    def get_n_splits(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray | None = None,
        y: pd.Series | np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> int:
        """
        Return the number of splitting iterations in the cross-validator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), optional
            Training data.
        y : array-like of shape (n_samples,), optional
            Target variable.
        groups : array-like of shape (n_samples,), optional
            Group labels (unused; maintained for scikit-learn compatibility).

        Returns
        -------
        int
            Number of splits.
        """
        return self.n_splits

    def _extract_times(self, X: pd.DataFrame) -> pd.Index:
        """Extract the datetime index from ``X``."""
        return _extract_times_index(X, self.datetime_level)

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        groups: np.ndarray | None = None,
        t1: pd.Series | str | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test sets.

        Parameters
        ----------
        X : pd.DataFrame
            Training data containing the features. The index must either be
            a datetime-like index, a MultiIndex with a datetime level, or an
            integer ordinal index (e.g., ``RangeIndex``) when ``t1`` is None.
        y : pd.Series or np.ndarray, optional
            The target variable for supervised learning problems.
        groups : np.ndarray, optional
            Group labels (unused; maintained for scikit-learn compatibility).
        t1 : pd.Series or str, optional
            Per-call event end times overriding ``self.t1`` for this split
            without mutating ``self.t1``. Routable via scikit-learn metadata
            routing (``set_split_request(t1=True)``).

        Yields
        ------
        train : np.ndarray
            The training set positional indices for that split.
        test : np.ndarray
            The testing set positional indices for that split.
        """
        active_t1 = self.t1 if t1 is None else t1
        times_arr, unique_times, t1_arr, effective_t1_arr = _prepare_temporal_arrays(
            X, active_t1, self.datetime_level
        )

        n_unique = len(unique_times)
        if n_unique < self.n_splits:
            raise ValueError(
                f"Cannot have n_splits={self.n_splits} greater than the number of "
                f"unique timestamps ({n_unique})."
            )

        embargo = (
            math.ceil(n_unique * self.embargo_pct) if self.embargo_pct > 0.0 else 0
        )
        folds = np.array_split(unique_times, self.n_splits)

        for test_times in folds:
            test_min = test_times[0]
            test_max = test_times[-1]

            test_mask = np.isin(times_arr, test_times)

            if t1_arr is not None and effective_t1_arr is not None:
                test_t1s = t1_arr[test_mask]
                valid_test_t1s = test_t1s[~np.isnat(test_t1s)]
                effective_test_max = (
                    max(test_max, valid_test_t1s.max())
                    if len(valid_test_t1s) > 0
                    else test_max
                )
                # Purge any training sample whose [t0, effective_t1] overlaps
                # [test_min, effective_test_max] (including NaT t1 with t0 in bounds).
                purge_mask = (times_arr <= effective_test_max) & (
                    effective_t1_arr >= test_min
                )
            else:
                effective_test_max = test_max
                purge_mask = np.zeros(len(X), dtype=bool)

            if embargo > 0:
                embargo_start = int(
                    np.searchsorted(unique_times, effective_test_max, side="right")
                )
                embargo_end = min(embargo_start + embargo, n_unique)
                embargo_times = unique_times[embargo_start:embargo_end]
                embargo_mask = np.isin(times_arr, embargo_times)
            else:
                embargo_mask = np.zeros(len(X), dtype=bool)

            train_mask = ~(test_mask | embargo_mask | purge_mask)

            yield np.where(train_mask)[0], np.where(test_mask)[0]


class CombinatorialPurgedKFold(BaseCrossValidator):
    """
    Combinatorial Purged K-Fold cross-validator with temporal slicing.

    Splits panel data along **temporal boundaries** (unique datetimes)
    rather than raw integer row counts. This ensures that all tickers
    for a given datetime are kept entirely within either the train or
    test set, preserving cross-sectional integrity.

    ``purge_limit`` and ``embargo_limit`` are expressed as counts of
    *unique datetimes* to exclude, not row counts.

    Parameters
    ----------
    n_splits : int, default=5
        Number of temporal blocks to divide the timeline into. Must be >= 2.
    n_test_splits : int, default=2
        Number of blocks to allocate to the test set per combination.
        Must satisfy ``1 <= n_test_splits < n_splits``.
    t1 : pd.Series or str, optional
        Event end times (aligned via ``pyquantflow.core.panel.align_t1_to_X``).
    purge_limit : int, default=0
        Number of unique datetimes to purge (drop from train) immediately
        **before** each test block boundary. Must be >= 0.
    embargo_limit : int, default=0
        Number of unique datetimes to embargo (drop from train) immediately
        **after** each test block boundary. Must be >= 0.
    datetime_level : str or int, default="datetime"
        Name or index of the datetime level in a MultiIndex. Ignored
        if ``X`` has a standard single-level index.
    """

    def __init__(
        self,
        n_splits: int = 5,
        n_test_splits: int = 2,
        t1: pd.Series | str | None = None,
        purge_limit: int = 0,
        embargo_limit: int = 0,
        datetime_level: str | int = DEFAULT_DATETIME_LEVEL,
    ) -> None:
        n_splits_val = _validate_int_param(n_splits, "n_splits", min_value=2)
        _validate_int_param(
            n_test_splits,
            "n_test_splits",
            min_value=1,
            max_exclusive=n_splits_val,
        )
        _validate_int_param(purge_limit, "purge_limit", min_value=0)
        _validate_int_param(embargo_limit, "embargo_limit", min_value=0)
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.t1 = t1
        self.purge_limit = purge_limit
        self.embargo_limit = embargo_limit
        self.datetime_level = datetime_level

    def _extract_times(self, X: pd.DataFrame) -> pd.Index:
        """Extract the datetime values from ``X``'s index."""
        return _extract_times_index(X, self.datetime_level)

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        groups: np.ndarray | None = None,
        t1: pd.Series | str | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate combinatorial train/test index splits.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix with a datetime index, a MultiIndex containing
            ``datetime_level``, or an integer ordinal index (e.g.,
            ``RangeIndex``) when ``t1`` is None.
        y : pd.Series or np.ndarray, optional
            Target variable (unused; maintained for scikit-learn compatibility).
        groups : np.ndarray, optional
            Group labels (unused; maintained for scikit-learn compatibility).
        t1 : pd.Series or str, optional
            Per-call event end times overriding ``self.t1`` for this split
            without mutating ``self.t1``. Routable via scikit-learn metadata
            routing (``set_split_request(t1=True)``).

        Yields
        ------
        train : np.ndarray
            The training set positional indices for that split.
        test : np.ndarray
            The testing set positional indices for that split.
        """
        active_t1 = self.t1 if t1 is None else t1
        times_arr, unique_times, t1_arr, effective_t1_arr = _prepare_temporal_arrays(
            X, active_t1, self.datetime_level
        )

        n_unique = len(unique_times)
        if n_unique < self.n_splits:
            raise ValueError(
                f"Cannot have n_splits={self.n_splits} greater than the number of "
                f"unique timestamps ({n_unique})."
            )

        # Divide the unique-timestamp timeline evenly into n_splits non-empty blocks
        index_blocks = np.array_split(np.arange(n_unique), self.n_splits)
        block_bounds = [(int(block[0]), int(block[-1]) + 1) for block in index_blocks]

        for test_blocks in combinations(range(self.n_splits), self.n_test_splits):
            test_dt_indices: set[int] = set()
            for i in test_blocks:
                start_idx, end_idx = block_bounds[i]
                test_dt_indices.update(range(start_idx, end_idx))

            test_times = unique_times[sorted(test_dt_indices)]
            test_mask = np.isin(times_arr, test_times)

            purge_dt_indices: set[int] = set()
            embargo_dt_indices: set[int] = set()
            horizon_purge_mask = np.zeros(len(X), dtype=bool)

            for i in test_blocks:
                test_start_idx, test_end_idx = block_bounds[i]
                test_block_min = unique_times[test_start_idx]
                test_block_max = unique_times[test_end_idx - 1]

                if t1_arr is not None and effective_t1_arr is not None:
                    block_test_mask = (times_arr >= test_block_min) & (
                        times_arr <= test_block_max
                    )
                    block_t1s = t1_arr[block_test_mask]
                    valid_block_t1s = block_t1s[~np.isnat(block_t1s)]
                    effective_block_max = (
                        max(test_block_max, valid_block_t1s.max())
                        if len(valid_block_t1s) > 0
                        else test_block_max
                    )
                    # Purge training samples whose [t0, effective_t1] intersects
                    # [test_block_min, effective_block_max].
                    horizon_purge_mask |= (times_arr <= effective_block_max) & (
                        effective_t1_arr >= test_block_min
                    )

                    if self.embargo_limit > 0:
                        embargo_start = int(
                            np.searchsorted(
                                unique_times, effective_block_max, side="right"
                            )
                        )
                        embargo_end = min(n_unique, embargo_start + self.embargo_limit)
                        embargo_dt_indices.update(range(embargo_start, embargo_end))
                elif self.embargo_limit > 0:
                    embargo_end = min(n_unique, test_end_idx + self.embargo_limit)
                    embargo_dt_indices.update(range(test_end_idx, embargo_end))

                if self.purge_limit > 0:
                    purge_start = max(0, test_start_idx - self.purge_limit)
                    purge_dt_indices.update(range(purge_start, test_start_idx))

            discrete_indices = (purge_dt_indices | embargo_dt_indices) - test_dt_indices
            discrete_mask = (
                np.isin(times_arr, unique_times[sorted(discrete_indices)])
                if discrete_indices
                else np.zeros(len(X), dtype=bool)
            )

            train_mask = ~(test_mask | discrete_mask | horizon_purge_mask)

            yield np.where(train_mask)[0], np.where(test_mask)[0]

    def get_n_splits(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray | None = None,
        y: pd.Series | np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> int:
        """Return the combinatorial number of splits ``C(n_splits, n_test_splits)``."""
        return math.comb(self.n_splits, self.n_test_splits)
