from collections.abc import Generator
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator


class PurgedKFoldCV(BaseCrossValidator):
    """
    sklearn-compatible Purged K-Fold cross-validator with embargo.

    This cross validator splits time-series data while properly addressing leakage
    by purging observations in the training set whose evaluation period overlaps
    with the test set, and optionally embargoing periods after the test set.

    Supports single-asset and multi-asset datasets (via MultiIndex).
    Works with triple-barrier event end times (`t1`). Can accept `t1` as an
    external `pd.Series` or dynamically extract it from the input features DataFrame
    `X` if a column name string is provided.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds. Must be at least 2.
    t1 : pd.Series or str, optional
        Event end times (should have the same index as X).
        If a string is passed, it is assumed to be the column name in `X`
        containing the event end times. If None, purging is completely disabled
        but embargoing still applies.
    embargo_pct : float, default=0.01
        Fraction of the dataset's unique times to embargo after each test fold
        to prevent subsequent train fold leakage.
    datetime_level : str or int, default="datetime"
        Name or index of the datetime level in a MultiIndex. Ignored if `X`
        has a standard DatetimeIndex.
    """

    def __init__(
        self,
        n_splits: int = 5,
        t1: pd.Series | str | None = None,
        embargo_pct: float = 0.01,
        datetime_level: str | int = "datetime",
    ) -> None:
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
        Returns the number of splitting iterations in the cross-validator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), optional
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,), optional
            The target variable for supervised learning problems.
        groups : array-like of shape (n_samples,), optional
            Group labels for the samples used while splitting the dataset into
            train/test set.

        Returns
        -------
        int
            Number of splits.
        """
        return self.n_splits

    def _extract_times(self, X: pd.DataFrame) -> pd.Index:
        """
        Extract the datetime index from X.

        Parameters
        ----------
        X : pd.DataFrame
            The input DataFrame containing a standard DatetimeIndex or MultiIndex.

        Returns
        -------
        pd.Index
            The extracted datetime index.
        """
        idx = X.index
        if isinstance(idx, pd.MultiIndex):
            return idx.get_level_values(self.datetime_level)
        return idx

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test sets.

        Parameters
        ----------
        X : pd.DataFrame
            Training data containing the features. The index must either be
            a chronological DatetimeIndex or a MultiIndex with a datetime level.
        y : pd.Series or np.ndarray, optional
            The target variable for supervised learning problems.
        groups : np.ndarray, optional
            Group labels for the samples used while splitting the dataset into
            train/test set. Not used by this splitter, maintained for compatibility.

        Yields
        ------
        train : np.ndarray
            The training set indices for that split.
        test : np.ndarray
            The testing set indices for that split.
        """
        # 1. Extract times as a Series to safely execute vectorized logic
        times = pd.to_datetime(pd.Series(self._extract_times(X)))
        if times.dt.tz is not None:
            times = times.dt.tz_convert(None)

        # 2. Get chronological boundaries (No need to sort X itself!)
        unique_times = np.sort(times.unique())
        n_unique = len(unique_times)

        fold_size = n_unique // self.n_splits
        embargo = int(n_unique * self.embargo_pct)

        # 3. Safely align t1 to X without crashing on duplicate indices
        if self.t1 is not None:
            if isinstance(self.t1, str):
                t1_raw = X[self.t1].values
            elif isinstance(self.t1, pd.Series):
                t1_series = self.t1
                if isinstance(X.index, pd.MultiIndex):
                    if self.datetime_level in X.index.names or (
                        isinstance(self.datetime_level, int)
                        and self.datetime_level < X.index.nlevels
                    ):
                        raw_times = X.index.get_level_values(self.datetime_level)
                    else:
                        raw_times = X.index.get_level_values(0)

                    if not isinstance(t1_series.index, pd.MultiIndex):
                        lookup_idx = raw_times
                        if (
                            getattr(lookup_idx, "tz", None) is not None
                            and getattr(t1_series.index, "tz", None) is None
                        ):
                            lookup_idx = lookup_idx.tz_convert(None)
                        elif (
                            getattr(lookup_idx, "tz", None) is None
                            and getattr(t1_series.index, "tz", None) is not None
                        ):
                            lookup_idx = lookup_idx.tz_localize(t1_series.index.tz)
                        t1_raw = t1_series.reindex(lookup_idx).values
                    elif t1_series.index.equals(X.index):
                        t1_raw = t1_series.values
                    else:
                        t1_raw = t1_series.reindex(X.index).values
                else:
                    if len(t1_series) == len(X) and t1_series.index.equals(X.index):
                        t1_raw = t1_series.values
                    elif X.index.is_unique and t1_series.index.is_unique:
                        t1_raw = t1_series.reindex(X.index).values
                    else:
                        t1_raw = t1_series.iloc[: len(X)].values
            else:
                t1_raw = np.asarray(self.t1)

            t1_times = pd.to_datetime(t1_raw)
            if getattr(t1_times, "tz", None) is not None:
                t1_times = t1_times.tz_convert(None)
        else:
            t1_times = pd.to_datetime(pd.Series([pd.NaT] * len(X)).values)

        times_arr = times.values

        for k in range(self.n_splits):
            test_start = k * fold_size
            test_end = (k + 1) * fold_size if k < self.n_splits - 1 else n_unique

            test_times = unique_times[test_start:test_end]
            test_min = test_times.min()
            test_max = test_times.max()

            test_mask = np.isin(times_arr, test_times)

            if self.t1 is not None:
                # Maximum resolution timestamp of any event in the test fold
                test_t1s = t1_times[test_mask]
                valid_test_t1s = test_t1s[~pd.isna(test_t1s)]
                effective_test_max = (
                    max(test_max, valid_test_t1s.max())
                    if len(valid_test_t1s) > 0
                    else test_max
                )
                # Purge any training sample whose [t0, t1] overlaps [test_min, effective_test_max]
                purge_mask = (times_arr <= effective_test_max) & (t1_times >= test_min)
            else:
                effective_test_max = test_max
                purge_mask = np.zeros(len(X), dtype=bool)

            target_max = pd.Timestamp(effective_test_max)
            if target_max.tz is not None:
                target_max = target_max.tz_convert(None)
            target_max_dt64 = np.datetime64(target_max, "ns")

            embargo_start = int(
                np.searchsorted(unique_times, target_max_dt64, side="right")
            )
            embargo_end = min(embargo_start + embargo, n_unique)
            embargo_times = unique_times[embargo_start:embargo_end]
            embargo_mask = np.isin(times_arr, embargo_times)

            train_mask = ~(test_mask | embargo_mask | purge_mask)

            yield np.where(train_mask)[0], np.where(test_mask)[0]


class CombinatorialPurgedKFold(BaseCrossValidator):
    """
    Combinatorial Purged K-Fold cross-validator with temporal slicing.

    Splits panel data along **temporal boundaries** (unique datetimes)
    rather than raw integer row counts.  This ensures that all tickers
    for a given datetime are kept entirely within either the train or
    test set, preserving cross-sectional integrity.

    ``purge_limit`` and ``embargo_limit`` are expressed as counts of
    *unique datetimes* to exclude, not row counts.

    Parameters
    ----------
    n_splits : int, default=5
        Number of temporal blocks to divide the timeline into.
    n_test_splits : int, default=2
        Number of blocks to allocate to the test set per combination.
    t1 : pd.Series or str, optional
        Event end times (should have the same index or datetime level as X).
    purge_limit : int, default=0
        Number of unique datetimes to purge (drop from train) immediately
        **before** each test block boundary.
    embargo_limit : int, default=0
        Number of unique datetimes to embargo (drop from train) immediately
        **after** each test block boundary.
    datetime_level : str or int, default="datetime"
        Name or index of the datetime level in a MultiIndex.  Ignored
        if ``X`` has a standard DatetimeIndex.
    """

    def __init__(
        self,
        n_splits=5,
        n_test_splits=2,
        t1=None,
        purge_limit=0,
        embargo_limit=0,
        datetime_level="datetime",
    ):
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.t1 = t1
        self.purge_limit = purge_limit
        self.embargo_limit = embargo_limit
        self.datetime_level = datetime_level

    def _extract_times(self, X) -> pd.Index:
        """Extract the datetime values from X's index."""
        idx = X.index
        if isinstance(idx, pd.MultiIndex):
            return idx.get_level_values(self.datetime_level)
        return idx

    def split(self, X, y=None, groups=None):
        # 1. Extract and normalise datetimes
        times = pd.to_datetime(pd.Series(self._extract_times(X)))
        if times.dt.tz is not None:
            times = times.dt.tz_convert(None)

        unique_times = np.sort(times.unique())
        n_unique = len(unique_times)

        # 2. Divide the *timeline* into N blocks
        block_size = n_unique // self.n_splits
        block_bounds = [
            (i * block_size, (i + 1) * block_size) for i in range(self.n_splits)
        ]
        # Ensure last block covers remainder
        block_bounds[-1] = (block_bounds[-1][0], n_unique)

        # Align t1
        if self.t1 is not None:
            if isinstance(self.t1, str):
                t1_raw = X[self.t1].values
            elif isinstance(self.t1, pd.Series):
                t1_series = self.t1
                if isinstance(X.index, pd.MultiIndex):
                    if self.datetime_level in X.index.names or (
                        isinstance(self.datetime_level, int)
                        and self.datetime_level < X.index.nlevels
                    ):
                        raw_times = X.index.get_level_values(self.datetime_level)
                    else:
                        raw_times = X.index.get_level_values(0)

                    if not isinstance(t1_series.index, pd.MultiIndex):
                        lookup_idx = raw_times
                        if (
                            getattr(lookup_idx, "tz", None) is not None
                            and getattr(t1_series.index, "tz", None) is None
                        ):
                            lookup_idx = lookup_idx.tz_convert(None)
                        elif (
                            getattr(lookup_idx, "tz", None) is None
                            and getattr(t1_series.index, "tz", None) is not None
                        ):
                            lookup_idx = lookup_idx.tz_localize(t1_series.index.tz)
                        t1_raw = t1_series.reindex(lookup_idx).values
                    elif t1_series.index.equals(X.index):
                        t1_raw = t1_series.values
                    else:
                        t1_raw = t1_series.reindex(X.index).values
                else:
                    if len(t1_series) == len(X) and t1_series.index.equals(X.index):
                        t1_raw = t1_series.values
                    elif X.index.is_unique and t1_series.index.is_unique:
                        t1_raw = t1_series.reindex(X.index).values
                    else:
                        t1_raw = t1_series.iloc[: len(X)].values
            else:
                t1_raw = np.asarray(self.t1)

            t1_times = pd.to_datetime(t1_raw)
            if getattr(t1_times, "tz", None) is not None:
                t1_times = t1_times.tz_convert(None)
        else:
            t1_times = None

        times_array = times.values

        # 3. Generate all combinations of k test blocks
        all_block_indices = list(range(self.n_splits))

        for test_blocks in combinations(all_block_indices, self.n_test_splits):
            test_blocks = sorted(test_blocks)

            # Collect test datetimes
            test_dt_set = set()
            for i in test_blocks:
                start_idx, end_idx = block_bounds[i]
                test_dt_set.update(unique_times[start_idx:end_idx])

            test_mask = np.isin(times_array, np.array(list(test_dt_set)))

            # Collect purge and embargo datetime sets
            purge_dt_set = set()
            embargo_dt_set = set()
            horizon_purge_mask = np.zeros(len(X), dtype=bool)

            for i in test_blocks:
                test_start_idx, test_end_idx = block_bounds[i]
                test_block_min = unique_times[test_start_idx]
                test_block_max = unique_times[test_end_idx - 1]

                if t1_times is not None:
                    # Compute active test bounds for this test block
                    block_test_mask = (times_array >= test_block_min) & (
                        times_array <= test_block_max
                    )
                    block_t1s = t1_times[block_test_mask]
                    valid_block_t1s = block_t1s[~pd.isna(block_t1s)]
                    effective_block_max = (
                        max(test_block_max, valid_block_t1s.max())
                        if len(valid_block_t1s) > 0
                        else test_block_max
                    )
                    # Purge training samples whose [t0, t1] intersects [test_block_min, effective_block_max]
                    horizon_purge_mask |= (times_array <= effective_block_max) & (
                        t1_times >= test_block_min
                    )

                    # Embargo follows effective_block_max
                    if self.embargo_limit > 0:
                        target_max = pd.Timestamp(effective_block_max)
                        if target_max.tz is not None:
                            target_max = target_max.tz_convert(None)
                        target_max_dt64 = np.datetime64(target_max, "ns")

                        embargo_start = int(
                            np.searchsorted(
                                unique_times, target_max_dt64, side="right"
                            )
                        )
                        embargo_end = min(n_unique, embargo_start + self.embargo_limit)
                        for dt_idx in range(embargo_start, embargo_end):
                            embargo_dt_set.add(unique_times[dt_idx])
                else:
                    # Embargo: drop unique datetimes immediately AFTER the test block
                    embargo_end = min(n_unique, test_end_idx + self.embargo_limit)
                    for dt_idx in range(test_end_idx, embargo_end):
                        embargo_dt_set.add(unique_times[dt_idx])

                # Purge: drop unique datetimes immediately BEFORE the test block
                if self.purge_limit > 0:
                    purge_start = max(0, test_start_idx - self.purge_limit)
                    for dt_idx in range(purge_start, test_start_idx):
                        purge_dt_set.add(unique_times[dt_idx])

            # Remove any purge/embargo datetimes that fall inside a test block
            # (they are already excluded from training by being in test)
            purge_dt_set -= test_dt_set
            embargo_dt_set -= test_dt_set

            # Build excluded mask
            discrete_excluded = purge_dt_set | embargo_dt_set
            discrete_mask = (
                np.isin(times_array, np.array(list(discrete_excluded)))
                if discrete_excluded
                else np.zeros(len(X), dtype=bool)
            )

            train_mask = ~(test_mask | discrete_mask | horizon_purge_mask)

            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None):
        from math import comb

        return comb(self.n_splits, self.n_test_splits)
