import math
import unittest
from math import comb

import numpy as np
import pandas as pd
import pytest
import sklearn
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

from pyquantflow.core.panel import align_t1_to_X, normalise_utc_timestamps
from pyquantflow.model.cross_validation import CombinatorialPurgedKFold, PurgedKFoldCV
from tests.strategies import (
    event_horizon_series,
    mixed_tz_panel,
    multi_asset_panel,
    non_unique_index_frame,
)

pytestmark = pytest.mark.offline


class TestPurgedKFoldCV(unittest.TestCase):
    def test_get_n_splits_default(self):
        """Test get_n_splits with default initialization parameters."""
        cv = PurgedKFoldCV()
        self.assertEqual(cv.get_n_splits(), 5)

    def test_get_n_splits_custom(self):
        """Test get_n_splits with custom initialization parameter."""
        cv = PurgedKFoldCV(n_splits=10)
        self.assertEqual(cv.get_n_splits(), 10)

    def test_get_n_splits_with_arguments(self):
        """Test get_n_splits when passing arguments like X, y, groups."""
        cv = PurgedKFoldCV(n_splits=3)
        X = pd.DataFrame({"a": [1, 2, 3]})
        y = pd.Series([1, 0, 1])
        groups = np.array([1, 2, 3])
        self.assertEqual(cv.get_n_splits(X=X, y=y, groups=groups), 3)

    def test_split_tz_aware_index_and_t1_epoch_alignment(self):
        """BUG-07: When X.index and t1 carry non-UTC timezones, tz_convert(None)
        must preserve epoch alignment so no sample is double-counted or silently
        dropped from either train or test across all folds."""
        # Build a UTC-indexed frame and localise to Sydney to force the bug path
        dates_utc = pd.date_range("2020-01-01", periods=60, freq="B", tz="UTC")
        dates_sydney = dates_utc.tz_convert("Australia/Sydney")

        t1_utc = dates_utc + pd.Timedelta(days=2)
        t1_sydney = t1_utc.tz_convert("Australia/Sydney")

        X = pd.DataFrame({"feature": range(60)}, index=dates_sydney)
        X["t1"] = t1_sydney.values  # store as Sydney-aware Timestamps

        cv = PurgedKFoldCV(n_splits=3, t1="t1", embargo_pct=0.0)
        all_test_indices: list[int] = []

        for train_idx, test_idx in cv.split(X):
            all_test_indices.extend(test_idx.tolist())
            # Train and test must be disjoint
            self.assertTrue(
                set(train_idx).isdisjoint(set(test_idx)),
                "Train and test index sets must be disjoint.",
            )

        # Every sample must appear in at least one test fold
        self.assertEqual(
            sorted(set(all_test_indices)),
            list(range(len(X))),
            "Every sample must appear in exactly one test fold.",
        )

    def test_split_t1_with_nat_does_not_raise(self):
        """BUG-07: pd.NaT values in t1 must pass through tz_convert(None) without
        raising TypeError and without dropping any rows."""
        dates = pd.date_range("2020-01-01", periods=30, freq="B", tz="UTC")
        t1 = pd.Series(
            [
                pd.NaT if i % 5 == 0 else dates[i] + pd.Timedelta(days=1)
                for i in range(30)
            ],
            index=dates,
        )
        X = pd.DataFrame({"feature": range(30)}, index=dates)

        cv = PurgedKFoldCV(n_splits=3, t1=t1, embargo_pct=0.0)
        splits = list(cv.split(X))
        self.assertEqual(len(splits), 3)
        for train_idx, test_idx in splits:
            self.assertGreater(len(test_idx), 0)

    def test_split_tz_naive_index_unchanged(self):
        """BUG-07: When X.index is tz-naive the tz_convert path must not be entered
        and behaviour must be identical to the pre-fix baseline."""
        dates = pd.date_range("2020-01-01", periods=30, freq="B")  # tz-naive
        X = pd.DataFrame({"feature": range(30)}, index=dates)
        cv = PurgedKFoldCV(n_splits=3, embargo_pct=0.0)

        all_test: list[int] = []
        for train_idx, test_idx in cv.split(X):
            all_test.extend(test_idx.tolist())
            self.assertTrue(set(train_idx).isdisjoint(set(test_idx)))

        self.assertEqual(sorted(set(all_test)), list(range(30)))


# ---------------------------------------------------------------------------
# CombinatorialPurgedKFold — temporal slicing tests
# ---------------------------------------------------------------------------


def _build_panel(n_days=100, tickers=("AAA", "BBB", "CCC")):
    """Build a multi-asset panel DataFrame with (datetime, ticker) MultiIndex."""
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    rows = []
    for dt in dates:
        for tk in tickers:
            rows.append({"datetime": dt, "ticker": tk, "feature": np.random.randn()})
    df = pd.DataFrame(rows).set_index(["datetime", "ticker"]).sort_index()
    return df


class TestCombinatorialPurgedKFoldTemporal(unittest.TestCase):
    """Comprehensive tests for temporal CombinatorialPurgedKFold."""

    def setUp(self):
        self.tickers = ("AAA", "BBB", "CCC")
        self.n_days = 100
        self.panel = _build_panel(n_days=self.n_days, tickers=self.tickers)

    # --- Core: no datetime leakage ---

    def test_no_datetime_leakage(self):
        """No single datetime must exist in both train and test for any split."""
        cv = CombinatorialPurgedKFold(n_splits=5, n_test_splits=2)

        for train_idx, test_idx in cv.split(self.panel):
            train_times = set(self.panel.index[train_idx].get_level_values("datetime"))
            test_times = set(self.panel.index[test_idx].get_level_values("datetime"))
            self.assertTrue(
                train_times.isdisjoint(test_times),
                "Found datetime in both train and test sets.",
            )

    def test_all_tickers_kept_together(self):
        """Every datetime in the test set should have all tickers present."""
        cv = CombinatorialPurgedKFold(n_splits=5, n_test_splits=2)
        n_tickers = len(self.tickers)

        for train_idx, test_idx in cv.split(self.panel):
            test_df = self.panel.iloc[test_idx]
            counts = test_df.groupby(level="datetime").size()
            self.assertTrue(
                (counts == n_tickers).all(),
                f"Not all tickers present for some test dates: {counts[counts != n_tickers]}",
            )

    # --- Purge window ---

    def test_purge_window_correctness(self):
        """With purge_limit=2, the 2 unique datetimes before each test block
        must be excluded from training across all tickers."""
        purge_limit = 2
        cv = CombinatorialPurgedKFold(
            n_splits=5, n_test_splits=2, purge_limit=purge_limit
        )

        unique_times = np.sort(self.panel.index.get_level_values("datetime").unique())
        n_unique = len(unique_times)
        block_size = n_unique // 5

        for split_idx, (train_idx, test_idx) in enumerate(cv.split(self.panel)):
            train_times = set(self.panel.index[train_idx].get_level_values("datetime"))
            test_times = sorted(
                set(self.panel.index[test_idx].get_level_values("datetime"))
            )

            # Find block start indices for each contiguous test block
            # by locating positions in unique_times
            test_time_set = set(test_times)
            for i in range(5):
                start_idx = i * block_size
                block_start_dt = unique_times[start_idx]
                if block_start_dt in test_time_set:
                    # This block is a test block — check purge window
                    purge_start = max(0, start_idx - purge_limit)
                    for dt_idx in range(purge_start, start_idx):
                        purge_dt = unique_times[dt_idx]
                        if purge_dt not in test_time_set:
                            self.assertNotIn(
                                purge_dt,
                                train_times,
                                f"Split {split_idx}: purged datetime {purge_dt} "
                                f"found in training set.",
                            )

    # --- Embargo window ---

    def test_embargo_window_correctness(self):
        """With embargo_limit=3, the 3 unique datetimes after each test block
        must be excluded from training."""
        embargo_limit = 3
        cv = CombinatorialPurgedKFold(
            n_splits=5, n_test_splits=2, embargo_limit=embargo_limit
        )

        unique_times = np.sort(self.panel.index.get_level_values("datetime").unique())
        n_unique = len(unique_times)
        block_size = n_unique // 5

        for split_idx, (train_idx, test_idx) in enumerate(cv.split(self.panel)):
            train_times = set(self.panel.index[train_idx].get_level_values("datetime"))
            test_times = set(self.panel.index[test_idx].get_level_values("datetime"))

            for i in range(5):
                start_idx = i * block_size
                end_idx = (i + 1) * block_size if i < 4 else n_unique

                # Check if this block is a test block
                block_start_dt = unique_times[start_idx]
                if block_start_dt in test_times:
                    # Embargo: datetimes immediately AFTER the block
                    embargo_end = min(n_unique, end_idx + embargo_limit)
                    for dt_idx in range(end_idx, embargo_end):
                        embargo_dt = unique_times[dt_idx]
                        if embargo_dt not in test_times:
                            self.assertNotIn(
                                embargo_dt,
                                train_times,
                                f"Split {split_idx}: embargoed datetime "
                                f"{embargo_dt} found in training set.",
                            )

    # --- Combined purge + embargo row count ---

    def test_combined_purge_embargo_row_exclusion(self):
        """Purge+embargo should exclude the correct number of rows (accounting
        for panel width = number of tickers)."""
        purge_limit = 2
        embargo_limit = 1
        n_tickers = len(self.tickers)

        cv_no_excl = CombinatorialPurgedKFold(
            n_splits=5, n_test_splits=2, purge_limit=0, embargo_limit=0
        )
        cv_with_excl = CombinatorialPurgedKFold(
            n_splits=5,
            n_test_splits=2,
            purge_limit=purge_limit,
            embargo_limit=embargo_limit,
        )

        for (train_no, _), (train_yes, _) in zip(
            cv_no_excl.split(self.panel), cv_with_excl.split(self.panel)
        ):
            rows_removed = len(train_no) - len(train_yes)
            # Each purge/embargo datetime removes n_tickers rows, but only if
            # those datetimes are not already in the test set
            self.assertTrue(
                rows_removed >= 0,
                "Purge+embargo should never increase training rows.",
            )
            # At a minimum, at least some rows should be removed
            # (unless all purge/embargo fall inside test blocks already)
            if rows_removed > 0:
                self.assertEqual(
                    rows_removed % n_tickers,
                    0,
                    "Row removal should be a multiple of n_tickers.",
                )

    # --- get_n_splits ---

    def test_get_n_splits(self):
        """Verify the combinatorial count is correct."""
        cv = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2)
        self.assertEqual(cv.get_n_splits(), comb(6, 2))

        cv2 = CombinatorialPurgedKFold(n_splits=5, n_test_splits=3)
        self.assertEqual(cv2.get_n_splits(), comb(5, 3))

    def test_actual_splits_count_matches(self):
        """Number of yielded splits must equal get_n_splits."""
        cv = CombinatorialPurgedKFold(n_splits=5, n_test_splits=2)
        splits = list(cv.split(self.panel))
        self.assertEqual(len(splits), cv.get_n_splits())

    # --- Single-asset (non-MultiIndex) ---

    def test_single_asset_datetime_index(self):
        """Works correctly with a plain DatetimeIndex (single asset)."""
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        df = pd.DataFrame({"feature": np.random.randn(50)}, index=dates)
        df.index.name = "datetime"

        cv = CombinatorialPurgedKFold(
            n_splits=5, n_test_splits=2, purge_limit=1, embargo_limit=1
        )

        for train_idx, test_idx in cv.split(df):
            train_times = set(df.index[train_idx])
            test_times = set(df.index[test_idx])
            self.assertTrue(train_times.isdisjoint(test_times))

    # --- Edge case: purge/embargo overlap with adjacent test blocks ---

    def test_adjacent_test_blocks_purge_overlap(self):
        """When two test blocks are adjacent, purge/embargo datetimes that fall
        inside the other test block should not cause issues."""
        cv = CombinatorialPurgedKFold(
            n_splits=4, n_test_splits=2, purge_limit=5, embargo_limit=5
        )

        for train_idx, test_idx in cv.split(self.panel):
            train_times = set(self.panel.index[train_idx].get_level_values("datetime"))
            test_times = set(self.panel.index[test_idx].get_level_values("datetime"))
            self.assertTrue(train_times.isdisjoint(test_times))

    def test_combinatorial_purged_kfold_with_t1(self):
        """CombinatorialPurgedKFold with t1 purges overlapping training samples."""
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        t1 = dates + pd.Timedelta(days=5)
        df = pd.DataFrame({"feature": range(50), "t1": t1}, index=dates)
        cv = CombinatorialPurgedKFold(n_splits=5, n_test_splits=2, t1="t1")
        for train_idx, test_idx in cv.split(df):
            train_t0 = dates[train_idx]
            train_t1 = t1[train_idx]
            # For each contiguous test block, verify no training sample overlaps its horizon
            test_times = np.sort(dates[test_idx].unique())
            # Group into contiguous blocks where step is 1 business day
            diffs = pd.Series(test_times).diff()
            split_points = np.where(diffs > pd.Timedelta(days=3))[0]
            blocks = np.split(test_times, split_points)
            for block in blocks:
                if len(block) == 0:
                    continue
                block_mask = np.isin(dates, block)
                block_min = block.min()
                block_max_t1 = t1[block_mask].max()
                overlap = (train_t0 <= block_max_t1) & (train_t1 >= block_min)
                self.assertFalse(
                    overlap.any(),
                    "Training sample overlapped with active test block horizon in CombinatorialPurgedKFold",
                )


# ---------------------------------------------------------------------------
# AGY-85 — Purged & Combinatorial Cross-Validation Integrity Contracts
# ---------------------------------------------------------------------------


def _build_mixed_tz_multiindex_from_map(
    data_map: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build a raw mixed-offset object-dtype MultiIndex panel from a ticker dict."""
    frames = []
    for ticker, df in data_map.items():
        sub = pd.DataFrame(
            {
                "feature": np.asarray(df["Close"], dtype=float),
                "datetime": df.index.astype(object),
                "ticker": ticker,
            }
        )
        frames.append(sub)
    return pd.concat(frames, ignore_index=True).set_index(["datetime", "ticker"])


def _assert_zero_purged_cv_leakage(
    X: pd.DataFrame,
    t1_aligned: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_splits: int,
    embargo_bars: int,
    datetime_level: str | int = "datetime",
) -> None:
    """Assert zero horizon/NaT/embargo leakage across all PurgedKFoldCV folds."""
    raw_times = (
        X.index.get_level_values(datetime_level)
        if isinstance(X.index, pd.MultiIndex)
        else X.index
    )
    t0_ns = normalise_utc_timestamps(raw_times).dt.tz_convert(None).to_numpy()
    t1_ns = t1_aligned.dt.tz_convert(None).to_numpy()
    common = np.result_type(t0_ns.dtype, t1_ns.dtype)
    t0 = t0_ns.astype(common, copy=False)
    t1 = t1_ns.astype(common, copy=False)
    eff_t1 = np.where(np.isnat(t1), t0, t1)
    unique_times = np.sort(np.unique(t0))

    assert len(splits) == n_splits
    for train_idx, test_idx in splits:
        assert set(train_idx).isdisjoint(set(test_idx))
        assert len(test_idx) > 0
        if len(train_idx) == 0:
            continue

        test_min = t0[test_idx].min()
        test_max = t0[test_idx].max()
        test_t1 = t1[test_idx]
        valid_test_t1 = test_t1[~np.isnat(test_t1)]
        effective_test_max = (
            max(test_max, valid_test_t1.max()) if len(valid_test_t1) > 0 else test_max
        )

        # 1. No training [t0, effective_t1] may overlap [test_min, effective_test_max]
        train_t0 = t0[train_idx]
        train_eff_t1 = eff_t1[train_idx]
        overlap = (train_t0 <= effective_test_max) & (train_eff_t1 >= test_min)
        assert not overlap.any(), (
            "Leakage detected: training observation overlaps active test horizon."
        )

        # 2. No training t0 may fall inside the post-test embargo window
        if embargo_bars > 0:
            embargo_start = int(
                np.searchsorted(unique_times, effective_test_max, side="right")
            )
            embargo_end = min(len(unique_times), embargo_start + embargo_bars)
            embargo_times = unique_times[embargo_start:embargo_end]
            assert not np.isin(train_t0, embargo_times).any(), (
                "Leakage detected: training observation falls inside embargo window."
            )


def _assert_zero_cpcv_leakage(
    X: pd.DataFrame,
    t1_aligned: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_splits: int,
    n_test_splits: int,
    embargo_limit: int,
    datetime_level: str | int = "datetime",
) -> None:
    """Assert zero horizon/NaT/embargo leakage across all CPCV splits."""
    raw_times = (
        X.index.get_level_values(datetime_level)
        if isinstance(X.index, pd.MultiIndex)
        else X.index
    )
    t0_ns = normalise_utc_timestamps(raw_times).dt.tz_convert(None).to_numpy()
    t1_ns = t1_aligned.dt.tz_convert(None).to_numpy()
    common = np.result_type(t0_ns.dtype, t1_ns.dtype)
    t0 = t0_ns.astype(common, copy=False)
    t1 = t1_ns.astype(common, copy=False)
    eff_t1 = np.where(np.isnat(t1), t0, t1)
    unique_times = np.sort(np.unique(t0))
    index_blocks = np.array_split(np.arange(len(unique_times)), n_splits)

    assert len(splits) == comb(n_splits, n_test_splits)
    for train_idx, test_idx in splits:
        assert set(train_idx).isdisjoint(set(test_idx))
        assert len(test_idx) > 0
        if len(train_idx) == 0:
            continue

        test_dt_set = set(t0[test_idx].tolist())
        train_t0 = t0[train_idx]
        train_eff_t1 = eff_t1[train_idx]

        for blk in index_blocks:
            blk_times = unique_times[blk]
            if blk_times[0] not in test_dt_set:
                continue
            blk_min = blk_times[0]
            blk_max = blk_times[-1]
            blk_mask = (t0 >= blk_min) & (t0 <= blk_max)
            blk_t1 = t1[blk_mask]
            valid_blk_t1 = blk_t1[~np.isnat(blk_t1)]
            eff_blk_max = (
                max(blk_max, valid_blk_t1.max()) if len(valid_blk_t1) > 0 else blk_max
            )

            overlap = (train_t0 <= eff_blk_max) & (train_eff_t1 >= blk_min)
            assert not overlap.any(), (
                "CPCV leakage detected: training observation overlaps test block horizon."
            )

            if embargo_limit > 0:
                emb_start = int(
                    np.searchsorted(unique_times, eff_blk_max, side="right")
                )
                emb_end = min(len(unique_times), emb_start + embargo_limit)
                emb_times = unique_times[emb_start:emb_end]
                assert not np.isin(train_t0, emb_times).any(), (
                    "CPCV leakage detected: training observation falls inside embargo window."
                )


class TestInitValidationAndBounds:
    """Validate __init__ guardrails and n_unique < n_splits errors."""

    @pytest.mark.parametrize("bad_n_splits", [1, 0, -2, True, 2.5])
    def test_purged_kfold_rejects_invalid_n_splits(self, bad_n_splits):
        with pytest.raises(ValueError, match="n_splits"):
            PurgedKFoldCV(n_splits=bad_n_splits)

    @pytest.mark.parametrize(
        "bad_embargo", [-0.01, 1.0, 1.5, float("nan"), float("inf"), True]
    )
    def test_purged_kfold_rejects_invalid_embargo_pct(self, bad_embargo):
        with pytest.raises(ValueError, match="embargo_pct"):
            PurgedKFoldCV(n_splits=3, embargo_pct=bad_embargo)

    @pytest.mark.parametrize("bad_n_splits", [1, 0, -3, True, 3.5])
    def test_cpcv_rejects_invalid_n_splits(self, bad_n_splits):
        with pytest.raises(ValueError, match="n_splits"):
            CombinatorialPurgedKFold(n_splits=bad_n_splits, n_test_splits=1)

    @pytest.mark.parametrize("bad_n_test", [0, -1, 5, 6, True, 1.5])
    def test_cpcv_rejects_invalid_n_test_splits(self, bad_n_test):
        with pytest.raises(ValueError, match="n_test_splits"):
            CombinatorialPurgedKFold(n_splits=5, n_test_splits=bad_n_test)

    @pytest.mark.parametrize("bad_limit", [-1, -5, True, 1.5])
    def test_cpcv_rejects_invalid_purge_and_embargo_limits(self, bad_limit):
        with pytest.raises(ValueError, match="purge_limit"):
            CombinatorialPurgedKFold(n_splits=4, n_test_splits=1, purge_limit=bad_limit)
        with pytest.raises(ValueError, match="embargo_limit"):
            CombinatorialPurgedKFold(
                n_splits=4, n_test_splits=1, embargo_limit=bad_limit
            )

    def test_raises_value_error_when_n_unique_less_than_n_splits(self):
        dates = pd.date_range("2023-01-01", periods=3, freq="D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB", "CCC"]], names=["datetime", "ticker"]
        )
        X = pd.DataFrame({"f1": np.arange(len(midx), dtype=float)}, index=midx)

        with pytest.raises(ValueError, match="unique"):
            list(PurgedKFoldCV(n_splits=5).split(X))
        with pytest.raises(ValueError, match="unique"):
            list(CombinatorialPurgedKFold(n_splits=5, n_test_splits=2).split(X))

    def test_raises_value_error_on_empty_dataframe(self):
        empty = pd.DataFrame(
            {"f1": pd.Series(dtype=float)}, index=pd.DatetimeIndex([], tz="UTC")
        )
        with pytest.raises(ValueError, match="unique"):
            list(PurgedKFoldCV(n_splits=2).split(empty))
        with pytest.raises(ValueError, match="unique"):
            list(CombinatorialPurgedKFold(n_splits=2, n_test_splits=1).split(empty))


class TestEvenPartitioningAndCeilEmbargo:
    """Verify np.array_split fold/block partitioning and math.ceil embargo."""

    def test_purged_kfold_even_fold_partitioning(self):
        dates = pd.date_range("2023-01-01", periods=14, freq="D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(14, dtype=float)}, index=dates)
        cv = PurgedKFoldCV(n_splits=5, embargo_pct=0.0)
        sizes = [len(test_idx) for _, test_idx in cv.split(X)]
        assert sizes == [3, 3, 3, 3, 2]

    def test_cpcv_even_block_partitioning(self):
        dates = pd.date_range("2023-01-01", periods=14, freq="D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(14, dtype=float)}, index=dates)
        cv = CombinatorialPurgedKFold(n_splits=5, n_test_splits=1)
        sizes = [len(test_idx) for _, test_idx in cv.split(X)]
        assert sizes == [3, 3, 3, 3, 2]

    def test_purged_kfold_positive_embargo_uses_math_ceil(self):
        # 20 * 0.01 = 0.2 -> int(0.2) == 0 (old bug), math.ceil(0.2) == 1 (contract)
        dates = pd.date_range("2023-01-01", periods=20, freq="D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(20, dtype=float)}, index=dates)
        cv = PurgedKFoldCV(n_splits=4, embargo_pct=0.01)
        train_idx, test_idx = next(cv.split(X))
        # First fold is indices 0..4; index 5 must be embargoed.
        assert list(test_idx) == [0, 1, 2, 3, 4]
        assert 5 not in set(train_idx), (
            "Positive embargo_pct was truncated to 0 instead of using math.ceil."
        )
        assert 6 in set(train_idx)


class TestPerCallT1AndMetadataRouting:
    """Verify per-call t1 without mutating self.t1 and sklearn metadata routing."""

    def test_purged_kfold_per_call_t1_does_not_mutate_self_t1(self, oracle_d_schemas):
        ds = oracle_d_schemas.binary
        cv = PurgedKFoldCV(n_splits=4, t1=None, embargo_pct=0.0)

        splits_with_t1 = list(cv.split(ds.X, ds.y, t1=ds.t1))
        assert cv.t1 is None, "split(t1=...) must not mutate self.t1."

        # Verify purging actually occurred compared to no-t1 call
        splits_no_t1 = list(cv.split(ds.X, ds.y))
        assert any(
            len(tr_p) < len(tr_n)
            for (tr_p, _), (tr_n, _) in zip(splits_with_t1, splits_no_t1)
        )
        _assert_zero_purged_cv_leakage(ds.X, ds.t1, splits_with_t1, 4, embargo_bars=0)

    def test_cpcv_per_call_t1_override_preserves_self_t1(self, oracle_d_schemas):
        ds = oracle_d_schemas.binary
        sentinel_t1 = ds.t1.copy()
        longer_t1 = ds.t1 + pd.Timedelta(days=5)
        cv = CombinatorialPurgedKFold(n_splits=4, n_test_splits=2, t1=sentinel_t1)

        splits_override = list(cv.split(ds.X, ds.y, t1=longer_t1))
        assert cv.t1 is sentinel_t1, "split(t1=...) must not mutate self.t1."
        _assert_zero_cpcv_leakage(
            ds.X,
            longer_t1,
            splits_override,
            n_splits=4,
            n_test_splits=2,
            embargo_limit=0,
        )

    @pytest.mark.parametrize(
        "cv_factory",
        [
            lambda: PurgedKFoldCV(n_splits=3, embargo_pct=0.0),
            lambda: CombinatorialPurgedKFold(n_splits=4, n_test_splits=2),
        ],
    )
    def test_sklearn_metadata_routing_routes_t1(self, oracle_d_schemas, cv_factory):
        ds = oracle_d_schemas.binary
        cv = cv_factory()
        with sklearn.config_context(enable_metadata_routing=True):
            cv.set_split_request(t1=True)
            scores = cross_val_score(
                DummyClassifier(strategy="most_frequent"),
                ds.X,
                ds.y,
                cv=cv,
                params={"t1": ds.t1},
            )
            assert len(scores) == cv.get_n_splits()
            assert cv.t1 is None


class TestAlignmentMixedTZAndUnitSafety:
    """Verify align_t1_to_X integration, mixed-offset DST panels, and datetime64 units."""

    def test_mixed_tz_dst_panel_purging(self, oracle_e_mixed_tz):
        raw_panel = _build_mixed_tz_multiindex_from_map(oracle_e_mixed_tz.data_map)
        t1_vals = [
            ts + pd.Timedelta(days=4)
            for ts in raw_panel.index.get_level_values("datetime")
        ]
        t1_series = pd.Series(t1_vals, index=raw_panel.index, name="t1")
        t1_aligned = align_t1_to_X(raw_panel, t1_series)

        cv = PurgedKFoldCV(n_splits=4, embargo_pct=0.02)
        pkf_splits = list(cv.split(raw_panel, t1=t1_series))
        n_unique = normalise_utc_timestamps(
            raw_panel.index.get_level_values("datetime")
        ).nunique()
        _assert_zero_purged_cv_leakage(
            raw_panel,
            t1_aligned,
            pkf_splits,
            n_splits=4,
            embargo_bars=math.ceil(n_unique * 0.02),
        )

        cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_splits=2, embargo_limit=2)
        cpcv_splits = list(cpcv.split(raw_panel, t1=t1_series))
        _assert_zero_cpcv_leakage(
            raw_panel,
            t1_aligned,
            cpcv_splits,
            n_splits=4,
            n_test_splits=2,
            embargo_limit=2,
        )

    def test_rejects_ambiguous_non_unique_index_and_cross_ticker_conflation(self):
        dates = pd.date_range("2023-01-01", periods=10, freq="D", tz="UTC")
        dup_dates = dates.insert(3, dates[3])
        X_dup = pd.DataFrame({"f1": np.arange(len(dup_dates))}, index=dup_dates)
        t1_dup = pd.Series(dup_dates + pd.Timedelta(days=2), index=dup_dates)

        with pytest.raises(ValueError):
            list(PurgedKFoldCV(n_splits=3, t1=t1_dup).split(X_dup))
        with pytest.raises(ValueError):
            list(
                CombinatorialPurgedKFold(n_splits=3, n_test_splits=1, t1=t1_dup).split(
                    X_dup
                )
            )

        # MultiIndex t1 cannot ambiguously align to single-index X
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        t1_multi = pd.Series(
            midx.get_level_values("datetime") + pd.Timedelta(days=2), index=midx
        )
        X_single = pd.DataFrame({"f1": np.arange(len(dates))}, index=dates)
        with pytest.raises(ValueError):
            list(PurgedKFoldCV(n_splits=3, t1=t1_multi).split(X_single))
        with pytest.raises(ValueError):
            list(
                CombinatorialPurgedKFold(
                    n_splits=3, n_test_splits=1, t1=t1_multi
                ).split(X_single)
            )

    def test_preserves_unique_single_index_t1_broadcast_onto_multiindex_X(
        self, oracle_d_schemas
    ):
        ds = oracle_d_schemas.binary
        unique_dates = ds.X.index.get_level_values("datetime").unique()
        single_t1 = pd.Series(
            unique_dates + pd.Timedelta(days=5), index=unique_dates, name="t1"
        )
        t1_aligned = align_t1_to_X(ds.X, single_t1)

        pkf = PurgedKFoldCV(n_splits=4, t1=single_t1, embargo_pct=0.0)
        _assert_zero_purged_cv_leakage(ds.X, t1_aligned, list(pkf.split(ds.X)), 4, 0)

        cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_splits=2, t1=single_t1)
        _assert_zero_cpcv_leakage(ds.X, t1_aligned, list(cpcv.split(ds.X)), 4, 2, 0)

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    def test_non_nanosecond_datetime_unit_safety(self, unit):
        base_dates = pd.date_range("2023-01-01", periods=30, freq="D", tz="UTC")
        unit_dates = base_dates.as_unit(unit)
        X_ns = pd.DataFrame({"f1": np.arange(30, dtype=float)}, index=base_dates)
        X_unit = pd.DataFrame({"f1": np.arange(30, dtype=float)}, index=unit_dates)
        t1_ns = pd.Series(base_dates + pd.Timedelta(days=3), index=base_dates)
        t1_unit = pd.Series(
            (base_dates + pd.Timedelta(days=3)).as_unit(unit), index=unit_dates
        )

        # PurgedKFoldCV with and without t1
        for use_t1 in (False, True):
            cv_ns = PurgedKFoldCV(
                n_splits=3, t1=t1_ns if use_t1 else None, embargo_pct=0.1
            )
            cv_unit = PurgedKFoldCV(
                n_splits=3, t1=t1_unit if use_t1 else None, embargo_pct=0.1
            )
            for (tr_a, te_a), (tr_b, te_b) in zip(
                cv_ns.split(X_ns), cv_unit.split(X_unit)
            ):
                np.testing.assert_array_equal(tr_a, tr_b)
                np.testing.assert_array_equal(te_a, te_b)

        # CombinatorialPurgedKFold with and without t1
        for use_t1 in (False, True):
            cp_ns = CombinatorialPurgedKFold(
                n_splits=4,
                n_test_splits=2,
                t1=t1_ns if use_t1 else None,
                embargo_limit=2,
            )
            cp_unit = CombinatorialPurgedKFold(
                n_splits=4,
                n_test_splits=2,
                t1=t1_unit if use_t1 else None,
                embargo_limit=2,
            )
            for (tr_a, te_a), (tr_b, te_b) in zip(
                cp_ns.split(X_ns), cp_unit.split(X_unit)
            ):
                np.testing.assert_array_equal(tr_a, tr_b)
                np.testing.assert_array_equal(te_a, te_b)


class TestNaTT1PurgeLeakFix:
    """Verify training observations with t1=NaT inside (test_max, effective_test_max] are purged."""

    def test_purged_kfold_purges_nat_t1_inside_effective_test_horizon(self):
        dates = pd.date_range("2023-01-01", periods=30, freq="D", tz="UTC")
        t1 = pd.Series(dates + pd.Timedelta(days=5), index=dates, name="t1")
        # Fold 0 is days 0..9 (test_max = day 9, effective_test_max = day 14).
        # Day 11 lies strictly inside (test_max, effective_test_max] and has t1=NaT.
        t1.iloc[11] = pd.NaT
        X = pd.DataFrame({"f1": np.arange(30, dtype=float)}, index=dates)

        cv = PurgedKFoldCV(n_splits=3, t1=t1, embargo_pct=0.0)
        train_idx, test_idx = next(cv.split(X))
        assert list(test_idx) == list(range(10))
        assert 11 not in set(train_idx), (
            "NaT t1 purge leak: day 11 (t0 in (test_max, effective_test_max]) leaked into train."
        )
        # Day 20 is strictly after effective_test_max and must remain in train
        assert 20 in set(train_idx)

    def test_cpcv_purges_nat_t1_inside_effective_block_horizon(self):
        dates = pd.date_range("2023-01-01", periods=30, freq="D", tz="UTC")
        t1 = pd.Series(dates + pd.Timedelta(days=5), index=dates, name="t1")
        # Block 0 is days 0..9 (effective_block_max = day 14). Day 12 has t1=NaT.
        t1.iloc[12] = pd.NaT
        X = pd.DataFrame({"f1": np.arange(30, dtype=float)}, index=dates)

        cv = CombinatorialPurgedKFold(n_splits=3, n_test_splits=1, t1=t1)
        train_idx, test_idx = next(cv.split(X))
        assert list(test_idx) == list(range(10))
        assert 12 not in set(train_idx), (
            "CPCV NaT t1 purge leak: day 12 leaked into train."
        )


class TestCrossValidationHypothesisInvariants:
    """Property-based invariants guaranteeing zero leakage across all panel shapes."""

    @settings(max_examples=20, deadline=None)
    @given(
        data=event_horizon_series(min_events=12, max_events=30, pattern="mixed"),
        n_splits=st.integers(min_value=2, max_value=5),
        embargo_pct=st.floats(min_value=0.0, max_value=0.15),
        nat_stride=st.integers(min_value=3, max_value=7),
    )
    def test_hypothesis_single_index_with_nat_zero_overlap(
        self, data, n_splits, embargo_pct, nat_stride
    ):
        t1_series, _ = data
        t1 = t1_series.copy()
        t1.iloc[::nat_stride] = pd.NaT
        X = pd.DataFrame({"f1": np.arange(len(t1), dtype=float)}, index=t1.index)

        cv = PurgedKFoldCV(n_splits=n_splits, embargo_pct=embargo_pct)
        splits = list(cv.split(X, t1=t1))
        embargo_bars = math.ceil(len(t1) * embargo_pct) if embargo_pct > 0.0 else 0
        _assert_zero_purged_cv_leakage(
            X, align_t1_to_X(X, t1), splits, n_splits, embargo_bars
        )

        if n_splits >= 3:
            cpcv = CombinatorialPurgedKFold(
                n_splits=n_splits, n_test_splits=2, embargo_limit=1
            )
            cp_splits = list(cpcv.split(X, t1=t1))
            _assert_zero_cpcv_leakage(
                X, align_t1_to_X(X, t1), cp_splits, n_splits, 2, embargo_limit=1
            )

    @settings(max_examples=15, deadline=None)
    @given(
        panel=multi_asset_panel(min_bars=25, max_bars=45, stagger=True),
        horizon_days=st.integers(min_value=1, max_value=5),
        n_splits=st.integers(min_value=3, max_value=5),
    )
    def test_hypothesis_multiindex_panel_with_nat_zero_overlap(
        self, panel, horizon_days, n_splits
    ):
        dt_vals = panel.index.get_level_values("datetime")
        t1 = pd.Series(dt_vals + pd.Timedelta(days=horizon_days), index=panel.index)
        t1.iloc[::9] = pd.NaT

        cv = PurgedKFoldCV(n_splits=n_splits, embargo_pct=0.05)
        splits = list(cv.split(panel, t1=t1))
        n_unique = dt_vals.nunique()
        _assert_zero_purged_cv_leakage(
            panel,
            align_t1_to_X(panel, t1),
            splits,
            n_splits,
            embargo_bars=math.ceil(n_unique * 0.05),
        )

        cpcv = CombinatorialPurgedKFold(
            n_splits=n_splits, n_test_splits=2, embargo_limit=2
        )
        cp_splits = list(cpcv.split(panel, t1=t1))
        _assert_zero_cpcv_leakage(
            panel, align_t1_to_X(panel, t1), cp_splits, n_splits, 2, embargo_limit=2
        )

    @settings(max_examples=12, deadline=None)
    @given(
        data_map=mixed_tz_panel(min_bars=25, max_bars=40, include_naive=True),
        horizon_days=st.integers(min_value=1, max_value=4),
    )
    def test_hypothesis_mixed_tz_panel_zero_overlap(self, data_map, horizon_days):
        raw_panel = _build_mixed_tz_multiindex_from_map(data_map)
        t1_vals = [
            ts + pd.Timedelta(days=horizon_days)
            for ts in raw_panel.index.get_level_values("datetime")
        ]
        t1 = pd.Series(t1_vals, index=raw_panel.index, name="t1")
        t1.iloc[::11] = pd.NaT
        t1_aligned = align_t1_to_X(raw_panel, t1)

        cv = PurgedKFoldCV(n_splits=3, embargo_pct=0.05)
        splits = list(cv.split(raw_panel, t1=t1))
        n_unique = normalise_utc_timestamps(
            raw_panel.index.get_level_values("datetime")
        ).nunique()
        _assert_zero_purged_cv_leakage(
            raw_panel,
            t1_aligned,
            splits,
            n_splits=3,
            embargo_bars=math.ceil(n_unique * 0.05),
        )

    @settings(max_examples=10, deadline=None)
    @given(df=non_unique_index_frame(min_rows=8, max_rows=20))
    def test_hypothesis_non_unique_index_rejected(self, df):
        dt_vals = (
            df.index.get_level_values("datetime")
            if isinstance(df.index, pd.MultiIndex)
            else df.index
        )
        t1 = pd.Series(dt_vals + pd.Timedelta(days=2), index=df.index, name="t1")
        with pytest.raises(ValueError):
            list(PurgedKFoldCV(n_splits=2, t1=t1).split(df))


class TestIntegerOrdinalIndexSupport:
    """Verify RangeIndex/integer ordinal support when t1 is None and TypeError otherwise."""

    def test_purged_kfold_and_cpcv_support_range_index_when_t1_is_none(self):
        X = pd.DataFrame({"f1": np.arange(20, dtype=float)})  # RangeIndex(0..19)

        pkf = PurgedKFoldCV(n_splits=4, t1=None, embargo_pct=0.05)
        pkf_splits = list(pkf.split(X))
        assert len(pkf_splits) == 4
        all_test: list[int] = []
        for tr, te in pkf_splits:
            assert set(tr).isdisjoint(set(te))
            all_test.extend(te.tolist())
            # embargo = math.ceil(20 * 0.05) = 1 bar immediately after te
            if te[-1] + 1 < len(X):
                assert (te[-1] + 1) not in set(tr)
        assert sorted(all_test) == list(range(20))

        cpcv = CombinatorialPurgedKFold(
            n_splits=4, n_test_splits=2, t1=None, purge_limit=1, embargo_limit=1
        )
        cp_splits = list(cpcv.split(X))
        assert len(cp_splits) == comb(4, 2)
        for tr, te in cp_splits:
            assert set(tr).isdisjoint(set(te))
            assert len(te) > 0

    def test_integer_index_with_t1_still_raises_type_error(self):
        X = pd.DataFrame({"f1": np.arange(12, dtype=float)})
        t1 = pd.Series(pd.date_range("2023-01-01", periods=12, freq="D", tz="UTC"))
        with pytest.raises(TypeError, match="datetime-like"):
            list(PurgedKFoldCV(n_splits=3, t1=t1).split(X))
        with pytest.raises(TypeError, match="datetime-like"):
            list(CombinatorialPurgedKFold(n_splits=3, n_test_splits=1, t1=t1).split(X))

    @pytest.mark.parametrize(
        "bad_index",
        [
            pd.Index([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            pd.Index([True, False, True, False, True, False]),
        ],
    )
    def test_float_and_bool_indices_still_rejected(self, bad_index):
        X = pd.DataFrame(
            {"f1": np.arange(len(bad_index), dtype=float)}, index=bad_index
        )
        with pytest.raises(TypeError, match="datetime-like"):
            list(PurgedKFoldCV(n_splits=2, t1=None).split(X))
        with pytest.raises(TypeError, match="datetime-like"):
            list(
                CombinatorialPurgedKFold(n_splits=2, n_test_splits=1, t1=None).split(X)
            )


    def test_nullable_integer_index_with_na_raises_value_error(self):
        idx = pd.Index([0, 1, pd.NA, 3, 4, 5], dtype="Int64")
        X = pd.DataFrame({"f1": np.arange(len(idx), dtype=float)}, index=idx)
        with pytest.raises(ValueError, match="NA"):
            list(PurgedKFoldCV(n_splits=2, t1=None).split(X))
        with pytest.raises(ValueError, match="NA"):
            list(
                CombinatorialPurgedKFold(n_splits=2, n_test_splits=1, t1=None).split(X)
            )


if __name__ == "__main__":
    unittest.main()
