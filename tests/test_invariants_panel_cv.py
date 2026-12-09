"""
Domain Invariant Tests: Temporal Causality, Panel Alignment & Cross-Validation.

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels import BaseLabelFactory
from pyquantflow.data.utils import align_and_ffill_multiasset
from pyquantflow.model.cross_validation import PurgedKFoldCV

pytestmark = pytest.mark.offline


class TestPillar1TemporalCausalityAndCrossValidation:
    """
    Mathematical and causal invariants for filtration, panel alignment,
    horizon purging, and embargo isolation.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        years=st.lists(
            st.integers(min_value=2020, max_value=2025),
            min_size=3,
            max_size=6,
            unique=True,
        )
    )
    def test_invariant_align_and_ffill_zero_lookahead(self, years):
        """
        Filtration Invariant: Multi-asset panel alignment must strictly adhere to
        filtration F_t. An asset observed only starting at T_start must NEVER have
        values backfilled into dates t < T_start, regardless of DataFrame row order.
        """
        dates = [pd.Timestamp(f"{y}-01-01") for y in years]
        dates_shuffled = [dates[1], dates[0], dates[2]]
        idx = pd.MultiIndex.from_tuples(
            [
                (dates_shuffled[0], "AAA"),
                (dates_shuffled[1], "BBB"),
                (dates_shuffled[2], "BBB"),
            ],
            names=["datetime", "ticker"],
        )
        df = pd.DataFrame({"Close": [100.0, 50.0, 60.0]}, index=idx)
        aligned = align_and_ffill_multiasset(df)

        earlier_date = min(dates_shuffled[0], dates_shuffled[1])
        later_date = max(dates_shuffled[0], dates_shuffled[1])
        if dates_shuffled[0] == later_date:
            assert (earlier_date, "AAA") not in aligned.index, (
                f"Lookahead violation: AAA observed at {later_date} was backfilled into {earlier_date}"
            )

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([40, 60]),
        horizon=st.integers(min_value=3, max_value=8),
        embargo_days=st.integers(min_value=2, max_value=5),
    )
    def test_invariant_purged_kfold_embargo_anchoring(
        self, n_days, horizon, embargo_days
    ):
        """
        Embargo Isolation Invariant: In PurgedKFoldCV, post-test embargoes must anchor
        to the full resolution of test events (max_{j in Test} t_{1, j}) rather than
        the test fold entry cutoff (max_{j in Test} t_{0, j}).
        Any training observation starting after the test fold must satisfy:
            min(t_{0, train}) >= max(t_{1, test}) + embargo_period
        """
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        t1 = dates + pd.Timedelta(days=horizon)
        X = pd.DataFrame({"feat": range(n_days), "t1": t1}, index=dates)

        embargo_pct = embargo_days / n_days
        cv = PurgedKFoldCV(n_splits=3, t1="t1", embargo_pct=embargo_pct)

        for train_idx, test_idx in cv.split(X):
            post_train_idx = train_idx[train_idx > test_idx.max()]
            if len(post_train_idx) == 0:
                continue

            test_max_t1 = t1[test_idx].max()
            first_post_train_t0 = dates[post_train_idx[0]]
            expected_min_train_t0 = test_max_t1 + pd.Timedelta(days=embargo_days)

            assert first_post_train_t0 >= expected_min_train_t0, (
                f"Embargo swallowed: test max t1 is {test_max_t1}, "
                f"first train sample starts at {first_post_train_t0} < {expected_min_train_t0}"
            )

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([30, 50]),
        horizon=st.integers(min_value=3, max_value=6),
    )
    def test_invariant_purged_kfold_multiasset_external_t1_purging(
        self, n_days, horizon
    ):
        """
        Multi-Asset Purging Invariant: When PurgedKFoldCV receives an external t1 Series
        with a MultiIndex panel (['datetime', 'ticker']), it must correctly align t1
        with the datetime level and purge overlapping training observations.
        When t1 > t0, |Train| + |Test| must be strictly less than |X|.
        """
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        t1_series = pd.Series(dates + pd.Timedelta(days=horizon), index=dates)

        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        X = pd.DataFrame({"feat": np.arange(len(midx), dtype=float)}, index=midx)

        cv = PurgedKFoldCV(n_splits=2, t1=t1_series, embargo_pct=0.0)
        for train_idx, test_idx in cv.split(X):
            assert len(train_idx) + len(test_idx) < len(X), (
                f"Silent purging failure: len(train)={len(train_idx)}, "
                f"len(test)={len(test_idx)}, total={len(X)}. Overlapping event horizons were not purged."
            )

    @settings(max_examples=15, deadline=None)
    @given(
        n_days=st.sampled_from([25, 40]),
        horizon=st.integers(min_value=3, max_value=7),
    )
    def test_invariant_holdout_train_test_horizon_purging(self, n_days, horizon):
        """
        Holdout Horizon Purging Invariant: When splitting a panel at cutoff_date,
        all training observations whose active label horizon t1 extends to or past
        cutoff_date must be purged:
            forall i in Train, t_{1, i} < CutoffDate
        """
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        cutoff_idx = n_days // 2
        cutoff_date = str(dates[cutoff_idx])

        class SyntheticLabelFactory(BaseLabelFactory):
            def generate_labels(self, df, price_col="Close"):
                return pd.DataFrame(
                    {
                        "label": 1,
                        "t1": df.index + pd.Timedelta(days=horizon),
                        "tbl_return": 0.01,
                    },
                    index=df.index,
                )

            def generate_weights(self, t1, returns):
                return pd.Series(1.0, index=returns.index)

        organiser = AssetOrganiser(
            data_map={
                "AAA": pd.DataFrame(
                    {"Close": 100.0 + np.arange(n_days, dtype=float)}, index=dates
                )
            },
            cutoff_date=cutoff_date,
            target_features=["label"],
            label_factory=SyntheticLabelFactory(),
        )
        organiser.apply_continuous_labels()

        cutoff_ts = pd.to_datetime(cutoff_date, utc=True)
        max_train_t1 = pd.to_datetime(organiser.multi_asset_train["t1"], utc=True).max()
        assert max_train_t1 < cutoff_ts, (
            f"Horizon leak into holdout test set: max train t1 is {max_train_t1} >= cutoff {cutoff_ts}"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        future_return=st.sampled_from([0.5, 1.0]),
    )
    def test_invariant_sample_weight_returns_zero_backward_filling(self, future_return):
        """
        Filtration Invariant in Return Attribution: Forward [t0, t1] return
        attribution must strictly observe prices within [t0, t1]—never leaking
        future returns beyond t1 into earlier bars—and must evaluate out-of-bounds
        or terminal horizons to 0.0 without backward-filling.
        """
        dates = pd.date_range("2020-01-01", periods=3, freq="D")

        class PassThroughWeightsFactory(BaseLabelFactory):
            def generate_labels(self, df, price_col="Close"):
                return pd.DataFrame(
                    {"label": 1, "t1": df.index + pd.Timedelta(days=1)},
                    index=df.index,
                )

            def generate_weights(self, t1, returns):
                return returns

        prices = [100.0, 100.0, 100.0 * (1.0 + future_return)]
        organiser = AssetOrganiser(
            data_map={"AAA": pd.DataFrame({"Close": prices}, index=dates)},
            cutoff_date=str(dates[2]),
            target_features=["label"],
            label_factory=PassThroughWeightsFactory(),
        )
        organiser.prepare_multi_asset_frame()
        organiser.multi_asset = organiser._labels.apply_continuous_labels(
            organiser.multi_asset, "Close"
        )
        res = organiser._labels.apply_sample_weights(
            organiser.multi_asset, price_col="Close"
        )
        weights = res["weight"].values

        assert weights[0] == 0.0, (
            f"Beyond-horizon return leakage: Day 0 [t0, t1] return was {weights[0]} instead of 0.0"
        )
        assert weights[1] > 0.0, (
            f"Forward [t0, t1] return attribution missing on Day 1: got {weights[1]}"
        )
        assert weights[2] == 0.0, (
            f"Terminal out-of-bounds horizon on Day 2 should be 0.0, got {weights[2]}"
        )
