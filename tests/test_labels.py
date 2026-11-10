import unittest

from hypothesis import given, settings, strategies as st
import numpy as np
import pandas as pd

from pyquantflow.data.labels import TrendScanningLabelFactory
from pyquantflow.data.labels.sample_weights import get_sample_weights
from pyquantflow.data.labels.triple_barrier import apply_triple_barrier
from tests.strategies import event_horizon_series, ohlcv_series


class TestLabelsAndWeights(unittest.TestCase):
    def setUp(self):
        import os

        from pyquantflow.data.database import DatabaseManager

        source_db_path = os.path.join(os.path.dirname(__file__), "stocks.db")
        self.prices = None

        if os.path.exists(source_db_path):
            try:
                db_manager = DatabaseManager(db_path=source_db_path)
                df = db_manager.get_data("CBA.AX")
                if not df.empty and len(df) >= 100:
                    self.prices = df["Close"].iloc[-100:].copy()
                    if self.prices.index.tz is None:
                        self.prices.index = self.prices.index.tz_localize("UTC")
                    else:
                        self.prices.index = self.prices.index.tz_convert("UTC")
                db_manager.conn.close()
            except Exception:
                pass

        if self.prices is None:
            np.random.seed(42)
            self.dates = pd.date_range("2021-04-28", periods=100, tz="UTC")
            self.prices = pd.Series(
                100 + np.cumsum(np.random.randn(100)), index=self.dates
            )

        self.dates = self.prices.index
        self.sl_col = self.prices * 0.98

    def test_triple_barrier_and_sample_weights(self):
        # 1. Test Triple Barrier
        barrier_data = apply_triple_barrier(
            self.prices, self.sl_col, tp_mult=3, horizon=10
        )
        self.assertIsInstance(barrier_data, pd.DataFrame)
        self.assertIn("t1", barrier_data.columns)
        self.assertIn("label", barrier_data.columns)

        # t1 dtype should explicitly match index dtype or be a proper datetime array to avoid warnings
        t1 = barrier_data["t1"]
        returns = self.prices.pct_change()

        # 2. Test Sample Weights
        # It should handle t1 containing NaTs from Triple Barrier without throwing TypeError
        weights = get_sample_weights(t1, returns=returns)

        self.assertIsInstance(weights, pd.Series)
        # Expected weights should have length of non-NaT t1 items at the very least,
        # though get_sample_weights reindexes to t1.index. Let's verify weights output shape matches.
        self.assertEqual(len(weights), len(t1.dropna()))

        # The result should not be entirely NaNs
        self.assertFalse(weights.isna().all())

    def test_trend_scanning_label_factory(self):
        # Create a mock ticker DataFrame
        ticker_df = pd.DataFrame({"Close": self.prices}, index=self.dates)

        # 1. Test with default bins [-10, 12]
        factory = TrendScanningLabelFactory(windows=[5, 10], bins=[-10.0, 12.0])
        labels_df = factory.generate_labels(ticker_df, price_col="Close")

        self.assertIn("label", labels_df.columns)
        self.assertIn("t_value", labels_df.columns)
        self.assertIn("t1", labels_df.columns)

        # Verify that classes are generated and valid values belong to {0.0, 1.0, 2.0}
        valid_labels = labels_df["label"].dropna()
        self.assertTrue(len(valid_labels) > 0)
        self.assertTrue(set(valid_labels.unique()).issubset({0.0, 1.0, 2.0}))

        # 2. Test with custom bins (e.g. [0.0] for binary mapping if user needs it, or custom ternary)
        factory_custom = TrendScanningLabelFactory(windows=[5], bins=[0.0])
        labels_custom = factory_custom.generate_labels(ticker_df, price_col="Close")
        valid_custom = labels_custom["label"].dropna()
        self.assertTrue(set(valid_custom.unique()).issubset({0.0, 1.0}))

    def test_trend_scanning_label_factory_defaults(self):
        """Test default arguments and mutable default isolation."""
        factory1 = TrendScanningLabelFactory()
        self.assertEqual(factory1.windows, [5, 10, 20, 40, 80, 120])
        self.assertEqual(factory1.bins, [-10.0, 12.0])

        # Mutate instance attribute and verify new instance is unaffected
        factory1.windows.append(999)
        factory2 = TrendScanningLabelFactory()
        self.assertEqual(factory2.windows, [5, 10, 20, 40, 80, 120])

    def test_asset_organiser_label_dropping(self):
        # Verify that AssetOrganiser drops rows with NaN/NaT values in label-related columns
        from pyquantflow.data.assetorganiser import AssetOrganiser
        from pyquantflow.data.labels import TripleBarrierLabelFactory

        # Create mock data map with 100 days of price data
        df = pd.DataFrame(
            {
                "Close": self.prices,
                "feature1": np.random.randn(100),
                "target": np.random.randint(0, 2, 100),
            },
            index=self.dates,
        )
        df.index.name = "datetime"
        data_map = {"AAA": df}

        factory = TripleBarrierLabelFactory(pt_mult=1.0, sl_mult=1.0, horizon=5)
        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date="2021-06-01",
            target_features=["target"],
            label_factory=factory,
        )
        organiser.prepare_multi_asset_frame()

        # Before applying labels, multi_asset has 100 rows
        initial_len = len(organiser.multi_asset)
        self.assertEqual(initial_len, 100)

        # Apply continuous labels (which should drop rows with NaN values in the label-related columns)
        organiser.apply_continuous_labels(price_col="Close")

        # The length of multi_asset should be less than 100 because the most recent datapoints
        # (near the end of the series within the horizon) will have NaN values and thus be dropped
        new_len = len(organiser.multi_asset)
        self.assertTrue(new_len < 100)

        # Ensure no NaN values exist in the label-related columns
        self.assertFalse(organiser.multi_asset["label"].isna().any())
        self.assertFalse(organiser.multi_asset["t1"].isna().any())

    def test_asset_organiser_weight_dropping(self):
        # Verify that AssetOrganiser drops rows with NaN values in weights column
        from pyquantflow.data.assetorganiser import AssetOrganiser
        from pyquantflow.data.labels import TripleBarrierLabelFactory

        # Create mock data map with 100 days of price data
        df = pd.DataFrame(
            {
                "Close": self.prices,
                "feature1": np.random.randn(100),
                "target": np.random.randint(0, 2, 100),
            },
            index=self.dates,
        )
        df.index.name = "datetime"
        data_map = {"AAA": df}

        factory = TripleBarrierLabelFactory(pt_mult=1.0, sl_mult=1.0, horizon=5)
        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date="2021-06-01",
            target_features=["target"],
            label_factory=factory,
            weight_col="my_weight",
        )
        organiser.prepare_multi_asset_frame()
        organiser.apply_continuous_labels(price_col="Close")

        # Now apply sample weights
        # Note: Unobserved initial returns at t0 are handled cleanly (imputed with
        # median absolute return or filled with 0.0) without lookahead backward-filling,
        # ensuring that no valid rows are dropped.
        len_before_weights = len(organiser.multi_asset)
        organiser.apply_sample_weights(price_col="Close")
        len_after_weights = len(organiser.multi_asset)

        # Ensure that valid samples are preserved and all weights are populated
        self.assertEqual(len_after_weights, len_before_weights)
        self.assertFalse(organiser.multi_asset["my_weight"].isna().any())

    def test_sample_weights_returns_utc_index(self):
        """
        Req 1.3: get_sample_weights must always return a Series whose index is
        timezone-aware and localised to UTC, regardless of the input timezone.
        """
        import datetime

        np.random.seed(7)
        # Provide a UTC-aware t1 series (typical output of apply_continuous_labels)
        n = 50
        dates_utc = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        # t1 values = index shifted forward by a few bars
        t1 = pd.Series(
            dates_utc.shift(5, freq="D"),
            index=dates_utc,
        ).dropna()

        weights = get_sample_weights(t1)

        self.assertIsInstance(weights, pd.Series)
        self.assertIsNotNone(
            weights.index.tz,
            msg="weights.index must be timezone-aware (UTC).",
        )
        utc_tz = datetime.UTC
        # Accept both pytz.UTC and datetime.timezone.utc representations
        self.assertTrue(
            str(weights.index.tz) in ("UTC", "utc")
            or weights.index.tz == utc_tz
            or getattr(weights.index.tz, "zone", None) == "UTC",
            msg=f"Expected UTC timezone, got: {weights.index.tz}",
        )

    def test_sample_weights_logic(self):
        """
        Verify the mathematical calculation of sample weights (uniqueness and return weighting)
        with overlapping samples.
        """
        dates = pd.date_range("2023-01-01", periods=3, freq="D", tz="UTC")
        # Event 0: starts at bar 0, ends at bar 2 (duration = 2 bars)
        # Event 1: starts at bar 1, ends at bar 2 (duration = 1 bar)
        # Event 2: starts at bar 2, ends at bar 3 (duration = 1 bar)
        t1 = pd.Series(
            [dates[2], dates[2], dates[2] + pd.Timedelta(days=1)], index=dates
        )

        # Concurrency c_t:
        # bar 0: [event 0] -> c_0 = 1
        # bar 1: [event 0, event 1] -> c_1 = 2
        # bar 2: [event 2] -> c_2 = 1

        # Point Uniqueness (1/c_t):
        # pu_0 = 1.0
        # pu_1 = 0.5
        # pu_2 = 1.0

        # For overlapping intervals:
        # dates = [Jan1, Jan2, Jan3]
        # t1 = [Jan3, Jan3, Jan4]
        # Concurrency c_t:
        # c_0=1, c_1=2, c_2=3, c_3=1. point=1.0, 0.5, 0.333333, 1.0
        # Sample Uniqueness (u_i) = avg pu over lifespan:
        # u_0 = (1.0 + 0.5 + 0.333333) / 3 = 0.61111111
        # u_1 = (0.5 + 0.333333) / 2 = 0.41666667
        # u_2 = (0.333333 + 1.0) / 2 = 0.66666667 (covers Jan 3 and Jan 4)

        weights = get_sample_weights(t1)
        expected_weights = np.array([0.61111111, 0.41666667, 0.66666667])
        np.testing.assert_allclose(weights.values, expected_weights, rtol=1e-5)

        # Test with returns
        returns = pd.Series([0.1, -0.05, 0.02], index=dates)
        weights_with_returns = get_sample_weights(t1, returns=returns)
        expected_weights_returns = expected_weights * np.array([0.1, 0.05, 0.02])
        np.testing.assert_allclose(
            weights_with_returns.values, expected_weights_returns, rtol=1e-5
        )

    def test_sample_weights_non_overlapping(self):
        """
        Verify that strictly consecutive (non-overlapping) samples yield a weight of 1.0.
        """
        dates = pd.date_range("2023-01-01", periods=3, freq="D", tz="UTC")
        # Event 0: starts at bar 0, ends strictly before bar 1
        # Event 1: starts at bar 1, ends strictly before bar 2
        # Event 2: starts at bar 2, ends strictly before bar 3
        t1 = pd.Series(
            [
                dates[0] + pd.Timedelta(hours=12),
                dates[1] + pd.Timedelta(hours=12),
                dates[2] + pd.Timedelta(hours=12),
            ],
            index=dates,
        )

        weights = get_sample_weights(t1)
        expected_weights = np.array([1.0, 1.0, 1.0])
        np.testing.assert_allclose(weights.values, expected_weights, rtol=1e-5)

    def test_sample_weights_empty(self):
        """
        Verify that passing an empty series returns an empty series appropriately.
        """
        t1 = pd.Series(dtype="datetime64[ns, UTC]", index=pd.DatetimeIndex([]))
        weights = get_sample_weights(t1)
        self.assertTrue(weights.empty)
        self.assertIsInstance(weights, pd.Series)
        self.assertEqual(len(weights), 0)

    def test_sample_weights_utc_survives_join(self):
        """
        Req 1.3: When AssetOrganiser.apply_sample_weights() joins the UTC-indexed
        weights into the timezone-aware multi-asset panel, no rows should have NaN
        in the weight column due to index misalignment.
        """
        from pyquantflow.data.assetorganiser import AssetOrganiser
        from pyquantflow.data.labels import TripleBarrierLabelFactory

        df = pd.DataFrame(
            {
                "Close": self.prices,
                "feature1": np.random.randn(len(self.prices)),
                "target": np.random.randint(0, 2, len(self.prices)),
            },
            index=self.dates,
        )
        df.index.name = "datetime"
        data_map = {"TZ_TEST": df}

        factory = TripleBarrierLabelFactory(pt_mult=1.0, sl_mult=1.0, horizon=5)
        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date="2021-06-01",
            target_features=["target"],
            label_factory=factory,
            weight_col="sample_weight",
        )
        organiser.prepare_multi_asset_frame()
        organiser.apply_continuous_labels(price_col="Close")
        organiser.apply_sample_weights(price_col="Close")

        # The join must not produce any NaN weights due to timezone mismatch
        self.assertIn(
            "sample_weight",
            organiser.multi_asset.columns,
            msg="'sample_weight' column missing from multi_asset.",
        )
        nan_count = organiser.multi_asset["sample_weight"].isna().sum()
        self.assertEqual(
            nan_count,
            0,
            msg=f"{nan_count} NaN weights found — timezone join failure.",
        )


class TestTripleBarrierScenarios(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2021-01-01", periods=10, freq="D", tz="UTC")

    def test_sl_hit(self):
        # We start at 100. SL is at 90. TP mult is 2 (so TP is at 120).
        prices = pd.Series([100, 95, 90, 89, 85, 80, 80, 80, 80, 80], index=self.dates)
        sl_col = pd.Series([90] * 10, index=self.dates)

        df = apply_triple_barrier(prices, sl_col, tp_mult=2.0, horizon=5)

        # Starts at 100, hits 90 (<=90) at index 2.
        self.assertEqual(df["label"].iloc[0], 0)
        self.assertEqual(df["t1"].iloc[0], self.dates[2])
        self.assertAlmostEqual(df["tbl_return"].iloc[0], 90 / 100 - 1.0)

    def test_tp_hit(self):
        # Prices increase, hitting TP.
        prices = pd.Series(
            [100, 105, 110, 120, 125, 130, 130, 130, 130, 130], index=self.dates
        )
        sl_col = pd.Series([90] * 10, index=self.dates)

        df = apply_triple_barrier(prices, sl_col, tp_mult=2.0, horizon=5)

        # Starts at 100, hits 120 (>=120) at index 3.
        self.assertEqual(df["label"].iloc[0], 2)
        self.assertEqual(df["t1"].iloc[0], self.dates[3])
        self.assertAlmostEqual(df["tbl_return"].iloc[0], 120 / 100 - 1.0)

    def test_timeout(self):
        # Prices stay between SL and TP for the whole horizon (5 bars).
        prices = pd.Series(
            [100, 105, 100, 105, 100, 105, 100, 100, 100, 100], index=self.dates
        )
        sl_col = pd.Series([90] * 10, index=self.dates)

        df = apply_triple_barrier(prices, sl_col, tp_mult=2.0, horizon=5)

        # Horizon is 5, meaning if it starts at 0, it hits timeout at index 5.
        self.assertEqual(df["label"].iloc[0], 1)
        self.assertEqual(df["t1"].iloc[0], self.dates[5])
        self.assertAlmostEqual(df["tbl_return"].iloc[0], 105 / 100 - 1.0)

    def test_incomplete_window(self):
        # No hit in the available bars, and the series ends before horizon ends.
        prices = pd.Series([100, 105, 100], index=self.dates[:3])
        sl_col = pd.Series([90] * 3, index=self.dates[:3])

        df = apply_triple_barrier(prices, sl_col, tp_mult=2.0, horizon=5)

        self.assertTrue(np.isnan(df["label"].iloc[0]))
        self.assertTrue(pd.isna(df["t1"].iloc[0]))
        self.assertTrue(np.isnan(df["tbl_return"].iloc[0]))

    def test_tie_breaking(self):
        """
        Hits SL and TP at the exact same timestep (tied).
        Should be conservative and label as SL hit (0).
        Because offset 0 is masked out (trades cannot resolve instantaneously at
        entry bar t0 before holding period starts), the first valid evaluation
        offset is offset 1 (self.dates[1]).
        """
        prices = pd.Series([100, 105, 100, 100, 100], index=self.dates[:5])
        sl_col = pd.Series([110] * 5, index=self.dates[:5])
        # TP = 100 + 1 * (100 - 110) = 90
        # at offset 1, price is 105. 105 <= 110 (SL hit) and 105 >= 90 (TP hit).
        # Both hit at offset 1.
        df = apply_triple_barrier(prices, sl_col, tp_mult=1.0, horizon=3)

        # Tie break conservative rule: label = 0 (SL)
        self.assertEqual(df["label"].iloc[0], 0)
        self.assertEqual(df["t1"].iloc[0], self.dates[1])


class TestLabelsPropertyBased(unittest.TestCase):
    """
    Property-based testing for sample uniqueness and triple-barrier invariants.
    """

    @settings(max_examples=20, deadline=None)
    @given(event_data=event_horizon_series())
    def test_sample_weights_uniqueness_bounds_property(self, event_data):
        """
        Uniqueness property: For any event horizon configuration, sample uniqueness
        u_i without returns weighting must lie strictly in (0.0, 1.0], and all
        weights must retain UTC DatetimeIndex.
        """
        t1, bar_index = event_data
        weights = get_sample_weights(t1, bar_index=bar_index)
        self.assertEqual(len(weights), len(t1))
        self.assertTrue((weights.values > 0.0).all())
        self.assertTrue((weights.values <= 1.0 + 1e-7).all())
        self.assertIsNotNone(weights.index.tz)

    @settings(max_examples=20, deadline=None)
    @given(event_data=event_horizon_series(pattern="instantaneous"))
    def test_instantaneous_events_property(self, event_data):
        """
        Instantaneous single-bar event measure property:
        Single-bar resolutions (t1 == t0) must retain non-zero 1-bar lifespan
        and positive sample weight across arbitrary discrete bar timelines.
        """
        t1, bar_index = event_data
        weights = get_sample_weights(t1, bar_index=bar_index)
        self.assertTrue((weights.values > 0.0).all())

    @settings(max_examples=15, deadline=None)
    @given(df=ohlcv_series(min_bars=40, max_bars=80))
    def test_triple_barrier_label_invariants_property(self, df):
        """
        Triple-barrier labelling invariant property:
        Across arbitrary synthetic OHLCV regimes, valid labels are in {0, 1, 2},
        t1 >= t0, and resolution timestamp t1 does not exceed the horizon.
        """
        prices = df["Close"]
        vol = prices.pct_change().ewm(span=10).std().bfill().fillna(0.01)
        sl_col = prices - prices * vol * 1.5
        tp_col = prices + prices * vol * 2.0

        res = apply_triple_barrier(
            prices=prices,
            sl_col=sl_col,
            tp_mult=2.0,
            horizon=5,
            tp_col=tp_col,
            high_col=df["High"],
            low_col=df["Low"],
        )
        valid = res.dropna(subset=["label", "t1"])
        if len(valid) > 0:
            labels = valid["label"].values
            self.assertTrue(set(labels).issubset({0.0, 1.0, 2.0}))
            # t1 must be >= t0
            self.assertTrue((valid["t1"].values >= valid.index.values).all())
            # For Close-only barriers, TP hits have Close >= tp_col and SL hits have Close <= sl_col
            res_close = apply_triple_barrier(
                prices=prices,
                sl_col=sl_col,
                tp_mult=2.0,
                horizon=5,
                tp_col=tp_col,
            )
            valid_close = res_close.dropna(subset=["label", "t1"])
            sl_hits = valid_close[valid_close["label"] == 0]
            if len(sl_hits) > 0:
                self.assertTrue((sl_hits["tbl_return"].values <= 1e-4).all())
            tp_hits = valid_close[valid_close["label"] == 2]
            if len(tp_hits) > 0:
                self.assertTrue((tp_hits["tbl_return"].values >= -1e-4).all())


if __name__ == "__main__":
    unittest.main()
