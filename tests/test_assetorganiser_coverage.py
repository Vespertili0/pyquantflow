"""Offline coverage and property-based invariant tests for ``AssetOrganiser``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.core.panel import normalise_utc_index
from pyquantflow.data.assetorganiser import (
    AssetOrganiser,
    LabelPipeline,
    PanelBuilder,
    PipelineStage,
)
from pyquantflow.data.labels import BaseLabelFactory, TripleBarrierLabelFactory
from pyquantflow.model.cross_validation import PurgedKFoldCV
from tests.strategies import multi_asset_panel

pytestmark = pytest.mark.offline


class _ModernMockLabelFactory(BaseLabelFactory):
    """3-arg mock factory supporting ``bar_index``."""

    def __init__(self, horizon_days: int = 0) -> None:
        self.horizon_days = horizon_days
        self.received_bar_indices: list[pd.Index | None] = []
        self.received_returns: list[pd.Series | None] = []

    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
        t1 = ticker_df.index + pd.Timedelta(days=self.horizon_days)
        return pd.DataFrame(
            {"label": np.ones(len(ticker_df), dtype=int), "t1": t1},
            index=ticker_df.index,
        )

    def generate_weights(
        self,
        t1: pd.Series,
        returns: pd.Series | None = None,
        bar_index: pd.Index | None = None,
    ) -> pd.Series:
        self.received_bar_indices.append(bar_index)
        self.received_returns.append(returns)
        return pd.Series(np.ones(len(t1), dtype=float), index=t1.index)


class _LegacyTwoArgLabelFactory(BaseLabelFactory):
    """Legacy 2-arg subclass without ``bar_index``."""

    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {"label": np.ones(len(ticker_df), dtype=int), "t1": ticker_df.index},
            index=ticker_df.index,
        )

    def generate_weights(
        self, t1: pd.Series, returns: pd.Series | None = None
    ) -> pd.Series:  # type: ignore[override]
        return pd.Series(np.ones(len(t1), dtype=float), index=t1.index)


def _make_ohlcv_data_map(
    n: int = 160, seed: int = 42, tz: str | None = "UTC"
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="1D", tz=tz)
    data_map = {}
    for tk in ("AAA", "BBB"):
        rets = rng.normal(0.0005, 0.015, n)
        close = 100.0 * np.exp(np.cumsum(rets))
        high = close * (1.0 + np.abs(rng.normal(0.0, 0.005, n)))
        low = close * (1.0 - np.abs(rng.normal(0.0, 0.005, n)))
        open_ = (high + low) / 2.0
        high = np.maximum(high, np.maximum(open_, close))
        low = np.minimum(low, np.minimum(open_, close))
        df = pd.DataFrame(
            {
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": rng.uniform(1000.0, 100000.0, n),
                "feature1": rng.normal(0.0, 1.0, n),
                "feature2": rng.normal(0.0, 1.0, n),
                "target": rng.integers(0, 2, n),
                "returns": pd.Series(close, index=dates).pct_change(),
            },
            index=dates,
        )
        df.index.name = "datetime"
        data_map[tk] = df
    return data_map, dates[int(n * 0.7)]


class TestPanelBuilderAndStateSync:
    def test_panel_builder_split_raises_on_missing_datetime_or_empty_train(self):
        builder = PanelBuilder(cutoff_date="2020-02-01")
        no_dt = pd.DataFrame({"Close": [100.0, 101.0]})
        with pytest.raises(ValueError, match="datetime"):
            builder.split_train_test(no_dt)

        dates = pd.date_range("2020-02-01", periods=5, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        all_test = pd.DataFrame({"Close": np.arange(5, dtype=float)}, index=midx)
        with pytest.raises(ValueError, match="empty"):
            builder.split_train_test(all_test)

    def test_cutoff_date_and_target_features_property_sync(self):
        data_map, cutoff = _make_ohlcv_data_map(n=60)
        org = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        org.prepare_multi_asset_frame()

        new_cutoff = data_map["AAA"].index[20]
        org.cutoff_date = new_cutoff
        assert org._panel.cutoff_date == new_cutoff
        train_dts = org.multi_asset_train.index.get_level_values("datetime")
        assert (train_dts < new_cutoff).all()

        org.target_features = ["new_target"]
        assert org._labels.target_features == ["new_target"]


class TestEventFilterAndCusum:
    def test_downsample_to_events_formats_and_tz_normalisation(self):
        data_map, cutoff = _make_ohlcv_data_map(n=40, tz="UTC")
        org = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org.prepare_multi_asset_frame()

        # Pass tz-naive timestamps to filter UTC panel cleanly
        naive_events = [
            pd.Timestamp("2020-01-03"),
            pd.Timestamp("2020-01-05"),
        ]
        org.downsample_to_events(naive_events)
        assert len(org.multi_asset) == 4  # 2 dates * 2 tickers

        with pytest.raises(TypeError):
            org.downsample_to_events("invalid")  # type: ignore[arg-type]

    def test_event_filter_explicit_difference_avoids_monotonic_divergence(self):
        # Monotonic strictly increasing training segment, non-monotonic test segment
        dates = pd.date_range("2020-01-01", periods=30, freq="1D", tz="UTC")
        vals = np.concatenate([np.linspace(10.0, 20.0, 20), np.array([19.0, 21.0] * 5)])
        df = pd.DataFrame(
            {"Close": vals, "custom_sig": vals, "target": np.zeros(30, dtype=int)},
            index=dates,
        )
        df.index.name = "datetime"
        org_true = AssetOrganiser(
            data_map={"AAA": df}, cutoff_date=dates[20], target_features=["target"]
        )
        org_true.prepare_multi_asset_frame()
        alphas_true = org_true.downsample_to_cusum_events(
            target_events_train=5, filter_col="custom_sig", span=5, difference=True
        )
        assert "AAA" in alphas_true

        # With difference=False, raw custom_sig is NOT differenced even though train is monotonic
        org_false = AssetOrganiser(
            data_map={"AAA": df}, cutoff_date=dates[20], target_features=["target"]
        )
        org_false.prepare_multi_asset_frame()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            alphas_false = org_false.downsample_to_cusum_events(
                target_events_train=5, filter_col="custom_sig", span=5, difference=False
            )
        assert (
            len(org_false.multi_asset) != len(org_true.multi_asset)
            or alphas_false != alphas_true
        )

    def test_cusum_missing_vol_col_fails_loudly(self):
        data_map, cutoff = _make_ohlcv_data_map(n=40)
        org = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org.prepare_multi_asset_frame()

        with pytest.raises(KeyError, match="missing_vol"):
            org.downsample_to_cusum_events(
                target_events_train=5, filter_col="returns", vol_col="missing_vol"
            )

    def test_cusum_uniqueness_and_build_learning_pipeline_auto_resolves_t1(self):
        data_map, cutoff = _make_ohlcv_data_map(n=100)
        org = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=5, vol_span=10),
        )
        # Direct call without t1_col still raises ValueError
        org.prepare_multi_asset_frame()
        with pytest.raises(ValueError, match="t1_col"):
            org.downsample_to_cusum_events(
                target_events_train=10, filter_col="Close", objective="uniqueness"
            )

        # build_learning_pipeline auto-resolves t1_col="t1" when objective="uniqueness"
        alphas = org.build_learning_pipeline(
            target_events_train=10,
            filter_col="Close",
            span=10,
            objective="uniqueness",
        )
        assert set(alphas.keys()) == {"AAA", "BBB"}
        assert "weight" in org.multi_asset.columns


class TestSampleWeightsHardening:
    def test_explicit_bar_index_tracking_from_multi_asset_without_data_map(self):
        data_map, cutoff = _make_ohlcv_data_map(n=40)
        multi_asset = (
            pd.concat(
                {tk: df for tk, df in data_map.items()}, names=["ticker", "datetime"]
            )
            .swaplevel()
            .sort_index()
        )
        full_len_aaa = len(data_map["AAA"])

        factory = _ModernMockLabelFactory(horizon_days=2)
        org = AssetOrganiser(
            multi_asset=multi_asset,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=factory,
        )
        org.apply_continuous_labels()
        # Downsample to sparse events
        org.downsample_to_events(list(data_map["AAA"].index[::4]))
        org.apply_sample_weights()

        # Even without data_map, bar_index from continuous panel must be passed (len >= train bars)
        assert len(factory.received_bar_indices) > 0
        assert all(idx is not None for idx in factory.received_bar_indices)
        # First ticker's continuous training bar_index has far more bars than downsampled events
        assert len(factory.received_bar_indices[0]) > len(
            org.multi_asset_train.xs("AAA", level="ticker")
        )
        assert full_len_aaa > len(org.multi_asset.xs("AAA", level="ticker"))

    def test_legacy_two_arg_generate_weights_emits_deprecation_warning(self):
        data_map, cutoff = _make_ohlcv_data_map(n=30)
        org = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=_LegacyTwoArgLabelFactory(),
        )
        org.apply_continuous_labels()
        with pytest.warns(DeprecationWarning, match="bar_index"):
            org.apply_sample_weights()

    def test_apply_sample_weights_uses_forward_returns_and_no_median_leakage(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="1D", tz="UTC")
        prices = np.array(
            [100.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 500.0]
        )
        df = pd.DataFrame({"Close": prices}, index=dates)
        df.index.name = "datetime"

        class _CaptureFactory(BaseLabelFactory):
            def __init__(self) -> None:
                self.captured_returns: list[pd.Series] = []

            def generate_labels(
                self, ticker_df: pd.DataFrame, price_col: str = "Close"
            ) -> pd.DataFrame:
                # Bar 0 has t1 = bar 1 (+20% forward return); bar 1 has t1 = bar 2 (0% return)
                return pd.DataFrame(
                    {
                        "label": np.ones(len(ticker_df), dtype=int),
                        "t1": ticker_df.index + pd.Timedelta(days=1),
                    },
                    index=ticker_df.index,
                )

            def generate_weights(
                self,
                t1: pd.Series,
                returns: pd.Series | None = None,
                bar_index: pd.Index | None = None,
            ) -> pd.Series:
                if returns is not None:
                    self.captured_returns.append(returns.copy())
                    return returns.abs().fillna(0.0) + 1e-6
                return pd.Series(1.0, index=t1.index)

        factory = _CaptureFactory()
        org = AssetOrganiser(
            data_map={"AAA": df},
            cutoff_date=dates[6],
            target_features=["label"],
            label_factory=factory,
        )
        org.apply_continuous_labels()
        org.apply_sample_weights()

        # Bar 0 forward return [t0, t1] = (120 / 100) - 1 = 0.20 (never backward pct_change 0.0!)
        train_rets = factory.captured_returns[0]
        assert train_rets.iloc[0] == pytest.approx(0.20)
        # Bar 1 has 0% forward return -> must NOT be overwritten by iloc[0] or median hack
        assert train_rets.iloc[1] == pytest.approx(0.0)

    def test_apply_sample_weights_raises_on_empty_purged_train_mask(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="1D", tz="UTC")
        df = pd.DataFrame({"Close": 100.0 + np.arange(10, dtype=float)}, index=dates)
        df.index.name = "datetime"
        midx = pd.MultiIndex.from_arrays(
            [dates, ["AAA"] * 10], names=["datetime", "ticker"]
        )
        panel = pd.DataFrame(
            {
                "Close": df["Close"].values,
                "label": 1,
                # All horizons extend past cutoff dates[4]
                "t1": dates + pd.Timedelta(days=6),
            },
            index=midx,
        )
        lp = LabelPipeline(
            label_factory=_ModernMockLabelFactory(),
            weight_col="weight",
            target_features=["label"],
        )
        with pytest.raises(ValueError, match="empty|purged"):
            lp.apply_sample_weights(panel, cutoff_date=str(dates[4]))

    def test_apply_continuous_labels_tz_naive_multi_asset_no_join_wipeout(self):
        dates_naive = pd.date_range("2020-01-01", periods=20, freq="1D")
        midx = pd.MultiIndex.from_product(
            [dates_naive, ["AAA"]], names=["datetime", "ticker"]
        )
        panel = pd.DataFrame(
            {
                "Open": 100.0 + np.arange(20, dtype=float),
                "High": 101.0 + np.arange(20, dtype=float),
                "Low": 99.0 + np.arange(20, dtype=float),
                "Close": 100.0 + np.arange(20, dtype=float),
            },
            index=midx,
        )
        org = AssetOrganiser(
            multi_asset=panel,
            cutoff_date="2020-01-12",
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=3, vol_span=5),
        )
        org.apply_continuous_labels()
        assert len(org.multi_asset) > 0
        assert str(org.multi_asset.index.get_level_values("datetime").tz) == "UTC"


class TestIchimokuRegimeHardening:
    def test_ichimoku_forwards_displacement_strict_subset_and_preserves_warmup_nans(
        self,
    ):
        data_map, cutoff = _make_ohlcv_data_map(n=200, seed=99)

        org_std = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org_std.apply_ichimoku_regime(mode="standard", displacement=26)
        std = org_std.multi_asset["ichimoku_regime"]

        org_conf = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org_conf.apply_ichimoku_regime(mode="confirmed", displacement=26)
        conf = org_conf.multi_asset["ichimoku_regime"]

        org_strict = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org_strict.apply_ichimoku_regime(mode="strict", displacement=26)
        strict = org_strict.multi_asset["ichimoku_regime"]

        # Warm-up NaNs must be preserved (never coerced to 0)
        aaa_std = std.xs("AAA", level="ticker")
        aaa_strict = strict.xs("AAA", level="ticker")
        assert aaa_std.iloc[:77].isna().all()
        assert aaa_strict.iloc[:103].isna().all()
        assert aaa_strict.iloc[103:].notna().all()

        # On all rows where strict is valid, strict <= confirmed <= standard
        valid_mask = strict.notna() & conf.notna() & std.notna()
        assert not ((strict[valid_mask] == 1.0) & (conf[valid_mask] == 0.0)).any()
        assert not ((strict[valid_mask] == 1.0) & (std[valid_mask] == 0.0)).any()
        assert set(strict.dropna().unique()).issubset({0.0, 1.0})

        # Custom displacement=10 must actually shift warm-up & signal timings
        org_d10 = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org_d10.apply_ichimoku_regime(mode="standard", displacement=10)
        d10 = org_d10.multi_asset["ichimoku_regime"].xs("AAA", level="ticker")
        assert d10.iloc[:61].isna().all()
        assert d10.iloc[61:].notna().all()

        with pytest.raises(ValueError):
            org_d10.apply_ichimoku_regime(mode="invalid_mode")

    def test_ichimoku_after_build_learning_pipeline_uses_continuous_bars(self):
        """Post-CUSUM downsampling must evaluate Ichimoku on continuous bars."""
        data_map, cutoff = _make_ohlcv_data_map(n=220, seed=101)

        org_ref = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org_ref.apply_ichimoku_regime(mode="strict", displacement=26)
        ref_regime = org_ref.multi_asset["ichimoku_regime"]

        org_ds = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=5, vol_span=10),
        )
        org_ds.build_learning_pipeline(
            target_events_train=15,
            filter_col="Close",
            span=10,
        )
        assert org_ds._is_downsampled is True
        assert org_ds.stage == PipelineStage.WEIGHTED
        # Fewer downsampled rows than the 104-bar strict warm-up window proves
        # computing on downsampled rows alone would yield 100% NaN.
        assert len(org_ds.multi_asset.xs("AAA", level="ticker")) < 104

        org_ds.apply_ichimoku_regime(mode="strict", displacement=26)

        assert org_ds._is_downsampled is True
        assert org_ds.stage == PipelineStage.WEIGHTED
        assert "ichimoku_regime" in org_ds.multi_asset.columns
        assert "ichimoku_regime" in org_ds.multi_asset_train.columns
        assert "ichimoku_regime" in org_ds.multi_asset_test.columns
        for intermediate_col in (
            "tenkan_sen",
            "kijun_sen",
            "span_a",
            "span_b",
            "span_a_shifted",
            "span_b_shifted",
        ):
            assert intermediate_col not in org_ds.multi_asset.columns

        ds_regime = org_ds.multi_asset["ichimoku_regime"]
        expected_regime = ref_regime.reindex(ds_regime.index)
        pd.testing.assert_series_equal(ds_regime, expected_regime)
        pd.testing.assert_series_equal(
            org_ds.multi_asset_train["ichimoku_regime"],
            ref_regime.reindex(org_ds.multi_asset_train.index),
        )
        pd.testing.assert_series_equal(
            org_ds.multi_asset_test["ichimoku_regime"],
            ref_regime.reindex(org_ds.multi_asset_test.index),
        )

        # Post-warm-up rows (including all test rows) must be valid binary values
        assert org_ds.multi_asset_test["ichimoku_regime"].notna().all()
        assert ds_regime.notna().any()
        assert set(ds_regime.dropna().unique()).issubset({0.0, 1.0})

    @pytest.mark.parametrize("mode", ["standard", "confirmed", "strict"])
    def test_ichimoku_after_downsample_to_events_matches_continuous_panel(
        self, mode: str
    ):
        """Downsampled multi_asset without data_map matches continuous panel across modes."""
        data_map, cutoff = _make_ohlcv_data_map(n=200, seed=77)
        multi_asset = (
            pd.concat(
                {tk: df for tk, df in data_map.items()}, names=["ticker", "datetime"]
            )
            .swaplevel()
            .sort_index()
        )

        org_ref = AssetOrganiser(
            multi_asset=multi_asset, cutoff_date=cutoff, target_features=["target"]
        )
        org_ref.apply_ichimoku_regime(mode=mode, displacement=26)
        ref_regime = org_ref.multi_asset["ichimoku_regime"]

        org_ds = AssetOrganiser(
            multi_asset=multi_asset, cutoff_date=cutoff, target_features=["target"]
        )
        # Keep sparse every-5th-bar events across warm-up and post-warm-up periods
        event_dates = list(data_map["AAA"].index[::5])
        org_ds.downsample_to_events(event_dates)
        assert org_ds._is_downsampled is True

        # Re-applying should also cleanly replace any prior ichimoku_regime column
        org_ds.apply_ichimoku_regime(mode="standard", displacement=26)
        org_ds.apply_ichimoku_regime(mode=mode, displacement=26)

        ds_regime = org_ds.multi_asset["ichimoku_regime"]
        pd.testing.assert_series_equal(ds_regime, ref_regime.reindex(ds_regime.index))
        assert org_ds.multi_asset_test["ichimoku_regime"].notna().all()

    def test_ichimoku_post_downsampling_non_leakage_under_post_cutoff_shock(self):
        """Perturbing post-cutoff bars must not alter pre-cutoff training ichimoku_regime."""
        base_map, cutoff = _make_ohlcv_data_map(n=220, seed=55)
        shock_map = {tk: df.copy() for tk, df in base_map.items()}
        for tk, df in shock_map.items():
            post_mask = df.index >= cutoff
            df.loc[post_mask, ["Open", "High", "Low", "Close"]] *= 2.5
            shock_map[tk] = df

        factory = TripleBarrierLabelFactory(horizon=5, vol_span=10)
        org_base = AssetOrganiser(
            data_map=base_map,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=factory,
        )
        org_base.build_learning_pipeline(
            target_events_train=15, filter_col="Close", span=10
        )
        org_base.apply_ichimoku_regime(mode="strict", displacement=26)

        org_shock = AssetOrganiser(
            data_map=shock_map,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=factory,
        )
        org_shock.build_learning_pipeline(
            target_events_train=15, filter_col="Close", span=10
        )
        org_shock.apply_ichimoku_regime(mode="strict", displacement=26)

        pd.testing.assert_series_equal(
            org_base.multi_asset_train["ichimoku_regime"],
            org_shock.multi_asset_train["ichimoku_regime"],
            check_exact=True,
        )

    def test_ichimoku_downsampled_without_ohlc_columns_and_feeds_payload(self):
        """Even if High/Low are dropped post-downsampling, _continuous_prices_panel supplies Ichimoku."""
        data_map, cutoff = _make_ohlcv_data_map(n=200, seed=88)

        org_ref = AssetOrganiser(
            data_map=data_map, cutoff_date=cutoff, target_features=["target"]
        )
        org_ref.apply_ichimoku_regime(mode="strict", displacement=26)
        ref_regime = org_ref.multi_asset["ichimoku_regime"]

        org_ds = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        event_dates = list(data_map["AAA"].index[110::4])
        org_ds.downsample_to_events(event_dates)
        assert org_ds._is_downsampled is True

        # Simulate feature pruning dropping OHLC from downsampled multi_asset
        stripped = org_ds.multi_asset.drop(columns=["Open", "High", "Low"])
        org_ds.update_multi_asset(stripped)
        org_ds.apply_ichimoku_regime(mode="strict", displacement=26)

        pd.testing.assert_series_equal(
            org_ds.multi_asset["ichimoku_regime"],
            ref_regime.reindex(org_ds.multi_asset.index),
        )
        split = org_ds.get_classifierengine_payload(
            features=["feature1", "ichimoku_regime"]
        )
        assert "ichimoku_regime" in split.train.feature_names
        assert split.test.X["ichimoku_regime"].notna().all()

    def test_label_pipeline_ichimoku_unsorted_continuous_and_fallback(self):
        """LabelPipeline sorts unsorted continuous_panel per ticker and falls back per missing ticker."""
        data_map, _cutoff = _make_ohlcv_data_map(n=150, seed=33)
        ref_panel = (
            pd.concat(
                {tk: df for tk, df in data_map.items()}, names=["ticker", "datetime"]
            )
            .swaplevel()
            .sort_index()
        )
        lp = LabelPipeline(
            label_factory=None, weight_col="weight", target_features=["target"]
        )
        expected = lp.apply_ichimoku_regime(
            ref_panel, mode="confirmed", displacement=26
        )

        # Reverse continuous_panel order and keep only AAA in continuous_panel
        # while downsampled multi_asset contains AAA and BBB.
        unsorted_aaa = ref_panel.loc[
            ref_panel.index.get_level_values("ticker") == "AAA"
        ].iloc[::-1]
        ds_multi = ref_panel.iloc[::3]
        result = lp.apply_ichimoku_regime(
            ds_multi,
            mode="confirmed",
            displacement=26,
            continuous_panel=unsorted_aaa,
        )

        aaa_res = result.xs("AAA", level="ticker")["ichimoku_regime"]
        aaa_exp = expected.xs("AAA", level="ticker")["ichimoku_regime"].reindex(
            aaa_res.index
        )
        pd.testing.assert_series_equal(aaa_res, aaa_exp)
        assert set(result.index.get_level_values("ticker").unique()) == {"AAA", "BBB"}

        # Empty DataFrame preserves ichimoku_regime column cleanly
        empty_res = lp.apply_ichimoku_regime(
            ds_multi.iloc[:0], mode="strict", displacement=26
        )
        assert empty_res.empty
        assert "ichimoku_regime" in empty_res.columns


class TestPurgedOOFBridge:
    def test_add_model_predictions_requires_unfitted_model_and_purged_cv(self):
        data_map, cutoff = _make_ohlcv_data_map(n=60)
        org = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=3, vol_span=5),
        )
        org.apply_continuous_labels()

        # 1. Missing cv raises ValueError
        with pytest.raises(ValueError, match="cv"):
            org.add_model_predictions(
                DecisionTreeClassifier(random_state=42),
                features=["feature1", "feature2"],
                cv=None,
            )

        # 2. Already-fitted model raises ValueError
        fitted_model = DecisionTreeClassifier(random_state=42).fit(
            org.multi_asset_train[["feature1", "feature2"]],
            org.multi_asset_train["label"],
        )
        with pytest.raises(ValueError, match="unfitted|fitted"):
            org.add_model_predictions(
                fitted_model,
                features=["feature1", "feature2"],
                cv=PurgedKFoldCV(n_splits=3, embargo_pct=0.01),
            )

        # 3. Non-purging KFold without t1 support raises when t1 is present
        with pytest.raises((TypeError, ValueError)):
            org.add_model_predictions(
                DecisionTreeClassifier(random_state=42),
                features=["feature1", "feature2"],
                cv=KFold(n_splits=3),
            )

    def test_add_model_predictions_oof_on_train_full_fit_on_test_and_class_names(self):
        dates = pd.date_range("2020-01-01", periods=60, freq="1D", tz="UTC")
        rng = np.random.default_rng(123)
        df = pd.DataFrame(
            {
                "Close": 100.0 + np.arange(60, dtype=float),
                "feature1": rng.normal(0.0, 1.0, 60),
                "feature2": rng.normal(0.0, 1.0, 60),
                # Signed ternary labels {-1, 0, 1}
                "label": np.array([-1, 0, 1] * 20),
                "t1": dates + pd.Timedelta(days=2),
            },
            index=dates,
        )
        df.index.name = "datetime"

        org = AssetOrganiser(
            data_map={"AAA": df},
            cutoff_date=dates[40],
            target_features=["label"],
        )
        org.prepare_multi_asset_frame()

        cv = PurgedKFoldCV(n_splits=4, embargo_pct=0.0)
        org.add_model_predictions(
            DecisionTreeClassifier(max_depth=3, random_state=42),
            features=["feature1", "feature2"],
            prefix="primary",
            cv=cv,
        )

        # Class-named probability columns matching classes_ = [-1, 0, 1]
        for cls in (-1, 0, 1):
            assert f"primary_proba{cls}" in org.multi_asset.columns
        assert "primary_pred" in org.multi_asset.columns
        assert "primary_entropy" in org.multi_asset.columns

        # Train rows have finite OOF predictions and probabilities summing to 1.0
        train_df = org.multi_asset_train
        test_df = org.multi_asset_test
        assert train_df["primary_pred"].notna().all()
        assert test_df["primary_pred"].notna().all()

        train_prob_sum = train_df[
            ["primary_proba-1", "primary_proba0", "primary_proba1"]
        ].sum(axis=1)
        np.testing.assert_allclose(train_prob_sum.values, 1.0, atol=1e-12)

        # Verify OOF vs in-sample: an unregularised tree on random features gets 100% in-sample,
        # whereas purged OOF cannot memorise train labels!
        org_oof = AssetOrganiser(
            data_map={"AAA": df},
            cutoff_date=dates[40],
            target_features=["label"],
        )
        org_oof.prepare_multi_asset_frame()
        org_oof.add_model_predictions(
            DecisionTreeClassifier(random_state=42),
            features=["feature1", "feature2"],
            prefix="primary",
            cv=cv,
        )
        oof_acc = (
            org_oof.multi_asset_train["primary_pred"]
            == org_oof.multi_asset_train["label"]
        ).mean()
        assert oof_acc < 1.0

    def test_add_model_predictions_filter_prediction(self):
        data_map, cutoff = _make_ohlcv_data_map(n=60)
        org = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        org.prepare_multi_asset_frame()
        # Use DummyClassifier predicting constant 1
        org.add_model_predictions(
            DummyClassifier(strategy="constant", constant=1),
            features=["feature1"],
            prefix="primary",
            filter_prediction=1,
            cv=PurgedKFoldCV(n_splits=3, embargo_pct=0.0),
            t1_col=None,
        )
        assert (org.multi_asset["primary_pred"] == 1).all()

    def test_build_learning_pipeline_uniqueness_default_target_events_none(self):
        """objective='uniqueness' must work with default target_events_train=None."""
        dates = pd.date_range("2023-01-01", periods=120, freq="B", tz="UTC")
        rng = np.random.default_rng(42)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates))))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": 1000.0,
            },
            index=dates,
        )
        org = AssetOrganiser(
            data_map={"AAA": df},
            cutoff_date="2023-05-01",
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=5, vol_span=10),
        )
        alphas = org.build_learning_pipeline(objective="uniqueness", span=10)
        assert "AAA" in alphas
        assert np.isfinite(alphas["AAA"])
        assert org.multi_asset is not None
        assert "weight" in org.multi_asset.columns


class TestPostCutoffPerturbationInvariance:
    @settings(max_examples=15, deadline=None)
    @given(
        panel=multi_asset_panel(min_bars=45, max_bars=65),
        shock=st.floats(min_value=0.1, max_value=5.0),
    )
    def test_hypothesis_post_cutoff_perturbation_invariant(self, panel, shock):
        """
        Fuzz staggered multi-asset panels: perturbing post-cutoff rows (dt >= cutoff)
        must NEVER alter training CUSUM alphas, training sample weights, or training
        purged OOF predictions.
        """
        panel_a = normalise_utc_index(panel.copy())
        dates = panel_a.index.get_level_values("datetime").unique().sort_values()
        cutoff_ts = dates[len(dates) // 2]

        panel_b = panel_a.copy()
        test_mask = panel_b.index.get_level_values("datetime") >= cutoff_ts
        panel_b.loc[test_mask, "Close"] = panel_b.loc[test_mask, "Close"] * (
            1.0 + shock
        )
        panel_b.loc[test_mask, "High"] = panel_b.loc[test_mask, "High"] * (1.0 + shock)
        panel_b.loc[test_mask, "Low"] = panel_b.loc[test_mask, "Low"] * (1.0 + shock)

        factory = TripleBarrierLabelFactory(horizon=3, vol_span=5)

        org_a = AssetOrganiser(
            multi_asset=panel_a,
            cutoff_date=cutoff_ts,
            target_features=["label"],
            label_factory=factory,
        )
        alphas_a = org_a.build_learning_pipeline(
            target_events_train=10,
            filter_col="Close",
            span=5,
        )

        org_b = AssetOrganiser(
            multi_asset=panel_b,
            cutoff_date=cutoff_ts,
            target_features=["label"],
            label_factory=factory,
        )
        alphas_b = org_b.build_learning_pipeline(
            target_events_train=10,
            filter_col="Close",
            span=5,
        )

        # 1. Training CUSUM alphas invariant
        assert alphas_a == alphas_b

        # 2. Training sample weights invariant
        pd.testing.assert_series_equal(
            org_a.multi_asset_train["weight"],
            org_b.multi_asset_train["weight"],
            atol=1e-12,
        )

        # 3. Training purged OOF predictions invariant
        cv = PurgedKFoldCV(n_splits=3, embargo_pct=0.0)
        org_a.add_model_predictions(
            DecisionTreeClassifier(max_depth=3, random_state=42),
            features=["Close", "Volume"],
            prefix="prim",
            cv=cv,
        )
        org_b.add_model_predictions(
            DecisionTreeClassifier(max_depth=3, random_state=42),
            features=["Close", "Volume"],
            prefix="prim",
            cv=cv,
        )
        pd.testing.assert_series_equal(
            org_a.multi_asset_train["prim_pred"],
            org_b.multi_asset_train["prim_pred"],
        )


def test_build_fit_kwargs_and_add_model_predictions_skip_weights_for_weight_free_pipeline():
    """
    _build_fit_kwargs must inspect the final estimator of a sklearn Pipeline and
    skip sample_weight when the final step (e.g. KNeighborsClassifier) does not
    accept it, preventing TypeError in add_model_predictions.
    """
    sw = np.ones(10, dtype=float)
    knn_pipe = Pipeline(
        [("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=3))]
    )
    dt_pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=0))]
    )
    assert AssetOrganiser._build_fit_kwargs(knn_pipe, sw) == {}
    assert "clf__sample_weight" in AssetOrganiser._build_fit_kwargs(dt_pipe, sw)

    dates = pd.date_range("2024-01-01", periods=40, freq="1D", tz="UTC")
    rng = np.random.default_rng(7)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates))))
    df = pd.DataFrame(
        {
            "Close": prices,
            "feat1": rng.normal(0.0, 1.0, len(dates)),
            "feat2": rng.normal(0.0, 1.0, len(dates)),
            "label": rng.integers(0, 2, len(dates)),
            "t1": pd.Series(dates + pd.Timedelta(days=1), index=dates),
            "sample_weight": np.full(len(dates), 1.0),
        },
        index=dates,
    )
    df.index.name = "datetime"
    organiser = AssetOrganiser(
        data_map={"AAA": df},
        cutoff_date=dates[25],
        target_features=["label"],
        weight_col="sample_weight",
    )
    organiser.prepare_multi_asset_frame()
    organiser.slice_train_test()
    cv = PurgedKFoldCV(n_splits=3, embargo_pct=0.0)
    organiser.add_model_predictions(
        knn_pipe,
        features=["feat1", "feat2"],
        prefix="knn_prim",
        cv=cv,
        weight_col="sample_weight",
    )
    assert "knn_prim_pred" in organiser.multi_asset_train.columns
    assert "knn_prim_pred" in organiser.multi_asset_test.columns
