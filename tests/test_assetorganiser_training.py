"""Offline tests for ``AssetOrganiser`` typed ``TrainTestSplit`` payload & training integration."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.core import (
    RESERVED_METADATA_COLUMNS,
    LabelSchema,
    QuantDataset,
    TrainTestSplit,
)
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels import TripleBarrierLabelFactory
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.manager import ClassifierEngine
from pyquantflow.model.training import HyperparameterOptimiser
from tests.strategies import multi_asset_panel

pytestmark = pytest.mark.offline


def _make_panel_data_map(
    n: int = 30, seed: int = 42
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="1D", tz="UTC")
    data_map = {}
    for tk in ("AAA", "BBB"):
        close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": rng.uniform(1000.0, 10000.0, n),
                "feature1": rng.normal(0.0, 1.0, n),
                "target": rng.integers(0, 2, n),
                "weight": rng.uniform(0.5, 1.5, n),
                "t1": dates + pd.Timedelta(days=2),
            },
            index=dates,
        )
        df.index.name = "datetime"
        data_map[tk] = df
    return data_map, dates[int(n * 0.7)]


class TestGetClassifierEnginePayloadContract:
    def test_returns_validated_train_test_split_with_1d_y_and_t1(self):
        data_map, cutoff = _make_panel_data_map()
        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
            weight_col="weight",
        )
        organiser.prepare_multi_asset_frame()

        split = organiser.get_classifierengine_payload(
            features=["feature1", "weight", "t1", "tbl_return", "target", "label"]
        )

        assert isinstance(split, TrainTestSplit)
        assert isinstance(split.train, QuantDataset)
        assert isinstance(split.test, QuantDataset)
        assert split.cutoff_date == cutoff

        assert split.train.feature_names == ("feature1",)
        assert split.test.feature_names == ("feature1",)
        assert not set(split.train.feature_names) & RESERVED_METADATA_COLUMNS

        assert isinstance(split.train.y, pd.Series)
        assert isinstance(split.test.y, pd.Series)
        assert split.train.y.ndim == 1
        assert split.train.label_schema == LabelSchema.BINARY

        assert split.train.t1 is not None
        assert str(split.train.t1.dt.tz) == "UTC"
        assert (split.train.t1 < split.cutoff_date).all()

        assert split.train.sample_weight is not None
        assert len(split.train.sample_weight) == len(split.train)

    def test_strips_custom_t1_and_reserved_columns_from_features(self):
        data_map, cutoff = _make_panel_data_map()
        for df in data_map.values():
            df["custom_horizon"] = df["t1"]
            df["tbl_return"] = 0.01

        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
            weight_col="weight",
        )
        organiser.prepare_multi_asset_frame()

        split = organiser.get_classifierengine_payload(
            features=["feature1", "custom_horizon", "tbl_return", "weight", "target"],
            t1_col="custom_horizon",
        )
        assert split.train.feature_names == ("feature1",)
        assert split.train.t1 is not None

    def test_label_schema_explicit_and_inferred_variants(self):
        dates = pd.date_range("2020-01-01", periods=40, freq="1D", tz="UTC")
        rng = np.random.default_rng(7)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 40)))
        base_df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(40, 1000.0),
                "feature1": rng.normal(0.0, 1.0, 40),
                "signed_y": np.array([-1, 0, 1] * 13 + [0]),
            },
            index=dates,
        )
        base_df.index.name = "datetime"

        # 1. Signed ternary inference
        org_signed = AssetOrganiser(
            data_map={"AAA": base_df},
            cutoff_date=dates[25],
            target_features=["signed_y"],
        )
        split_signed = org_signed.get_classifierengine_payload(features=["feature1"])
        assert split_signed.train.label_schema == LabelSchema.SIGNED_TERNARY

        # 2. TripleBarrierLabelFactory -> ORDINAL_TERNARY inference
        org_tb = AssetOrganiser(
            data_map={"AAA": base_df},
            cutoff_date=dates[25],
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=3, vol_span=5),
        )
        org_tb.apply_continuous_labels()
        split_tb = org_tb.get_classifierengine_payload(features=["feature1"])
        assert split_tb.train.label_schema == LabelSchema.ORDINAL_TERNARY

        # 3. Explicit label_schema string override
        org_bin = AssetOrganiser(
            data_map={
                "AAA": base_df.assign(bin_y=np.array([0, 1] * 20)),
            },
            cutoff_date=dates[25],
            target_features=["bin_y"],
        )
        split_explicit = org_bin.get_classifierengine_payload(
            features=["feature1"], label_schema="ordinal_ternary"
        )
        assert split_explicit.train.label_schema == LabelSchema.ORDINAL_TERNARY

    def test_tickers_filter_applied_to_train_and_test(self):
        data_map, cutoff = _make_panel_data_map()
        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
            weight_col="weight",
        )
        organiser.prepare_multi_asset_frame()

        split = organiser.get_classifierengine_payload(
            features=["feature1"], tickers=["AAA"]
        )
        assert set(split.train.X.index.get_level_values("ticker").unique()) == {"AAA"}
        assert set(split.test.X.index.get_level_values("ticker").unique()) == {"AAA"}
        assert set(split.train.y.index.get_level_values("ticker").unique()) == {"AAA"}
        assert set(split.test.y.index.get_level_values("ticker").unique()) == {"AAA"}

    def test_classifier_engine_receives_train_test_split(self):
        data_map, cutoff = _make_panel_data_map()
        organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff,
            target_features=["target"],
            weight_col="weight",
        )
        organiser.prepare_multi_asset_frame()
        split = organiser.get_classifierengine_payload(features=["feature1"])

        optimiser = HyperparameterOptimiser(
            study_name="test_wave2e_mock", direction="maximize"
        )
        engine = ClassifierEngine(optimiser=optimiser)
        engine.run_pipeline = MagicMock(return_value={"status": "ok"})

        cv = PurgedKFoldCV(n_splits=2, embargo_pct=0.0)
        pipe = Pipeline([("tree", DecisionTreeClassifier(random_state=42))])
        engine.run_pipeline(split, model_factory=lambda trial: pipe, cv=cv, n_trials=1)

        engine.run_pipeline.assert_called_once()
        passed_split = engine.run_pipeline.call_args.args[0]
        assert isinstance(passed_split, TrainTestSplit)
        assert passed_split.train.t1 is not None


class TestAssetOrganiserConstructorAndFormatting:
    def test_constructor_validation_errors(self):
        data_map, cutoff = _make_panel_data_map(n=10)
        multi_asset = pd.concat(
            {tk: df for tk, df in data_map.items()}, names=["ticker", "datetime"]
        ).swaplevel()

        with pytest.raises(ValueError):
            AssetOrganiser(
                data_map=data_map,
                multi_asset=multi_asset,
                cutoff_date=cutoff,
                target_features=["target"],
            )
        with pytest.raises(ValueError):
            AssetOrganiser(cutoff_date=cutoff, target_features=["target"])
        with pytest.raises(ValueError):
            AssetOrganiser(data_map=data_map, target_features=["target"])
        with pytest.raises(ValueError):
            AssetOrganiser(data_map=data_map, cutoff_date=cutoff)

    def test_multi_asset_splits_immediately_and_to_tsfeatures_format(self):
        data_map, cutoff = _make_panel_data_map(n=10)
        df_a = data_map["AAA"].copy()
        df_a["ticker"] = "AAA"
        multi_asset = df_a.reset_index().set_index(["datetime", "ticker"])
        cutoff = df_a.index[7]

        organiser = AssetOrganiser(
            multi_asset=multi_asset,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        assert organiser.multi_asset_train is not None
        assert organiser.multi_asset_test is not None
        # With t1 = datetime + 2d, rows with t1 >= cutoff (index 5, 6) are purged -> 5 train rows
        assert len(organiser.multi_asset_train) == 5
        assert len(organiser.multi_asset_test) == 3

        df_all = organiser.to_tsfeatures_format(value_col="feature1", subset="all")
        assert list(df_all.columns) == ["unique_id", "ds", "y"]
        assert len(df_all) == 10

        df_train = organiser.to_tsfeatures_format(value_col="feature1", subset="train")
        assert len(df_train) == 5

        df_test = organiser.to_tsfeatures_format(value_col="feature1", subset="test")
        assert len(df_test) == 3

        with pytest.raises(ValueError):
            organiser.to_tsfeatures_format(value_col="feature1", subset="invalid")
        with pytest.raises(KeyError):
            organiser.to_tsfeatures_format(value_col="nonexistent", subset="all")


class TestAssetOrganiserTrainingPropertyBased:
    @settings(max_examples=15, deadline=None)
    @given(panel=multi_asset_panel(min_bars=40, max_bars=70))
    def test_classifierengine_payload_contract_property(self, panel):
        panel_copy = panel.copy()
        rng = np.random.default_rng(42)
        panel_copy["target"] = rng.integers(0, 2, size=len(panel_copy))
        panel_copy["weight"] = 1.0
        dt_lvl = panel_copy.index.get_level_values("datetime")
        panel_copy["t1"] = dt_lvl + pd.Timedelta(days=2)

        dates = dt_lvl.unique().sort_values()
        cutoff_date = dates[len(dates) // 2]

        org = AssetOrganiser(
            multi_asset=panel_copy,
            cutoff_date=cutoff_date,
            target_features=["target"],
            weight_col="weight",
        )
        features = ["Open", "High", "Low", "Close", "Volume", "weight", "t1", "target"]
        split = org.get_classifierengine_payload(features=features)

        assert isinstance(split, TrainTestSplit)
        assert "weight" not in split.train.feature_names
        assert "t1" not in split.train.feature_names
        assert "target" not in split.train.feature_names
        assert len(split.train.X) == len(split.train.y)
        assert len(split.test.X) == len(split.test.y)
        assert (split.train.t1 < split.cutoff_date).all()


@pytest.mark.offline
class TestAssetOrganiserBlockingFixes:
    def test_resolve_label_schema_respects_custom_target_col_with_triple_barrier(self):
        from pyquantflow.core import LabelSchema
        from pyquantflow.data.labels import TripleBarrierLabelFactory

        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        df = pd.DataFrame(
            {
                "f1": np.linspace(1.0, 2.0, 10),
                "label": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
                "meta_label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                "t1": dates + pd.Timedelta(days=1),
                "weight": np.ones(10),
            },
            index=midx,
        )
        org = AssetOrganiser(
            multi_asset=df,
            cutoff_date=dates[6],
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(),
        )
        meta_split = org.get_classifierengine_payload(
            features=["f1"], target_col="meta_label"
        )
        assert meta_split.train.label_schema is LabelSchema.BINARY

        primary_split = org.get_classifierengine_payload(
            features=["f1"], target_col="label"
        )
        assert primary_split.train.label_schema is LabelSchema.ORDINAL_TERNARY

    def test_unsorted_multi_asset_sorted_in_prepare_and_continuous_labels(self):
        from pyquantflow.data.labels import TripleBarrierLabelFactory

        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        rng = np.random.default_rng(11)
        df = pd.DataFrame(
            {
                "Close": 100.0 + np.cumsum(rng.normal(0.0, 0.5, len(midx))),
                "High": 101.0 + np.cumsum(rng.normal(0.0, 0.5, len(midx))),
                "Low": 99.0 + np.cumsum(rng.normal(0.0, 0.5, len(midx))),
            },
            index=midx,
        )
        # Shuffle chronologically
        shuffled = df.iloc[rng.permutation(len(df))]
        org = AssetOrganiser(
            multi_asset=shuffled,
            cutoff_date=dates[12],
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=3),
        )
        assert org.multi_asset is not None
        assert org.multi_asset.index.is_monotonic_increasing
        org.apply_continuous_labels(price_col="Close")
        t0 = org.multi_asset.index.get_level_values("datetime")
        assert (org.multi_asset["t1"] >= t0).all()

    def test_custom_t1_col_purges_train_across_split_oof_and_payload(self):
        from sklearn.linear_model import LogisticRegression
        from pyquantflow.model.cross_validation import PurgedKFoldCV

        dates = pd.date_range("2023-01-01", periods=16, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        # Set custom_t1 so the last 2 training bars leak past cutoff_date
        cutoff = dates[10]
        custom_t1 = dates + pd.Timedelta(days=1)
        custom_t1_arr = custom_t1.to_numpy().copy()
        custom_t1_arr[8] = dates[11].to_datetime64()
        custom_t1_arr[9] = dates[12].to_datetime64()

        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {
                "f1": rng.normal(size=len(midx)),
                "f2": rng.normal(size=len(midx)),
                "target": [0, 1] * 8,
                "custom_t1": pd.DatetimeIndex(custom_t1_arr, tz="UTC"),
                "weight": np.ones(len(midx)),
            },
            index=midx,
        )
        org = AssetOrganiser(
            multi_asset=df,
            cutoff_date=cutoff,
            target_features=["target"],
            weight_col="weight",
        )
        org.add_model_predictions(
            model=LogisticRegression(),
            features=["f1", "f2"],
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            t1_col="custom_t1",
        )
        split = org.get_classifierengine_payload(
            features=["f1", "f2"], t1_col="custom_t1"
        )
        assert (split.train.t1 < split.cutoff_date).all()
        assert len(split.train) == 8
