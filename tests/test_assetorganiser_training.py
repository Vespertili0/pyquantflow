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

    def test_add_model_predictions_persists_custom_t1_col_after_oof_and_resplits(self):
        from sklearn.linear_model import LogisticRegression

        dates = pd.date_range("2023-01-01", periods=16, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        cutoff = dates[10]
        custom_t1_arr = (dates + pd.Timedelta(days=1)).to_numpy().copy()
        custom_t1_arr[8] = dates[11].to_datetime64()
        custom_t1_arr[9] = dates[12].to_datetime64()

        rng = np.random.default_rng(13)
        close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, len(midx)))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close + 1.0,
                "Low": close - 1.0,
                "Close": close,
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
        assert org.multi_asset_train is not None
        assert len(org.multi_asset_train) == 8
        assert (org.multi_asset_train["custom_t1"] < cutoff).all()
        assert org.multi_asset_train["primary_pred"].notna().all()

        # Updating cutoff_date or calling apply_ichimoku_regime must keep purging by custom_t1
        org.apply_ichimoku_regime(mode="standard", displacement=2)
        assert len(org.multi_asset_train) == 8
        assert (org.multi_asset_train["custom_t1"] < cutoff).all()

        org.cutoff_date = dates[10]
        assert len(org.multi_asset_train) == 8
        assert (org.multi_asset_train["custom_t1"] < cutoff).all()

    @pytest.mark.parametrize("objective", ["uniqueness", "budget"])
    def test_downsample_to_cusum_events_persists_custom_t1_col(self, objective):
        dates = pd.date_range("2023-01-01", periods=40, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        cutoff = dates[28]
        custom_t1_arr = (dates + pd.Timedelta(days=1)).to_numpy().copy()
        for i in range(20, 28):
            custom_t1_arr[i] = dates[30].to_datetime64()

        rng = np.random.default_rng(19)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, len(midx))))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(midx), 1000.0),
                "custom_t1": pd.DatetimeIndex(custom_t1_arr, tz="UTC"),
            },
            index=midx,
        )
        org = AssetOrganiser(
            multi_asset=df,
            cutoff_date=cutoff,
            target_features=["label"],
        )
        org.downsample_to_cusum_events(
            target_events_train=8 if objective == "budget" else None,
            filter_col="Close",
            span=5,
            alpha_min=0.1,
            alpha_max=1.5,
            alpha_step=0.1,
            objective=objective,
            t1_col="custom_t1",
        )
        assert org.multi_asset_train is not None
        assert (org.multi_asset_train["custom_t1"] < cutoff).all()

    def test_apply_ichimoku_regime_uses_continuous_panel_after_labels_and_filter(self):
        from sklearn.dummy import DummyClassifier

        dates = pd.date_range("2023-01-01", periods=140, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        rng = np.random.default_rng(29)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(midx))))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.015,
                "Low": close * 0.985,
                "Close": close,
                "Volume": np.full(len(midx), 1000.0),
                "f1": rng.normal(size=len(midx)),
                "target": [0, 1] * (len(midx) // 2),
            },
            index=midx,
        )
        cutoff = dates[100]

        org_ref = AssetOrganiser(
            multi_asset=df.copy(), cutoff_date=cutoff, target_features=["target"]
        )
        org_ref.apply_ichimoku_regime(mode="strict", displacement=26)
        ref_regime = org_ref.multi_asset["ichimoku_regime"]

        # (a) After apply_continuous_labels() (drops warm-up/tail rows without _is_downsampled)
        org_lbl = AssetOrganiser(
            multi_asset=df.copy(),
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=TripleBarrierLabelFactory(horizon=5, vol_span=15),
        )
        org_lbl.apply_continuous_labels(price_col="Close")
        org_lbl.apply_ichimoku_regime(mode="strict", displacement=26)
        pd.testing.assert_series_equal(
            org_lbl.multi_asset["ichimoku_regime"],
            ref_regime.reindex(org_lbl.multi_asset.index),
        )

        # (b) After add_model_predictions(..., filter_prediction=1)
        df_flt = df.copy()
        df_flt["f1"] = df_flt["target"].astype(float) * 2.0 - 1.0
        org_flt = AssetOrganiser(
            multi_asset=df_flt,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        org_flt.add_model_predictions(
            model=DummyClassifier(strategy="constant", constant=1),
            features=["f1"],
            filter_prediction=1,
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            t1_col=None,
        )
        assert org_flt._is_downsampled is True
        org_flt.apply_ichimoku_regime(mode="strict", displacement=26)
        pd.testing.assert_series_equal(
            org_flt.multi_asset["ichimoku_regime"],
            ref_regime.reindex(org_flt.multi_asset.index),
        )

        # Ensure sparse rows filtered by add_model_predictions also match continuous reference
        from sklearn.tree import DecisionTreeClassifier

        org_sparse = AssetOrganiser(
            multi_asset=df_flt,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        org_sparse.add_model_predictions(
            model=DecisionTreeClassifier(max_depth=2, random_state=42),
            features=["f1"],
            filter_prediction=1,
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            t1_col=None,
        )
        assert org_sparse._is_downsampled is True
        assert 0 < len(org_sparse.multi_asset) < len(df_flt)
        org_sparse.apply_ichimoku_regime(mode="strict", displacement=26)
        pd.testing.assert_series_equal(
            org_sparse.multi_asset["ichimoku_regime"],
            ref_regime.reindex(org_sparse.multi_asset.index),
        )

    def test_apply_continuous_labels_rejects_downsampled_panel(self):
        from sklearn.dummy import DummyClassifier

        dates = pd.date_range("2023-01-01", periods=50, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["datetime", "ticker"]
        )
        rng = np.random.default_rng(31)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, len(midx))))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(midx), 1000.0),
                "f1": rng.normal(size=len(midx)),
                "target": [0, 1] * 25,
            },
            index=midx,
        )
        cutoff = dates[35]
        factory = TripleBarrierLabelFactory(horizon=3, vol_span=5)

        org_ev = AssetOrganiser(
            multi_asset=df.copy(),
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=factory,
        )
        org_ev.downsample_to_events(list(dates[::3]))
        with pytest.raises(ValueError, match="downsampled"):
            org_ev.apply_continuous_labels()

        org_cusum = AssetOrganiser(
            multi_asset=df.copy(),
            cutoff_date=cutoff,
            target_features=["label"],
            label_factory=factory,
        )
        org_cusum.downsample_to_cusum_events(
            target_events_train=10, filter_col="Close", span=5, alpha_min=0.1
        )
        with pytest.raises(ValueError, match="downsampled"):
            org_cusum.apply_continuous_labels()

        org_flt = AssetOrganiser(
            multi_asset=df.copy(),
            cutoff_date=cutoff,
            target_features=["target"],
            label_factory=factory,
        )
        org_flt.add_model_predictions(
            model=DummyClassifier(strategy="constant", constant=1),
            features=["f1"],
            filter_prediction=1,
            cv=PurgedKFoldCV(n_splits=2, embargo_pct=0.0),
            t1_col=None,
        )
        with pytest.raises(ValueError, match="downsampled"):
            org_flt.apply_continuous_labels()
