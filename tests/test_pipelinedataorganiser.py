"""Offline deprecation and delegation tests for ``PipelineDataOrganiser``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pyquantflow.core import LabelSchema, TrainTestSplit
from pyquantflow.data import AssetOrganiser
from pyquantflow.data.pipelinedataorganiser import PipelineDataOrganiser

pytestmark = pytest.mark.offline


def _synthetic_data_map() -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=30, tz="UTC")
    data_map = {}
    for ticker in ("AAA", "BBB"):
        df = pd.DataFrame(
            {
                "Close": 100.0 + np.cumsum(rng.normal(0.0, 1.0, 30)),
                "feature1": rng.normal(0.0, 1.0, 30),
                "feature2": rng.normal(0.0, 1.0, 30),
                "target": rng.integers(0, 2, 30),
                "weight": rng.uniform(0.5, 1.5, 30),
            },
            index=dates,
        )
        df.index.name = "datetime"
        data_map[ticker] = df
    return data_map, dates[20]


class TestPipelineDataOrganiserDeprecation:
    def test_asset_organiser_exported_from_data_package(self):
        from pyquantflow.data.assetorganiser import AssetOrganiser as DirectAO

        assert AssetOrganiser is DirectAO

    def test_instantiation_emits_deprecation_warning(self):
        data_map, cutoff = _synthetic_data_map()
        with pytest.warns(DeprecationWarning, match="AssetOrganiser"):
            pdo = PipelineDataOrganiser(
                data_map=data_map,
                cutoff_date=cutoff,
                target_features=["target"],
                weight_col="weight",
            )
        assert isinstance(pdo, PipelineDataOrganiser)

    def test_delegation_returns_validated_train_test_split(self):
        data_map, cutoff = _synthetic_data_map()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pdo = PipelineDataOrganiser(
                data_map=data_map,
                cutoff_date=cutoff,
                target_features=["target"],
                weight_col="weight",
            )
        pdo.prepare_multi_asset_frame()
        split = pdo.get_classifierengine_payload(features=["feature1", "feature2"])

        assert isinstance(split, TrainTestSplit)
        assert split.train.label_schema == LabelSchema.BINARY
        assert set(split.train.feature_names) == {"feature1", "feature2"}
        assert split.train.sample_weight is not None

        filtered = pdo.get_classifierengine_payload(
            features=["feature1"], tickers=["AAA"]
        )
        assert set(filtered.train.X.index.get_level_values("ticker").unique()) == {
            "AAA"
        }
        assert set(filtered.test.X.index.get_level_values("ticker").unique()) == {"AAA"}

    def test_init_validation_errors(self):
        data_map, cutoff = _synthetic_data_map()
        with pytest.raises(ValueError), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            PipelineDataOrganiser(cutoff_date=cutoff, target_features=["target"])

        with pytest.raises((TypeError, ValueError)), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            PipelineDataOrganiser(data_map=data_map, target_features=["target"])  # type: ignore[call-arg]

        with pytest.raises((TypeError, ValueError)), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            PipelineDataOrganiser(data_map=data_map, cutoff_date=cutoff)  # type: ignore[call-arg]
