"""Deprecated thin wrapper around ``AssetOrganiser`` retained for backwards compatibility."""

from __future__ import annotations

import warnings

import pandas as pd

from pyquantflow.core import LabelSchema, TrainTestSplit

from .assetorganiser import AssetOrganiser
from .labels import BaseLabelFactory


class PipelineDataOrganiser:
    """
    Deprecated thin wrapper around [`AssetOrganiser`][pyquantflow.data.assetorganiser.AssetOrganiser].

    Warnings
    --------
    DeprecationWarning
        ``PipelineDataOrganiser`` is deprecated and will be removed in a future
        release. Use [`AssetOrganiser`][pyquantflow.data.assetorganiser.AssetOrganiser]
        directly.

    Parameters
    ----------
    data_map : dict[str, pd.DataFrame] or None, default None
        Mapping from ticker symbol to OHLCV DataFrame.
    cutoff_date : str or pd.Timestamp or None, default None
        Chronological train/test split boundary.
    target_features : list[str] or None, default None
        Target column names managed by the organiser.
    weight_col : str or None, default None
        Optional sample-weight column name (defaults to ``"weight"``).
    multi_asset : pd.DataFrame or None, default None
        Pre-assembled multi-asset panel DataFrame (mutually exclusive with
        ``data_map``).
    label_factory : BaseLabelFactory or None, default None
        Label and sample-weight factory used during pipeline execution.
    """

    def __init__(
        self,
        data_map: dict[str, pd.DataFrame] | None = None,
        cutoff_date: str | pd.Timestamp | None = None,
        target_features: list[str] | None = None,
        weight_col: str | None = None,
        multi_asset: pd.DataFrame | None = None,
        label_factory: BaseLabelFactory | None = None,
    ) -> None:
        warnings.warn(
            "PipelineDataOrganiser is deprecated and will be removed in a future "
            "release. Use AssetOrganiser directly instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._organiser = AssetOrganiser(
            data_map=data_map,
            cutoff_date=cutoff_date,
            target_features=target_features,
            weight_col=weight_col,
            multi_asset=multi_asset,
            label_factory=label_factory,
        )

    @property
    def multi_asset(self) -> pd.DataFrame | None:
        """The full multi-asset panel DataFrame (read-only)."""
        return self._organiser.multi_asset

    @property
    def multi_asset_train(self) -> pd.DataFrame | None:
        """Training partition of the multi-asset panel (read-only)."""
        return self._organiser.multi_asset_train

    @property
    def multi_asset_test(self) -> pd.DataFrame | None:
        """Test partition of the multi-asset panel (read-only)."""
        return self._organiser.multi_asset_test

    @property
    def weight_col(self) -> str:
        """The sample-weight column name (read-only)."""
        return self._organiser.weight_col

    @property
    def target_features(self) -> list[str]:
        """The target column names (read-only)."""
        return self._organiser.target_features

    def prepare_multi_asset_frame(self) -> None:
        """Delegate to ``AssetOrganiser.prepare_multi_asset_frame``."""
        self._organiser.prepare_multi_asset_frame()

    def downsample_to_events(
        self,
        events: pd.DatetimeIndex | list | set | dict[str, pd.DatetimeIndex],
    ) -> None:
        """Delegate to ``AssetOrganiser.downsample_to_events``."""
        self._organiser.downsample_to_events(events)

    def downsample_to_cusum_events(
        self,
        target_events_train: int | dict[str, int] | None = None,
        filter_col: str = "Close",
        vol_col: str | None = None,
        span: int = 100,
        alpha_min: float = 0.5,
        alpha_max: float = 3.0,
        alpha_step: float = 0.1,
        objective: str = "budget",
        t1_col: str | None = None,
        difference: bool | None = None,
    ) -> dict[str, float]:
        """Delegate to ``AssetOrganiser.downsample_to_cusum_events``."""
        return self._organiser.downsample_to_cusum_events(
            target_events_train=target_events_train,
            filter_col=filter_col,
            vol_col=vol_col,
            span=span,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            alpha_step=alpha_step,
            objective=objective,
            t1_col=t1_col,
            difference=difference,
        )

    def apply_continuous_labels(self, price_col: str = "Close") -> None:
        """Delegate to ``AssetOrganiser.apply_continuous_labels``."""
        self._organiser.apply_continuous_labels(price_col=price_col)

    def apply_sample_weights(self, price_col: str = "Close") -> None:
        """Delegate to ``AssetOrganiser.apply_sample_weights``."""
        self._organiser.apply_sample_weights(price_col=price_col)

    def build_learning_pipeline(
        self,
        target_events_train: int | dict[str, int] | None = None,
        filter_col: str = "Close",
        price_col: str = "Close",
        vol_col: str | None = None,
        span: int = 100,
        alpha_min: float = 0.5,
        alpha_max: float = 3.0,
        alpha_step: float = 0.1,
        objective: str = "budget",
        t1_col: str | None = None,
        difference: bool | None = None,
    ) -> dict[str, float]:
        """Delegate to ``AssetOrganiser.build_learning_pipeline``."""
        return self._organiser.build_learning_pipeline(
            target_events_train=target_events_train,
            filter_col=filter_col,
            price_col=price_col,
            vol_col=vol_col,
            span=span,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            alpha_step=alpha_step,
            objective=objective,
            t1_col=t1_col,
            difference=difference,
        )

    def get_classifierengine_payload(
        self,
        features: list[str],
        tickers: list[str] | None = None,
        *,
        label_schema: LabelSchema | str | None = None,
        target_col: str | None = None,
        t1_col: str | None = "t1",
    ) -> TrainTestSplit:
        """Delegate to ``AssetOrganiser.get_classifierengine_payload``."""
        return self._organiser.get_classifierengine_payload(
            features=features,
            tickers=tickers,
            label_schema=label_schema,
            target_col=target_col,
            t1_col=t1_col,
        )
