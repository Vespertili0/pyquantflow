"""
Asset Organiser Module

This module provides the AssetOrganiser class for preparing, aligning, and transforming
multi-asset panel data suitable for quantitative machine learning pipelines. It orchestrates
continuous labelling, dynamic CUSUM down-sampling, feature generation (such as Ichimoku regimes),
purged out-of-fold primary model predictions, and sample weight calculation while strictly
preventing sequential data hazards.
"""

from __future__ import annotations

import inspect
import warnings
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.validation import check_is_fitted

from pyquantflow.core import (
    RESERVED_METADATA_COLUMNS,
    LabelSchema,
    QuantDataset,
    TrainTestSplit,
    normalise_utc_index,
    normalise_utc_timestamp,
    normalise_utc_timestamps,
    slice_purged_train,
)

from .features.indicator import ICHIMOKU
from .labels import (
    BaseLabelFactory,
    TripleBarrierLabelFactory,
    calibrate_cusum_alpha,
    get_cusum_events,
)
from .utils import (
    align_and_ffill_multiasset,
    pipe_indicator,
    restructure_map_2_multiasset_df,
)

_PRICE_COLUMN_NAMES = frozenset({"close", "open", "high", "low", "adj close", "price"})


class PipelineStage(StrEnum):
    """Explicit lifecycle stage of an ``AssetOrganiser`` panel."""

    UNPREPARED = "unprepared"
    PREPARED = "prepared"
    LABELLED = "labelled"
    DOWNSAMPLED = "downsampled"
    WEIGHTED = "weighted"


class PanelBuilder:
    """Constructs, normalises, updates, and splits multi-asset DataFrames."""

    def __init__(self, cutoff_date: str | pd.Timestamp) -> None:
        self.cutoff_date = cutoff_date

    def split_train_test(
        self,
        multi_asset: pd.DataFrame | None,
        t1_col: str | None = "t1",
    ) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        """
        Chronologically split ``multi_asset`` at ``cutoff_date`` while purging
        any training observations whose ``t1`` horizon extends to or past the cutoff.
        """
        if multi_asset is None:
            return None, None
        resolved_t1 = (
            t1_col if (t1_col is not None and t1_col in multi_asset.columns) else None
        )
        return slice_purged_train(
            multi_asset,
            cutoff_date=self.cutoff_date,
            t1_col=resolved_t1,
            na_t1_policy="drop",
        )

    def prepare(
        self,
        data_map: dict[str, pd.DataFrame] | None,
        multi_asset: pd.DataFrame | None,
    ) -> pd.DataFrame | None:
        """
        Convert ``data_map`` into a UTC-normalised aligned MultiIndex DataFrame,
        or normalise an already-provided ``multi_asset`` DataFrame to UTC.
        """
        if data_map is not None:
            return align_and_ffill_multiasset(restructure_map_2_multiasset_df(data_map))
        if multi_asset is not None:
            if (
                isinstance(multi_asset.index, pd.MultiIndex)
                and "datetime" in multi_asset.index.names
            ) or isinstance(multi_asset.index, pd.DatetimeIndex):
                return normalise_utc_index(multi_asset).sort_index()
            return multi_asset.copy()
        return None

    def update(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Overwrite the internal multi_asset panel dataset with engineered features.
        """
        if df.index.names != ["datetime", "ticker"]:
            raise ValueError(
                "DataFrame index must match MultiIndex format ['datetime', 'ticker']."
            )
        return normalise_utc_index(df)

    def replace_features(
        self,
        multi_asset: pd.DataFrame | None,
        transformed_df: pd.DataFrame,
        original_features: list[str],
    ) -> pd.DataFrame:
        """
        Replace original features in ``multi_asset`` with transformed features,
        drop pruned features, and align to ``transformed_df.index``.
        """
        if transformed_df.index.names != ["datetime", "ticker"]:
            raise ValueError(
                "DataFrame index must match MultiIndex format ['datetime', 'ticker']."
            )
        if multi_asset is None:
            raise ValueError("multi_asset is not initialised.")

        multi_utc = normalise_utc_index(multi_asset)
        trans_utc = normalise_utc_index(transformed_df)

        multi_asset_new = multi_utc.loc[trans_utc.index].copy()

        surviving_features = [f for f in original_features if f in trans_utc.columns]
        failed_features = [f for f in original_features if f not in trans_utc.columns]

        for feat in surviving_features:
            multi_asset_new[feat] = trans_utc[feat]

        multi_asset_new = multi_asset_new.drop(columns=failed_features, errors="ignore")
        return multi_asset_new

    def to_tsfeatures_format(
        self,
        multi_asset: pd.DataFrame | None,
        multi_asset_train: pd.DataFrame | None,
        multi_asset_test: pd.DataFrame | None,
        value_col: str,
        subset: str = "all",
    ) -> pd.DataFrame:
        """
        Transform the multi-asset DataFrame into the format required by Nixtla's ``tsfeatures``.
        """
        if subset == "all":
            df = multi_asset
        elif subset == "train":
            df = multi_asset_train
        elif subset == "test":
            df = multi_asset_test
        else:
            raise ValueError(
                f"Unknown subset: {subset}. Must be 'all', 'train', or 'test'."
            )

        if df is None:
            raise ValueError("No multi-asset DataFrame available to transform.")

        if value_col not in df.columns:
            raise KeyError(f"Column '{value_col}' not found in the DataFrame.")

        df_reset = df.reset_index()
        df_ts = df_reset.rename(
            columns={
                "ticker": "unique_id",
                "datetime": "ds",
                value_col: "y",
            }
        )
        return df_ts[["unique_id", "ds", "y"]].copy()


class EventFilter:
    """Handles event-based filtering and causal CUSUM calibration."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def _prepare_signal(
        series: pd.Series,
        col_name: str,
        difference: bool | None = None,
    ) -> pd.Series:
        """
        Deterministically return either simple percentage returns or raw values
        without data-dependent monotonicity heuristics.
        """
        should_diff = (
            difference
            if difference is not None
            else (col_name.lower() in _PRICE_COLUMN_NAMES)
        )
        if should_diff:
            return series.pct_change()
        return series

    def filter_to_events(
        self,
        multi_asset: pd.DataFrame,
        events: pd.DatetimeIndex | list | set | dict[str, pd.DatetimeIndex],
    ) -> pd.DataFrame:
        """
        Down-sample the multi-asset DataFrame to retain only rows matching the
        specified UTC-normalised event timestamps for each ticker.
        """
        if multi_asset is None:
            raise ValueError("multi_asset is not initialised.")

        datetimes_utc = normalise_utc_index(
            multi_asset.index.get_level_values("datetime")
        )

        if isinstance(events, (pd.DatetimeIndex, list, set)):
            event_set = {normalise_utc_timestamp(dt) for dt in events}
            mask = [dt in event_set for dt in datetimes_utc]
        elif isinstance(events, dict):
            event_sets = {
                tk: {normalise_utc_timestamp(dt) for dt in idx}
                for tk, idx in events.items()
            }
            tickers = multi_asset.index.get_level_values("ticker")
            mask = [
                dt in event_sets[tk] if tk in event_sets else False
                for dt, tk in zip(datetimes_utc, tickers, strict=True)
            ]
        else:
            raise TypeError(
                "events must be a DatetimeIndex, list, set, or dict of ticker to DatetimeIndex."
            )

        return multi_asset[mask].copy()

    def cusum_filter(
        self,
        multi_asset: pd.DataFrame,
        multi_asset_train: pd.DataFrame,
        target_events_train: int | dict[str, int] | None,
        filter_col: str,
        vol_col: str | None = None,
        span: int = 100,
        alpha_min: float = 0.5,
        alpha_max: float = 3.0,
        alpha_step: float = 0.1,
        objective: str = "budget",
        t1_col: str | None = None,
        difference: bool | None = None,
    ) -> tuple[pd.DataFrame, dict[str, pd.DatetimeIndex], dict[str, float]]:
        """
        Calibrate optimal alpha scalars strictly on the purged training set and
        down-sample the multi-asset DataFrame using causal dynamic thresholds.
        """
        if multi_asset is None:
            raise ValueError("multi_asset is not initialised.")

        if multi_asset_train is None:
            raise ValueError(
                "Training data is not prepared. Call prepare_multi_asset_frame() first."
            )

        if filter_col not in multi_asset.columns:
            raise KeyError(
                f"Filter column '{filter_col}' not found in multi_asset DataFrame."
            )

        if vol_col is not None:
            if vol_col not in multi_asset_train.columns:
                raise KeyError(
                    f"Volatility column '{vol_col}' not found in training DataFrame."
                )
            if vol_col not in multi_asset.columns:
                raise KeyError(
                    f"Volatility column '{vol_col}' not found in multi_asset DataFrame."
                )

        if objective == "uniqueness" and t1_col is None:
            raise ValueError(
                "objective='uniqueness' requires a valid t1_col, but t1_col=None was "
                "provided. Ensure apply_continuous_labels() has been called so that a "
                "t1 barrier column exists in the DataFrame, then pass its name via "
                "the t1_col argument."
            )

        tickers = multi_asset.index.get_level_values("ticker").unique()
        train_tickers = set(multi_asset_train.index.get_level_values("ticker").unique())
        calibrated_alphas: dict[str, float] = {}

        for tk in tickers:
            if target_events_train is None:
                target: int | None = None
            elif isinstance(target_events_train, dict):
                if tk not in target_events_train:
                    raise KeyError(f"Ticker '{tk}' not found in target_events_train.")
                target = int(target_events_train[tk])
            else:
                target = int(target_events_train)

            if tk not in train_tickers:
                calibrated_alphas[tk] = alpha_min
                continue

            ticker_train_df = multi_asset_train.xs(tk, level="ticker")
            if not ticker_train_df.index.is_monotonic_increasing:
                ticker_train_df = ticker_train_df.sort_index()
            ticker_train_series = self._prepare_signal(
                ticker_train_df[filter_col], filter_col, difference=difference
            )

            ticker_train_vol = None
            if vol_col is not None:
                if vol_col not in ticker_train_df.columns:
                    raise KeyError(
                        f"Volatility column '{vol_col}' not found in training data for ticker '{tk}'."
                    )
                ticker_train_vol = ticker_train_df[vol_col]

            ticker_train_t1 = None
            if objective == "uniqueness" and t1_col is not None:
                if t1_col not in ticker_train_df.columns:
                    raise KeyError(
                        f"Column '{t1_col}' (t1_col) not found in the training data "
                        f"for ticker '{tk}'. Available columns: "
                        f"{list(ticker_train_df.columns)}."
                    )
                ticker_train_t1 = ticker_train_df[t1_col]

            alpha = calibrate_cusum_alpha(
                series=ticker_train_series,
                target_events=target,
                volatility=ticker_train_vol,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
                alpha_step=alpha_step,
                span=span,
                objective=objective,
                t1=ticker_train_t1,
            )
            calibrated_alphas[tk] = alpha

        events_map: dict[str, pd.DatetimeIndex] = {}
        for tk in tickers:
            alpha = calibrated_alphas[tk]
            ticker_all_df = multi_asset.xs(tk, level="ticker")
            if not ticker_all_df.index.is_monotonic_increasing:
                ticker_all_df = ticker_all_df.sort_index()
            series_all = self._prepare_signal(
                ticker_all_df[filter_col], filter_col, difference=difference
            )

            if vol_col is not None:
                if vol_col not in ticker_all_df.columns:
                    raise KeyError(
                        f"Volatility column '{vol_col}' not found for ticker '{tk}'."
                    )
                vol_all = ticker_all_df[vol_col]
            else:
                vol_all = series_all.ewm(span=span).std()

            threshold_all = alpha * vol_all
            events_map[tk] = get_cusum_events(series_all, threshold_all)

        filtered_multi_asset = self.filter_to_events(multi_asset, events_map)
        return filtered_multi_asset, events_map, calibrated_alphas


class LabelPipeline:
    """Orchestrates labelling, weighting, Ichimoku regimes, OOF predictions, and payloads."""

    def __init__(
        self,
        label_factory: BaseLabelFactory | None,
        weight_col: str,
        target_features: list[str],
        data_map: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        self.label_factory = label_factory
        self.weight_col = weight_col
        self.target_features = target_features
        self.data_map = data_map

    def apply_continuous_labels(
        self, multi_asset: pd.DataFrame | None, price_col: str = "Close"
    ) -> pd.DataFrame:
        """Apply ``label_factory.generate_labels`` independently per ticker and join results."""
        if multi_asset is None:
            raise ValueError("multi_asset is not initialised.")
        if self.label_factory is None:
            raise ValueError("No label_factory provided.")

        multi_utc = normalise_utc_index(multi_asset)
        tickers = multi_utc.index.get_level_values("ticker").unique()
        all_labels: list[pd.DataFrame] = []

        for tk in tickers:
            ticker_df = multi_utc.xs(tk, level="ticker")
            if not ticker_df.index.is_monotonic_increasing:
                ticker_df = ticker_df.sort_index()
            labels_df = self.label_factory.generate_labels(
                ticker_df, price_col=price_col
            ).copy()
            labels_df.index = normalise_utc_index(labels_df.index)
            labels_df.index.name = "datetime"
            if "t1" in labels_df.columns:
                labels_df["t1"] = normalise_utc_timestamps(labels_df["t1"])
            labels_df["ticker"] = tk
            labels_df = labels_df.reset_index().set_index(["datetime", "ticker"])
            all_labels.append(labels_df)

        if not all_labels:
            return multi_utc

        labels_concat = normalise_utc_index(pd.concat(all_labels))
        drop_cols = [c for c in labels_concat.columns if c in multi_utc.columns]
        if drop_cols:
            multi_utc = multi_utc.drop(columns=drop_cols)

        multi_utc = multi_utc.join(labels_concat, how="left")
        multi_utc = multi_utc.dropna(subset=list(labels_concat.columns))
        return multi_utc

    def _call_generate_weights(
        self,
        t1: pd.Series,
        returns: pd.Series | None,
        bar_index: pd.Index | None,
    ) -> pd.Series:
        """Invoke ``label_factory.generate_weights`` using explicit signature inspection."""
        assert self.label_factory is not None
        params = inspect.signature(self.label_factory.generate_weights).parameters
        supports_bar_index = "bar_index" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if supports_bar_index:
            return self.label_factory.generate_weights(t1, returns, bar_index=bar_index)

        warnings.warn(
            f"{type(self.label_factory).__name__}.generate_weights() does not accept "
            "'bar_index'; 2-argument generate_weights(t1, returns) is deprecated and "
            "will be removed in a future release.",
            DeprecationWarning,
            stacklevel=3,
        )
        return self.label_factory.generate_weights(t1, returns)

    @staticmethod
    def _compute_forward_returns(
        ticker_df: pd.DataFrame,
        tk: str,
        t1_series: pd.Series,
        price_col: str,
        continuous_prices: dict[str, pd.Series] | None,
        data_map: dict[str, pd.DataFrame] | None,
    ) -> pd.Series:
        """
        Compute causal forward ``[t0, t1]`` returns without full-series median
        leakage, ``iloc[0]`` overwrites, or silent backward ``pct_change()``.
        """
        if "tbl_return" in ticker_df.columns:
            return ticker_df["tbl_return"].astype(np.float64).fillna(0.0)

        full_prices: pd.Series | None = None
        if continuous_prices is not None and tk in continuous_prices:
            full_prices = normalise_utc_index(continuous_prices[tk])
        elif (
            data_map is not None
            and tk in data_map
            and price_col in data_map[tk].columns
        ):
            full_prices = normalise_utc_index(data_map[tk][price_col])
        elif price_col in ticker_df.columns:
            full_prices = normalise_utc_index(ticker_df[price_col])
        else:
            raise KeyError(
                f"Price column '{price_col}' not found for ticker '{tk}' to compute forward [t0, t1] returns."
            )

        p_t0 = full_prices.reindex(t1_series.index)
        t1_idx = pd.DatetimeIndex(normalise_utc_timestamps(t1_series))
        p_t1 = full_prices.reindex(t1_idx)
        p0 = p_t0.to_numpy(dtype=np.float64)
        p1 = p_t1.to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd = np.where(
                (p0 != 0.0) & np.isfinite(p0) & np.isfinite(p1),
                (p1 / p0) - 1.0,
                0.0,
            )
        return pd.Series(fwd, index=t1_series.index, dtype=np.float64)

    def apply_sample_weights(
        self,
        multi_asset: pd.DataFrame | None,
        price_col: str = "Close",
        cutoff_date: str | pd.Timestamp | None = None,
        data_map: dict[str, pd.DataFrame] | None = None,
        continuous_prices: dict[str, pd.Series] | None = None,
        bar_indices: dict[str, pd.Index] | None = None,
    ) -> pd.DataFrame:
        """Compute half-open ``(t0, t1]`` sample uniqueness weights per ticker and join them."""
        if multi_asset is None:
            raise ValueError("Multi-asset DataFrame not initialised.")
        if self.label_factory is None:
            raise ValueError("No label_factory provided.")
        if "t1" not in multi_asset.columns:
            raise KeyError(
                "The column 't1' is missing. Please run apply_continuous_labels() first."
            )

        multi_utc = normalise_utc_index(multi_asset)
        multi_utc["t1"] = normalise_utc_timestamps(multi_utc["t1"])
        d_map = data_map if data_map is not None else getattr(self, "data_map", None)

        tickers = multi_utc.index.get_level_values("ticker").unique()
        cutoff_ts = (
            normalise_utc_timestamp(cutoff_date) if cutoff_date is not None else None
        )

        if cutoff_ts is not None:
            dt_vals = normalise_utc_index(multi_utc.index.get_level_values("datetime"))
            t1_all = multi_utc["t1"]
            global_purged_mask = (
                (dt_vals < cutoff_ts) & t1_all.notna() & (t1_all < cutoff_ts)
            )
            if not global_purged_mask.any():
                raise ValueError(
                    f"Purged training mask is empty for cutoff_date={cutoff_ts.isoformat()} "
                    "(no rows satisfy dt < cutoff and t1 < cutoff)."
                )

        all_weight_frames: list[pd.DataFrame] = []
        train_weight_series_list: list[pd.Series] = []

        for tk in tickers:
            ticker_df = multi_utc.xs(tk, level="ticker")
            t1 = ticker_df["t1"]
            returns = self._compute_forward_returns(
                ticker_df=ticker_df,
                tk=tk,
                t1_series=t1,
                price_col=price_col,
                continuous_prices=continuous_prices,
                data_map=d_map,
            )

            bar_index: pd.Index | None = None
            if bar_indices is not None and tk in bar_indices:
                bar_index = normalise_utc_index(bar_indices[tk])
            elif d_map is not None and tk in d_map:
                bar_index = normalise_utc_index(d_map[tk].index)
            else:
                bar_index = normalise_utc_index(ticker_df.index)

            if cutoff_ts is not None:
                tk_dt = normalise_utc_index(ticker_df.index)
                tk_purged_mask = (tk_dt < cutoff_ts) & t1.notna() & (t1 < cutoff_ts)

                weights = pd.Series(np.nan, index=ticker_df.index, dtype=np.float64)
                if tk_purged_mask.any():
                    train_bars = (
                        bar_index[bar_index < cutoff_ts]
                        if bar_index is not None
                        else None
                    )
                    w_train = self._call_generate_weights(
                        t1.loc[tk_purged_mask],
                        returns.loc[tk_purged_mask],
                        train_bars,
                    )
                    weights.loc[tk_purged_mask] = w_train.reindex(
                        ticker_df.index[tk_purged_mask]
                    ).to_numpy(dtype=np.float64)
                    train_weight_series_list.append(weights.loc[tk_purged_mask])

                non_purged_mask = ~tk_purged_mask
                if non_purged_mask.any():
                    w_full = self._call_generate_weights(t1, returns, bar_index)
                    weights.loc[non_purged_mask] = w_full.reindex(
                        ticker_df.index[non_purged_mask]
                    ).to_numpy(dtype=np.float64)
            else:
                weights = self._call_generate_weights(t1, returns, bar_index)

            weights.name = self.weight_col
            weights_df = weights.to_frame()
            weights_df.index = normalise_utc_index(weights_df.index)
            weights_df.index.name = "datetime"
            weights_df["ticker"] = tk
            weights_df = weights_df.reset_index().set_index(["datetime", "ticker"])
            all_weight_frames.append(weights_df)

        if not all_weight_frames:
            return multi_utc

        weights_concat = normalise_utc_index(pd.concat(all_weight_frames))

        if cutoff_ts is not None:
            ref_weights = pd.concat(train_weight_series_list).dropna()
            if len(ref_weights) == 0:
                raise ValueError(
                    f"Purged training weights are empty for cutoff_date={cutoff_ts.isoformat()}."
                )
        else:
            ref_weights = weights_concat[self.weight_col]

        mean_w = ref_weights.mean()
        if pd.notna(mean_w) and mean_w > 0:
            weights_concat[self.weight_col] = weights_concat[self.weight_col] / mean_w
            ref_scaled = ref_weights / mean_w
        else:
            ref_scaled = ref_weights

        upper_cap = float(ref_scaled.quantile(0.99)) if len(ref_scaled) > 0 else 1.0
        upper_cap = max(upper_cap, 0.01)
        weights_concat[self.weight_col] = weights_concat[self.weight_col].clip(
            lower=0.0, upper=upper_cap
        )

        if self.weight_col in multi_utc.columns:
            multi_utc = multi_utc.drop(columns=[self.weight_col])

        multi_utc = multi_utc.join(weights_concat, how="left")
        multi_utc = multi_utc.dropna(subset=[self.weight_col])
        return multi_utc

    def apply_ichimoku_regime(
        self,
        multi_asset: pd.DataFrame | None,
        mode: str = "standard",
        displacement: int = 26,
        continuous_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute Ichimoku Cloud regimes per ticker and attach ``ichimoku_regime``."""
        if mode not in ("standard", "confirmed", "strict"):
            raise ValueError(
                f"Unsupported mode '{mode}'. Choose from 'standard', 'confirmed', or 'strict'."
            )
        if multi_asset is None:
            raise ValueError("multi_asset is not initialised.")

        _ICHIMOKU_COLS = [
            "tenkan_sen",
            "kijun_sen",
            "span_a",
            "span_b",
            "span_a_shifted",
            "span_b_shifted",
        ]
        _ICHIMOKU_OUTPUT_NAMES = _ICHIMOKU_COLS + [None]

        multi_utc = normalise_utc_index(multi_asset)
        source_utc = (
            normalise_utc_index(continuous_panel)
            if continuous_panel is not None
            else multi_utc
        )
        source_tickers = set(source_utc.index.get_level_values("ticker").unique())
        tickers = multi_utc.index.get_level_values("ticker").unique()
        all_regime: list[pd.DataFrame] = []

        for tk in tickers:
            base_panel = source_utc if tk in source_tickers else multi_utc
            ticker_df = base_panel.xs(tk, level="ticker").copy()
            if not ticker_df.index.is_monotonic_increasing:
                ticker_df = ticker_df.sort_index()

            ticker_df = pipe_indicator(
                ticker_df,
                ICHIMOKU,
                input_map={"high": "High", "low": "Low"},
                output_names=_ICHIMOKU_OUTPUT_NAMES,
                displacement=displacement,
            )

            above_cloud = (ticker_df["Close"] > ticker_df["span_a_shifted"]) & (
                ticker_df["Close"] > ticker_df["span_b_shifted"]
            )
            valid = (
                ticker_df["Close"].notna()
                & ticker_df["span_a_shifted"].notna()
                & ticker_df["span_b_shifted"].notna()
            )

            if mode == "standard":
                regime_mask = above_cloud
            elif mode == "confirmed":
                cloud_positive = ticker_df["span_a"] > ticker_df["span_b"]
                tk_momentum = ticker_df["tenkan_sen"] > ticker_df["kijun_sen"]
                valid = (
                    valid
                    & ticker_df["span_a"].notna()
                    & ticker_df["span_b"].notna()
                    & ticker_df["tenkan_sen"].notna()
                    & ticker_df["kijun_sen"].notna()
                )
                regime_mask = above_cloud & cloud_positive & tk_momentum
            else:
                cloud_positive = ticker_df["span_a"] > ticker_df["span_b"]
                tk_momentum = ticker_df["tenkan_sen"] > ticker_df["kijun_sen"]
                chikou_a = ticker_df["span_a_shifted"].shift(displacement)
                chikou_b = ticker_df["span_b_shifted"].shift(displacement)
                chikou_breakout = (ticker_df["Close"] > chikou_a) & (
                    ticker_df["Close"] > chikou_b
                )
                valid = (
                    valid
                    & ticker_df["span_a"].notna()
                    & ticker_df["span_b"].notna()
                    & ticker_df["tenkan_sen"].notna()
                    & ticker_df["kijun_sen"].notna()
                    & chikou_a.notna()
                    & chikou_b.notna()
                )
                regime_mask = (
                    above_cloud & cloud_positive & tk_momentum & chikou_breakout
                )

            ticker_df["ichimoku_regime"] = np.where(
                valid, regime_mask.astype(np.float64), np.nan
            )
            ticker_df = ticker_df.drop(columns=_ICHIMOKU_COLS, errors="ignore")

            regime_df = ticker_df[["ichimoku_regime"]].copy()
            regime_df.index = normalise_utc_index(regime_df.index)
            regime_df.index.name = "datetime"
            regime_df["ticker"] = tk
            regime_df = regime_df.reset_index().set_index(["datetime", "ticker"])
            all_regime.append(regime_df)

        if not all_regime:
            if "ichimoku_regime" not in multi_utc.columns:
                out = multi_utc.copy()
                out["ichimoku_regime"] = pd.Series(index=out.index, dtype=np.float64)
                return out
            return multi_utc

        regime_concat = normalise_utc_index(pd.concat(all_regime))
        if "ichimoku_regime" in multi_utc.columns:
            multi_utc = multi_utc.drop(columns=["ichimoku_regime"])

        return multi_utc.join(regime_concat, how="left")

    @staticmethod
    def _build_fit_kwargs(
        estimator: BaseEstimator, sample_weight: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        if sample_weight is None:
            return {}
        prefix_parts: list[str] = []
        target: object = estimator
        while hasattr(target, "steps") and target.steps:
            step_name, target = target.steps[-1]
            prefix_parts.append(str(step_name))
        if target is None or not hasattr(target, "fit"):
            return {}
        fit_params = inspect.signature(target.fit).parameters
        if "sample_weight" in fit_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_params.values()
        ):
            key = (
                f"{'__'.join(prefix_parts)}__sample_weight"
                if prefix_parts
                else "sample_weight"
            )
            return {key: sample_weight}
        return {}

    def add_model_predictions(
        self,
        multi_asset: pd.DataFrame | None,
        multi_asset_train: pd.DataFrame | None,
        multi_asset_test: pd.DataFrame | None,
        model: BaseEstimator,
        features: list[str],
        prefix: str = "primary",
        filter_prediction: int | None = None,
        cv: BaseCrossValidator | None = None,
        target_col: str | None = None,
        t1_col: str | None = "t1",
        weight_col: str | None = None,
    ) -> pd.DataFrame:
        """
        Populate purged out-of-fold (OOF) primary predictions, probability entropy,
        and class-named probability columns on ``multi_asset_train``, and full-train
        fitted predictions on ``multi_asset_test``.
        """
        if multi_asset is None:
            raise ValueError("multi_asset is not initialised.")
        if multi_asset_train is None or len(multi_asset_train) == 0:
            raise ValueError("Purged training partition is empty or uninitialised.")
        if cv is None:
            raise ValueError(
                "cv must be provided to generate purged out-of-fold predictions on "
                "training data without in-sample leakage."
            )

        try:
            check_is_fitted(model)
        except NotFittedError:
            pass
        else:
            raise ValueError(
                "Primary estimator must be unfitted when generating purged OOF "
                "predictions; passing an already-fitted estimator leaks training data."
            )

        y_col = target_col or (
            self.target_features[0] if self.target_features else None
        )
        if y_col is None or y_col not in multi_asset_train.columns:
            raise ValueError(
                f"Target column '{y_col}' not found in training DataFrame."
            )

        X_train = multi_asset_train[features]
        y_train = multi_asset_train[y_col]

        t1_train: pd.Series | None = None
        if t1_col is not None:
            if t1_col in multi_asset_train.columns:
                t1_train = normalise_utc_timestamps(multi_asset_train[t1_col])
            elif t1_col != "t1":
                raise KeyError(
                    f"Horizon column '{t1_col}' not found in training DataFrame."
                )

        split_params = inspect.signature(cv.split).parameters
        if t1_train is not None:
            if "t1" not in split_params and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in split_params.values()
            ):
                raise ValueError(
                    "cv.split must accept 't1' for purged OOF predictions when t1 horizons "
                    "are present (use PurgedKFoldCV or CombinatorialPurgedKFold)."
                )
            splits = list(cv.split(X_train, y_train, t1=t1_train))
        else:
            splits = list(cv.split(X_train, y_train))

        if not splits:
            raise ValueError("Cross-validator produced zero splits for OOF bridging.")

        w_col = weight_col if weight_col is not None else self.weight_col
        train_weights = (
            multi_asset_train[w_col].to_numpy(dtype=np.float64)
            if w_col and w_col in multi_asset_train.columns
            else None
        )

        # Fit canonical full-train estimator for test predictions and full classes_
        full_model = clone(model)
        full_fit_kwargs = self._build_fit_kwargs(full_model, train_weights)
        full_model.fit(X_train, y_train, **full_fit_kwargs)
        classes = np.asarray(full_model.classes_)
        n_classes = len(classes)
        class_to_idx = {cls: i for i, cls in enumerate(classes)}

        # Purged OOF loop on training data
        oof_proba_sum = np.zeros((len(X_train), n_classes), dtype=np.float64)
        oof_counts = np.zeros(len(X_train), dtype=np.int64)

        for train_idx, val_idx in splits:
            if len(train_idx) == 0 or len(val_idx) == 0:
                continue
            fold_model = clone(model)
            fold_sw = train_weights[train_idx] if train_weights is not None else None
            fold_fit_kwargs = self._build_fit_kwargs(fold_model, fold_sw)
            fold_model.fit(
                X_train.iloc[train_idx], y_train.iloc[train_idx], **fold_fit_kwargs
            )

            fold_probas = np.asarray(
                fold_model.predict_proba(X_train.iloc[val_idx]), dtype=np.float64
            )
            fold_classes = np.asarray(fold_model.classes_)
            aligned_probas = np.zeros((len(val_idx), n_classes), dtype=np.float64)
            for src_idx, cls in enumerate(fold_classes):
                if cls in class_to_idx:
                    aligned_probas[:, class_to_idx[cls]] = fold_probas[:, src_idx]

            oof_proba_sum[val_idx] += aligned_probas
            oof_counts[val_idx] += 1

        covered = oof_counts > 0
        if not covered.any():
            raise ValueError(
                "Cross-validator test folds covered zero training observations."
            )

        proba_cols = [f"{prefix}_proba{cls}" for cls in classes]
        all_new_cols = [f"{prefix}_pred", f"{prefix}_entropy", *proba_cols]
        pred_frame = pd.DataFrame(
            np.nan, index=multi_asset.index, columns=all_new_cols, dtype=np.float64
        )

        oof_probas = oof_proba_sum[covered] / oof_counts[covered, None]
        oof_preds = classes[np.argmax(oof_probas, axis=1)]
        oof_ent = entropy(oof_probas, axis=1)

        train_covered_idx = multi_asset_train.index[covered]
        pred_frame.loc[train_covered_idx, f"{prefix}_pred"] = oof_preds.astype(
            np.float64
        )
        pred_frame.loc[train_covered_idx, f"{prefix}_entropy"] = oof_ent
        pred_frame.loc[train_covered_idx, proba_cols] = oof_probas

        if multi_asset_test is not None and len(multi_asset_test) > 0:
            X_test = multi_asset_test[features]
            test_probas = np.asarray(full_model.predict_proba(X_test), dtype=np.float64)
            test_preds = np.asarray(full_model.predict(X_test))
            test_ent = entropy(test_probas, axis=1)

            pred_frame.loc[multi_asset_test.index, f"{prefix}_pred"] = (
                test_preds.astype(np.float64)
            )
            pred_frame.loc[multi_asset_test.index, f"{prefix}_entropy"] = test_ent
            pred_frame.loc[multi_asset_test.index, proba_cols] = test_probas

        out = multi_asset.drop(columns=all_new_cols, errors="ignore")
        out = pd.concat([out, pred_frame], axis=1)
        if filter_prediction is not None:
            out = out[out[f"{prefix}_pred"] == filter_prediction].copy()
        return out

    def _resolve_label_schema(
        self,
        y_train: pd.Series,
        y_test: pd.Series,
        label_schema: LabelSchema | str | None,
        target_col: str | None = None,
    ) -> LabelSchema:
        if label_schema is not None:
            return LabelSchema(label_schema)
        if isinstance(self.label_factory, TripleBarrierLabelFactory) and (
            target_col is None or target_col == "label"
        ):
            return LabelSchema.ORDINAL_TERNARY

        combined = pd.concat([y_train, y_test]).dropna()
        observed = set(np.unique(combined.to_numpy(dtype=np.float64)).astype(int))
        if -1 in observed:
            return LabelSchema.SIGNED_TERNARY
        if 2 in observed:
            return LabelSchema.ORDINAL_TERNARY
        return LabelSchema.BINARY

    def get_classifierengine_payload(
        self,
        multi_asset_train: pd.DataFrame | None,
        multi_asset_test: pd.DataFrame | None,
        features: list[str],
        tickers: list[str] | None = None,
        *,
        label_schema: LabelSchema | str | None = None,
        target_col: str | None = None,
        t1_col: str | None = "t1",
        cutoff_date: str | pd.Timestamp | None = None,
    ) -> TrainTestSplit:
        """
        Return a validated ``TrainTestSplit`` of ``QuantDataset`` instances with
        1D ``y``, UTC ``t1``, optional ``sample_weight``, and strictly pure ``X``.
        """
        if multi_asset_train is None or multi_asset_test is None:
            raise ValueError("Training and test sets are not initialised.")

        if target_col is not None:
            y_col = target_col
        elif len(self.target_features) == 1:
            y_col = self.target_features[0]
        elif len(self.target_features) > 1:
            raise ValueError(
                "Multiple target_features configured; specify 'target_col' explicitly "
                "to construct a 1D QuantDataset target."
            )
        else:
            raise ValueError("No target column configured.")

        excluded: set[str] = (
            set(RESERVED_METADATA_COLUMNS)
            | set(self.target_features)
            | {y_col, "tbl_return", "t1"}
        )
        if self.weight_col:
            excluded.add(self.weight_col)
        if t1_col:
            excluded.add(t1_col)

        clean_features = [f for f in features if f not in excluded]

        train_df = multi_asset_train
        test_df = multi_asset_test
        if tickers is not None:
            train_df = train_df[train_df.index.get_level_values("ticker").isin(tickers)]
            test_df = test_df[test_df.index.get_level_values("ticker").isin(tickers)]

        y_train = train_df[y_col]
        y_test = test_df[y_col]

        if t1_col is not None and t1_col in train_df.columns:
            t1_train: pd.Series | None = train_df[t1_col]
            t1_test: pd.Series | None = (
                test_df[t1_col] if t1_col in test_df.columns else None
            )
        elif t1_col is not None and t1_col != "t1":
            raise KeyError(
                f"Horizon column '{t1_col}' not found in training DataFrame."
            )
        else:
            t1_train = None
            t1_test = None

        w_train = (
            train_df[self.weight_col]
            if self.weight_col and self.weight_col in train_df.columns
            else None
        )
        w_test = (
            test_df[self.weight_col]
            if self.weight_col and self.weight_col in test_df.columns
            else None
        )

        schema = self._resolve_label_schema(
            y_train, y_test, label_schema, target_col=y_col
        )

        train_ds = QuantDataset(
            X=train_df[clean_features],
            y=y_train,
            t1=t1_train,
            sample_weight=w_train,
            label_schema=schema,
        )
        test_ds = QuantDataset(
            X=test_df[clean_features],
            y=y_test,
            t1=t1_test,
            sample_weight=w_test,
            label_schema=schema,
        )
        return TrainTestSplit(train=train_ds, test=test_ds, cutoff_date=cutoff_date)


class AssetOrganiser:
    """
    Organises and prepares multi-asset panel data for quantitative ML pipelines.

    Enforces explicit ``PipelineStage`` lifecycle transitions, UTC index
    normalisation, purged ``t1 < cutoff_date`` slicing, purged out-of-fold
    primary prediction bridging, and typed ``TrainTestSplit`` construction.

    Parameters
    ----------
    data_map : dict[str, pd.DataFrame] or None, default None
        Mapping from ticker symbol to OHLCV DataFrame (mutually exclusive with
        ``multi_asset``).
    cutoff_date : str or pd.Timestamp or None, default None
        Chronological train/test split boundary normalised to UTC.
    target_features : list[str] or None, default None
        Target column names managed across labelling and payload extraction.
    weight_col : str or None, default None
        Sample-weight column name (defaults to ``"weight"``).
    multi_asset : pd.DataFrame or None, default None
        Pre-assembled multi-asset ``MultiIndex(['datetime', 'ticker'])`` panel
        (mutually exclusive with ``data_map``).
    label_factory : BaseLabelFactory or None, default None
        Concrete labelling and sample-weighting factory.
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
        if data_map is None and multi_asset is None:
            raise ValueError("Either 'data_map' or 'multi_asset' must be provided.")
        if data_map is not None and multi_asset is not None:
            raise ValueError("Cannot provide both 'data_map' and 'multi_asset'.")
        if cutoff_date is None:
            raise ValueError("'cutoff_date' is required.")
        if target_features is None:
            raise ValueError("'target_features' is required.")

        self.data_map: dict[str, pd.DataFrame] | None = data_map
        self._cutoff_date: str | pd.Timestamp = cutoff_date
        self._target_features: list[str] = list(target_features)
        self._weight_col: str = weight_col or "weight"
        self._label_factory: BaseLabelFactory | None = label_factory
        self.cusum_events_map: dict[str, pd.DatetimeIndex] | None = None

        self.stage: PipelineStage = PipelineStage.UNPREPARED
        self._is_downsampled: bool = False
        self._t1_col: str | None = "t1"
        self._bar_indices: dict[str, pd.Index] = {}
        self._continuous_prices_panel: pd.DataFrame | None = None

        self._panel = PanelBuilder(cutoff_date=self._cutoff_date)
        self._events = EventFilter()
        self._labels = LabelPipeline(
            label_factory=self._label_factory,
            weight_col=self._weight_col,
            target_features=self._target_features,
            data_map=self.data_map,
        )

        self.multi_asset: pd.DataFrame | None = None
        self.multi_asset_train: pd.DataFrame | None = None
        self.multi_asset_test: pd.DataFrame | None = None

        if multi_asset is not None:
            self.multi_asset = self._panel.prepare(None, multi_asset)
            self._snapshot_continuous_panel(self.multi_asset)
            self._split_train_test()
            self.stage = PipelineStage.PREPARED

    @property
    def cutoff_date(self) -> str | pd.Timestamp:
        """Chronological train/test split boundary."""
        return self._cutoff_date

    @cutoff_date.setter
    def cutoff_date(self, value: str | pd.Timestamp) -> None:
        self._cutoff_date = value
        self._panel.cutoff_date = value
        if self.multi_asset is not None:
            self._split_train_test()

    @property
    def target_features(self) -> list[str]:
        """Target column names managed by the organiser."""
        return list(self._target_features)

    @target_features.setter
    def target_features(self, value: list[str]) -> None:
        self._target_features = list(value)
        self._labels.target_features = list(value)

    @property
    def label_factory(self) -> BaseLabelFactory | None:
        """Active label and sample-weight factory."""
        return self._label_factory

    @label_factory.setter
    def label_factory(self, value: BaseLabelFactory | None) -> None:
        self._label_factory = value
        self._labels.label_factory = value

    @property
    def weight_col(self) -> str:
        """Sample-weight column name."""
        return self._weight_col

    @weight_col.setter
    def weight_col(self, value: str) -> None:
        self._weight_col = value
        self._labels.weight_col = value

    def _snapshot_continuous_panel(self, panel: pd.DataFrame | None) -> None:
        """Record per-ticker continuous bar indices and prices before downsampling."""
        if panel is None:
            return
        if (
            isinstance(panel.index, pd.MultiIndex)
            and "ticker" in panel.index.names
            and "datetime" in panel.index.names
        ):
            self._continuous_prices_panel = panel.copy()
            self._bar_indices = {
                tk: normalise_utc_index(panel.xs(tk, level="ticker").index)
                for tk in panel.index.get_level_values("ticker").unique()
            }

    def _extract_continuous_prices(self, price_col: str) -> dict[str, pd.Series] | None:
        if (
            self._continuous_prices_panel is None
            or price_col not in self._continuous_prices_panel.columns
        ):
            return None
        return {
            tk: self._continuous_prices_panel.xs(tk, level="ticker")[price_col]
            for tk in self._continuous_prices_panel.index.get_level_values(
                "ticker"
            ).unique()
        }

    def _split_train_test(self, t1_col: str | None = None) -> None:
        active_t1_col = self._t1_col if t1_col is None else t1_col
        if (
            t1_col is not None
            and self.multi_asset is not None
            and t1_col in self.multi_asset.columns
        ):
            self._t1_col = t1_col
        self.multi_asset_train, self.multi_asset_test = self._panel.split_train_test(
            self.multi_asset, t1_col=active_t1_col
        )

    def prepare_multi_asset_frame(self) -> None:
        """Assemble, align, UTC-normalise, and chronologically split the panel."""
        if self.data_map is not None:
            self.multi_asset = self._panel.prepare(self.data_map, self.multi_asset)
            self._snapshot_continuous_panel(self.multi_asset)
        elif self.multi_asset is not None:
            self.multi_asset = self._panel.prepare(None, self.multi_asset)
            if not self._bar_indices:
                self._snapshot_continuous_panel(self.multi_asset)
        self._is_downsampled = False
        self._split_train_test()
        self.stage = PipelineStage.PREPARED

    def downsample_to_events(
        self, events: pd.DatetimeIndex | list | set | dict[str, pd.DatetimeIndex]
    ) -> None:
        """
        Down-sample the multi-asset DataFrame to keep only the dates matching
        the specified events for each ticker.
        """
        if self.multi_asset is None:
            self.prepare_multi_asset_frame()
        if not self._bar_indices:
            self._snapshot_continuous_panel(self.multi_asset)
        self.multi_asset = self._events.filter_to_events(self.multi_asset, events)
        self._is_downsampled = True
        self._split_train_test()
        self.stage = PipelineStage.DOWNSAMPLED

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
        """
        Calibrate optimal alpha scalars on the purged training set and down-sample
        the multi-asset DataFrame using causal dynamic thresholds.
        """
        if self.multi_asset is None:
            self.prepare_multi_asset_frame()
        if not self._bar_indices:
            self._snapshot_continuous_panel(self.multi_asset)
        if (
            t1_col is not None
            and self.multi_asset is not None
            and t1_col in self.multi_asset.columns
        ):
            self._split_train_test(t1_col=t1_col)

        filtered_multi_asset, events_map, calibrated_alphas = self._events.cusum_filter(
            self.multi_asset,
            self.multi_asset_train,
            target_events_train,
            filter_col,
            vol_col,
            span,
            alpha_min,
            alpha_max,
            alpha_step,
            objective,
            t1_col,
            difference=difference,
        )
        self.multi_asset = filtered_multi_asset
        self.cusum_events_map = events_map
        self._is_downsampled = True
        self._split_train_test(t1_col=t1_col)
        self.stage = PipelineStage.DOWNSAMPLED
        return calibrated_alphas

    def apply_continuous_labels(self, price_col: str = "Close") -> None:
        """
        Apply ``label_factory`` on the continuous price series and inject
        ``label`` and ``t1`` columns into ``multi_asset``.
        """
        if self._is_downsampled or self.stage is PipelineStage.DOWNSAMPLED:
            raise ValueError(
                "apply_continuous_labels() cannot be called on a downsampled panel; "
                "run continuous labelling before event down-sampling or prediction filtering."
            )
        if self.multi_asset is None:
            self.prepare_multi_asset_frame()
        self.multi_asset = self._labels.apply_continuous_labels(
            self.multi_asset, price_col
        )
        self._split_train_test(
            t1_col=(
                "t1"
                if (self.multi_asset is not None and "t1" in self.multi_asset.columns)
                else None
            )
        )
        self.stage = PipelineStage.LABELLED

    def apply_sample_weights(self, price_col: str = "Close") -> None:
        """
        Calculate concurrency- and forward-return-adjusted sample weights with
        purged training normalisation.
        """
        if self.multi_asset is None:
            self.prepare_multi_asset_frame()
        self.multi_asset = self._labels.apply_sample_weights(
            self.multi_asset,
            price_col,
            cutoff_date=self._cutoff_date,
            data_map=self.data_map,
            continuous_prices=self._extract_continuous_prices(price_col),
            bar_indices=self._bar_indices or None,
        )
        self._split_train_test()
        self.stage = PipelineStage.WEIGHTED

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
        """
        Orchestrate continuous labelling, purged CUSUM down-sampling, and sample
        weighting while preventing sequential data hazards.
        """
        self.apply_continuous_labels(price_col=price_col)
        resolved_t1_col = (
            "t1" if (objective == "uniqueness" and t1_col is None) else t1_col
        )
        alphas = self.downsample_to_cusum_events(
            target_events_train=target_events_train,
            filter_col=filter_col,
            vol_col=vol_col,
            span=span,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            alpha_step=alpha_step,
            objective=objective,
            t1_col=resolved_t1_col,
            difference=difference,
        )
        self.apply_sample_weights(price_col=price_col)
        return alphas

    def add_model_predictions(
        self,
        model: BaseEstimator,
        features: list[str],
        prefix: str = "primary",
        filter_prediction: int | None = None,
        cv: BaseCrossValidator | None = None,
        target_col: str | None = None,
        t1_col: str | None = "t1",
        weight_col: str | None = None,
    ) -> None:
        """
        Generate purged out-of-fold primary predictions and entropy on training
        rows and full-train fitted predictions on test rows.
        """
        if self.multi_asset is None:
            self.prepare_multi_asset_frame()
        if filter_prediction is not None and not self._bar_indices:
            self._snapshot_continuous_panel(self.multi_asset)
        if (
            t1_col is not None
            and self.multi_asset is not None
            and t1_col in self.multi_asset.columns
        ):
            self._split_train_test(t1_col=t1_col)
        elif self.multi_asset_train is None or self.multi_asset_test is None:
            self._split_train_test()
        self.multi_asset = self._labels.add_model_predictions(
            self.multi_asset,
            self.multi_asset_train,
            self.multi_asset_test,
            model=model,
            features=features,
            prefix=prefix,
            filter_prediction=filter_prediction,
            cv=cv,
            target_col=target_col,
            t1_col=t1_col,
            weight_col=weight_col,
        )
        if filter_prediction is not None:
            self._is_downsampled = True
        self._split_train_test(t1_col=t1_col)

    def get_classifierengine_payload(
        self,
        features: list[str],
        tickers: list[str] | None = None,
        *,
        label_schema: LabelSchema | str | None = None,
        target_col: str | None = None,
        t1_col: str | None = "t1",
    ) -> TrainTestSplit:
        """
        Extract a validated ``TrainTestSplit`` payload suitable for
        ``ClassifierEngine.run_pipeline``.
        """
        if self.multi_asset_train is None or self.multi_asset_test is None:
            self.prepare_multi_asset_frame()
        if (
            t1_col is not None
            and t1_col != self._t1_col
            and self.multi_asset is not None
            and t1_col in self.multi_asset.columns
        ):
            train_df, test_df = self._panel.split_train_test(
                self.multi_asset, t1_col=t1_col
            )
        else:
            train_df, test_df = self.multi_asset_train, self.multi_asset_test
        return self._labels.get_classifierengine_payload(
            train_df,
            test_df,
            features,
            tickers=tickers,
            label_schema=label_schema,
            target_col=target_col,
            t1_col=t1_col,
            cutoff_date=self._cutoff_date,
        )

    def to_tsfeatures_format(
        self,
        value_col: str,
        subset: str = "all",
    ) -> pd.DataFrame:
        """
        Transform the multi-asset DataFrame into the format required by Nixtla's ``tsfeatures``.
        """
        if self.multi_asset is None and self.data_map is not None:
            self.prepare_multi_asset_frame()
        return self._panel.to_tsfeatures_format(
            self.multi_asset,
            self.multi_asset_train,
            self.multi_asset_test,
            value_col,
            subset,
        )

    def apply_ichimoku_regime(
        self, mode: str = "standard", displacement: int = 26
    ) -> None:
        """
        Compute the Ichimoku Cloud and inject ``ichimoku_regime`` into
        ``self.multi_asset`` per ticker while preserving warm-up NaNs.

        Whenever ``self._continuous_prices_panel`` is populated with ``High``,
        ``Low``, and ``Close`` columns, Ichimoku components and regime states
        are computed on the continuous panel before left-joining
        ``ichimoku_regime`` onto ``self.multi_asset`` and refreshing train/test
        splits.
        """
        if self.multi_asset is None:
            self.prepare_multi_asset_frame()
        continuous_panel = (
            self._continuous_prices_panel
            if (
                self._continuous_prices_panel is not None
                and {"High", "Low", "Close"}.issubset(
                    self._continuous_prices_panel.columns
                )
            )
            else None
        )
        self.multi_asset = self._labels.apply_ichimoku_regime(
            self.multi_asset,
            mode,
            displacement,
            continuous_panel=continuous_panel,
        )
        self._split_train_test()

    def update_multi_asset(self, df: pd.DataFrame) -> None:
        """
        Overwrite the internal ``multi_asset`` panel and re-synchronise splits.
        """
        self.multi_asset = self._panel.update(df)
        if not self._is_downsampled:
            self._snapshot_continuous_panel(self.multi_asset)
        self._split_train_test()

    def replace_features(
        self, transformed_df: pd.DataFrame, original_features: list[str]
    ) -> None:
        """
        Replace original features in ``multi_asset`` with transformed features,
        drop pruned features, and re-synchronise train/test splits.
        """
        self.multi_asset = self._panel.replace_features(
            self.multi_asset, transformed_df, original_features
        )
        self._split_train_test()
