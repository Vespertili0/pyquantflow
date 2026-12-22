"""High-level Dual-Gate feature evaluation orchestrator."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from pyquantflow.core.defaults import (
    DEFAULT_FFD_D_GRID,
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
    DEFAULT_ROLLING_Z_WINDOW,
)
from pyquantflow.core.panel import normalise_utc_timestamp, normalise_utc_timestamps

from .clustering import FeatureClusterer
from .importance import ImportanceEvaluator
from .stationarity import StationaryTransformer


def _safe_lag1_autocorr(series: pd.Series) -> float:
    """
    Compute lag-1 Pearson autocorrelation safely on a single entity series:
    - Orders chronologically if indexed by datetime.
    - Preserves NaN gaps (never collapses missing bars via ``.dropna()`` before shifting).
    - Skips pairs spanning abnormal calendar gaps (> 5 * median positive step).
    - Returns ``np.nan`` for constant or under-length slices without NumPy warnings.
    """
    if isinstance(series.index, pd.MultiIndex) and "datetime" in series.index.names:
        drop_levels = [lvl for lvl in series.index.names if lvl != "datetime"]
        s = series.droplevel(drop_levels) if drop_levels else series
    else:
        s = series
    if isinstance(s.index, pd.DatetimeIndex):
        s = s.sort_index()
    vals = s.to_numpy(dtype=np.float64)
    if len(vals) < 2:
        return np.nan

    x_curr = vals[1:]
    x_prev = vals[:-1]
    valid = np.isfinite(x_curr) & np.isfinite(x_prev)

    if isinstance(s.index, pd.DatetimeIndex):
        dt_diff = s.index.to_series().diff().iloc[1:]
        pos_diffs = dt_diff[dt_diff > pd.Timedelta(0)]
        if len(pos_diffs) > 0:
            max_gap = pos_diffs.median() * 5
            valid = valid & (dt_diff.to_numpy() <= max_gap)

    xc = x_curr[valid]
    xp = x_prev[valid]
    if len(xc) < 2 or np.std(xc) == 0.0 or np.std(xp) == 0.0:
        return np.nan

    r = float(np.corrcoef(xc, xp)[0, 1])
    return r if np.isfinite(r) else np.nan


class FeatureEvaluator:
    """
    A pipeline manager for financial feature diagnosis, transformation,
    clustering, and out-of-sample evaluation.

    Parameters
    ----------
    features : list[str]
        Feature column names processed through the FFD + z-score transform path
        and Gate 1 memory screening.
    target_col : str or None, default None
        Supervised target column name retained alongside features.
    weight_col : str or None, default None
        Optional sample-weight column name.
    t1_col : str or None, default None
        Optional horizon timestamp column name used for purging.
    cv : BaseEstimator or None, default None
        Purged cross-validator used during Gate 2 importance evaluation.
    significance_level : float, default DEFAULT_FFD_SIGNIFICANCE_LEVEL
        ADF p-value threshold for stationary FFD screening.
    freq : int, default 1
        Seasonal frequency passed to ``tsfeatures`` profiling.
    memory_threshold : float, default 0.10
        Minimum Fisher-z aggregated ``|ACF1|`` required to pass Gate 1.
    raw_features : list[str] or None, default None
        Disjoint column names passed directly to Gate 2 without transformation.
    d_grid : Sequence[float] or np.ndarray or None, default DEFAULT_FFD_D_GRID
        Candidate fractional differencing orders evaluated during fitting.
    rolling_z_window : int, default DEFAULT_ROLLING_Z_WINDOW
        Window length for causal rolling z-score standardisation.
    ffd_thres : float, default DEFAULT_FFD_THRES
        Weight truncation cutoff for FFD kernels.
    z_mode : str, default "rolling"
        Standardisation mode forwarded to ``StationaryTransformer``.
    random_state : int or None, default 42
        Random seed used during Gate 2 permutation importance.
    """

    def __init__(
        self,
        features: list[str],
        target_col: str | None = None,
        weight_col: str | None = None,
        t1_col: str | None = None,
        cv: BaseEstimator | None = None,
        significance_level: float = DEFAULT_FFD_SIGNIFICANCE_LEVEL,
        freq: int = 1,
        memory_threshold: float = 0.10,
        raw_features: list[str] | None = None,
        d_grid: Sequence[float] | np.ndarray | None = DEFAULT_FFD_D_GRID,
        rolling_z_window: int = DEFAULT_ROLLING_Z_WINDOW,
        ffd_thres: float = DEFAULT_FFD_THRES,
        z_mode: str = "rolling",
        random_state: int | None = 42,
    ) -> None:
        self.features = list(features)
        self.raw_features: list[str] = list(raw_features) if raw_features else []

        overlap = set(self.features) & set(self.raw_features)
        if overlap:
            raise ValueError(
                f"features and raw_features must be disjoint; overlapping columns: {sorted(overlap)}."
            )

        self._target_col = target_col
        self._weight_col = weight_col
        self._t1_col = t1_col
        self._cv = cv
        self.significance_level = significance_level
        self._freq = freq
        self.memory_threshold = memory_threshold
        self.d_grid = d_grid
        self.rolling_z_window = rolling_z_window
        self.ffd_thres = ffd_thres
        self.z_mode = z_mode
        self._random_state = random_state

        self.stationary_transformer = StationaryTransformer(
            d_grid=self.d_grid,
            significance_level=self.significance_level,
            rolling_z_window=self.rolling_z_window,
            ffd_thres=self.ffd_thres,
            z_mode=self.z_mode,
        )
        self._clusterer = FeatureClusterer(freq=self._freq)
        self._importance = ImportanceEvaluator(
            clusterer=self._clusterer,
            cv=self._cv,
            target_col=self._target_col,
            weight_col=self._weight_col,
            t1_col=self._t1_col,
            random_state=self._random_state,
        )

    @property
    def cv(self):
        """Purged cross-validator used during Gate 2 importance evaluation."""
        return self._cv

    @cv.setter
    def cv(self, value) -> None:
        self._cv = value
        if hasattr(self, "_importance"):
            self._importance.cv = value

    @property
    def target_col(self):
        """Supervised target column name retained alongside features."""
        return self._target_col

    @target_col.setter
    def target_col(self, value) -> None:
        self._target_col = value
        if hasattr(self, "_importance"):
            self._importance.target_col = value

    @property
    def weight_col(self):
        """Optional sample-weight column name."""
        return self._weight_col

    @weight_col.setter
    def weight_col(self, value) -> None:
        self._weight_col = value
        if hasattr(self, "_importance"):
            self._importance.weight_col = value

    @property
    def t1_col(self):
        """Optional horizon timestamp column name used for purging."""
        return self._t1_col

    @t1_col.setter
    def t1_col(self, value) -> None:
        self._t1_col = value
        if hasattr(self, "_importance"):
            self._importance.t1_col = value

    @property
    def random_state(self):
        """Random seed used during Gate 2 permutation importance."""
        return self._random_state

    @random_state.setter
    def random_state(self, value) -> None:
        self._random_state = value
        if hasattr(self, "_importance"):
            self._importance.random_state = value

    @property
    def freq(self):
        """Seasonal frequency passed to ``tsfeatures`` profiling."""
        return self._freq

    @freq.setter
    def freq(self, value) -> None:
        self._freq = value
        if hasattr(self, "_clusterer"):
            self._clusterer.freq = value

    @property
    def importance_df(self):
        """Flattened DataFrame of Gate 2 MDA/SFI importance metrics."""
        return self._importance.importance_df

    @importance_df.setter
    def importance_df(self, value):
        self._importance.importance_df = value

    @property
    def regime_clusters_(self):
        """Per-regime feature cluster assignments recorded during Gate 2."""
        return self._importance.regime_clusters_

    def compute_time_series_profiles(
        self,
        df: pd.DataFrame,
        columns: list[str],
        groupby_level: str | None = "ticker",
    ) -> pd.DataFrame:
        """Delegate time-series meta-feature profiling to ``FeatureClusterer``."""
        return self._clusterer.compute_time_series_profiles(df, columns, groupby_level)

    @staticmethod
    def _coerce_numeric(data: pd.DataFrame) -> pd.DataFrame:
        return FeatureClusterer._coerce_numeric(data)

    @staticmethod
    def _convert_results_to_table(
        results: dict[int, dict[str, pd.DataFrame]],
    ) -> pd.DataFrame:
        return ImportanceEvaluator._convert_results_to_table(results)

    def fit_transform_features(
        self, df: pd.DataFrame, cutoff_date: str | None = None
    ) -> pd.DataFrame:
        """
        Dual-path feature ingestion:

        **Transform path** (``self.features``)
            1. Apply ``StationaryTransformer`` (FFD + z-score standardisation).
            2. Gate 1 Pruning — drop features whose autocorrelation magnitude
               ``|ACF1|`` falls below or equals ``self.memory_threshold`` or where
               autocorrelation is undefined/NaN. Surviving features are stored in
               ``self.selected_features_``; ``self.features`` is never mutated.

        **Raw pass-through path** (``self.raw_features``)
            Columns are extracted from ``df`` unchanged.
        """
        X = df[self.features]

        if cutoff_date is not None:
            if isinstance(X.index, pd.MultiIndex):
                if "datetime" not in X.index.names:
                    raise ValueError(
                        "MultiIndex DataFrame must contain a 'datetime' level when cutoff_date is provided."
                    )
                dt_vals = normalise_utc_timestamps(X.index.get_level_values("datetime"))
            elif isinstance(X.index, pd.DatetimeIndex):
                dt_vals = normalise_utc_timestamps(X.index)
            else:
                raise ValueError(
                    "cutoff_date requires a DatetimeIndex or MultiIndex with a 'datetime' level."
                )

            cutoff_ts = normalise_utc_timestamp(cutoff_date)
            if pd.isna(cutoff_ts):
                raise ValueError("cutoff_date cannot be NaT/None.")

            train_mask = np.asarray(dt_vals < cutoff_ts, dtype=bool)
            if not train_mask.any():
                raise ValueError(
                    f"Training partition before cutoff_date={cutoff_ts.isoformat()} is empty."
                )
            X_fit = X.loc[train_mask]
        else:
            train_mask = None
            X_fit = X

        self.stationary_transformer.fit(X_fit)
        X_trans = self.stationary_transformer.transform(X)
        X_gate1 = X_trans.loc[train_mask] if train_mask is not None else X_trans

        # Gate 1 Pruning: aggregate |ACF1| magnitude across tickers via Fisher-z
        valid_features: list[str] = []
        is_multi = isinstance(X_gate1.index, pd.MultiIndex)
        if is_multi and "ticker" not in X_gate1.index.names:
            raise ValueError(
                f"MultiIndex is missing required 'ticker' level; got {list(X_gate1.index.names)}."
            )

        for feat in self.features:
            if is_multi:
                r_vals = [
                    _safe_lag1_autocorr(tk_s)
                    for _, tk_s in X_gate1[feat].groupby(level="ticker", sort=False)
                ]
                r_valid = np.asarray(
                    [abs(r) for r in r_vals if np.isfinite(r)], dtype=float
                )
                if len(r_valid) > 0:
                    z = np.arctanh(np.clip(r_valid, 0.0, 0.9999))
                    acf1_mag = float(np.tanh(np.mean(z)))
                else:
                    acf1_mag = np.nan
            else:
                r_val = _safe_lag1_autocorr(X_gate1[feat])
                acf1_mag = abs(float(r_val)) if np.isfinite(r_val) else np.nan

            if np.isfinite(acf1_mag) and acf1_mag > self.memory_threshold:
                valid_features.append(feat)
            else:
                if not np.isfinite(acf1_mag):
                    reason = (
                        "undefined or NaN autocorrelation "
                        "(zero-information/constant feature)"
                    )
                else:
                    reason = (
                        f"|ACF1| = {acf1_mag:.4f} <= threshold "
                        f"{self.memory_threshold:.4f}"
                    )
                warnings.warn(
                    f"Feature '{feat}' failed Gate 1 memory check ({reason}) and was dropped."
                )

        self.selected_features_ = valid_features
        X_trans = X_trans[self.selected_features_]

        frames_to_concat = [X_trans]
        if self.raw_features:
            missing = [c for c in self.raw_features if c not in df.columns]
            if missing:
                raise KeyError(
                    f"raw_features columns not found in DataFrame: {missing}"
                )
            frames_to_concat.append(df[self.raw_features])

        cols_to_keep = [
            c for c in [self.target_col, self.weight_col, self.t1_col] if c is not None
        ]
        if cols_to_keep:
            frames_to_concat.append(df[cols_to_keep])

        return pd.concat(frames_to_concat, axis=1)

    def cluster_entities(
        self,
        data: pd.DataFrame,
        method: str = "correlation",
        n_clusters: int | None = None,
    ) -> dict[int, list[str | int]]:
        """Delegate hierarchical entity or feature clustering to ``FeatureClusterer``."""
        return self._clusterer.cluster_entities(data, method, n_clusters)

    def evaluate_importance(
        self,
        df: pd.DataFrame,
        estimator: BaseEstimator,
        metric: Callable,
        metric_kwargs: dict | None = None,
        balance_classes: bool = True,
        greater_is_better: bool = True,
        needs_proba: bool = True,
        features: list[str] | None = None,
        cutoff_date: str | None = None,
        random_state: int | None = None,
        target_col: str | None = None,
        t1_col: str | None = None,
        weight_col: str | None = None,
    ) -> dict[int, dict[str, pd.DataFrame]]:
        """
        Evaluate Gate 2 out-of-sample Clustered MDA and SFI importance per regime.

        Parameters
        ----------
        df : pd.DataFrame
            Stationary panel (typically produced by ``fit_transform_features``).
        estimator : BaseEstimator
            Scikit-learn-compatible estimator cloned per fold and regime.
        metric : Callable
            Scoring callable evaluated on out-of-fold predictions.
        metric_kwargs : dict or None, default None
            Extra keyword arguments forwarded to ``metric``.
        balance_classes : bool, default True
            When ``True``, apply balanced class weights inside folds.
        greater_is_better : bool, default True
            Direction flag distinguishing scores (``True``) from losses (``False``).
        needs_proba : bool, default True
            When ``True``, score predicted probabilities instead of discrete labels.
        features : list[str] or None, default None
            Override feature list (defaults to ``self.selected_features_``).
        cutoff_date : str or None, default None
            Optional chronological guard preventing evaluation past cutoff.
        random_state : int or None, default None
            Optional seed overriding ``self.random_state``.
        target_col : str or None, default None
            Optional override for ``self.target_col``.
        t1_col : str or None, default None
            Optional override for ``self.t1_col``.
        weight_col : str or None, default None
            Optional override for ``self.weight_col``.

        Returns
        -------
        dict[int, dict[str, pd.DataFrame]]
            Mapping from macro-regime ID to ``{"MDA": DataFrame, "SFI": DataFrame}``.
        """
        active_features = (
            list(features)
            if features is not None
            else list(getattr(self, "selected_features_", self.features))
        )
        return self._importance.evaluate_importance(
            df,
            estimator,
            metric,
            metric_kwargs,
            balance_classes,
            greater_is_better,
            needs_proba,
            features=active_features,
            raw_features=self.raw_features,
            cutoff_date=cutoff_date,
            random_state=random_state,
            target_col=target_col,
            t1_col=t1_col,
            weight_col=weight_col,
        )


__all__ = [
    "FeatureEvaluator",
    "_safe_lag1_autocorr",
]
