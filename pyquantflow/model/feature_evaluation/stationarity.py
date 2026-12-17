"""Stationarity screening and Fractional Differentiation (FFD) transformers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from pyquantflow.core.defaults import (
    DEFAULT_FFD_D_GRID,
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
    DEFAULT_ROLLING_Z_WINDOW,
    default_ffd_d_grid,
)
from pyquantflow.core.panel import apply_by_ticker
from pyquantflow.data.features.fractional_differentiation import (
    _adf_p_value,
    _adf_test_stat,
    adf_screened_ffd,
    frac_diff_ffd,
)

_VALID_Z_MODES = ("rolling", "global")


def _rolling_z_score(series: pd.Series, window: int) -> pd.Series:
    """Compute causal rolling z-score on a single-entity series."""
    mean = series.rolling(window).mean()
    std = series.rolling(window).std().replace(0, np.nan)
    return (series - mean) / std


class StationaryTransformer(BaseEstimator, TransformerMixin):
    """
    Transforms non-stationary features using Fractional Differentiation (FFD)
    and applies z-score standardisation to normalise volatility regimes.

    Supports two z-score modes via ``z_mode``:

    * ``"rolling"`` (default) — causal rolling z-score computed per
      timestep from past data only. Already leak-safe by construction;
      no future data enters the rolling window.
    * ``"global"`` — per-ticker mean / std frozen during ``fit()`` and
      projected unchanged during ``transform()``. Suitable for use
      inside ``sklearn.pipeline.Pipeline`` objects with strict train/test separation.
    """

    def __init__(
        self,
        d_grid: Sequence[float] | np.ndarray | None = DEFAULT_FFD_D_GRID,
        significance_level: float = DEFAULT_FFD_SIGNIFICANCE_LEVEL,
        rolling_z_window: int = DEFAULT_ROLLING_Z_WINDOW,
        ffd_thres: float = DEFAULT_FFD_THRES,
        z_mode: str = "rolling",
        n_jobs: int = 1,
    ) -> None:
        if z_mode not in _VALID_Z_MODES:
            raise ValueError(f"z_mode must be one of {_VALID_Z_MODES}, got {z_mode!r}.")
        self.d_grid = d_grid
        self.significance_level = significance_level
        self.rolling_z_window = rolling_z_window
        self.ffd_thres = ffd_thres
        self.z_mode = z_mode
        self.n_jobs = n_jobs

    def _validate_params(self) -> None:
        if self.z_mode not in _VALID_Z_MODES:
            raise ValueError(
                f"z_mode must be one of {_VALID_Z_MODES}, got {self.z_mode!r}."
            )
        if not np.isfinite(self.significance_level) or not (
            0.0 < self.significance_level <= 1.0
        ):
            raise ValueError(
                f"significance_level must be in (0, 1], got {self.significance_level!r}."
            )
        if not np.isfinite(self.ffd_thres) or self.ffd_thres <= 0.0:
            raise ValueError(
                f"ffd_thres must be finite and strictly positive, got {self.ffd_thres!r}."
            )
        if isinstance(self.rolling_z_window, bool) or self.rolling_z_window < 1:
            raise ValueError(
                f"rolling_z_window must be an integer >= 1, got {self.rolling_z_window!r}."
            )

    def _resolve_d_grid(self) -> np.ndarray:
        if self.d_grid is None:
            return default_ffd_d_grid()
        grid = np.asarray(self.d_grid, dtype=np.float64)
        if grid.ndim != 1 or len(grid) == 0:
            raise ValueError("d_grid must be a non-empty 1D sequence of floats.")
        return grid

    def _apply_ffd_column(
        self, col_data: pd.Series, d: float, is_multi_index: bool
    ) -> pd.Series:
        if is_multi_index or isinstance(col_data.index, pd.DatetimeIndex):
            diff_series = apply_by_ticker(
                col_data,
                lambda s: frac_diff_ffd(s, d=d, thres=self.ffd_thres),
            )
            return diff_series.reindex(col_data.index)
        return frac_diff_ffd(col_data, d=d, thres=self.ffd_thres)

    def _fit_column(
        self,
        col_name: str,
        col_data: pd.Series,
        is_multi_index: bool,
        d_grid: np.ndarray,
    ) -> tuple[str, float, Any, Any]:
        optimal_d = 1.0
        diff_series: pd.Series | None = None

        if is_multi_index:
            for d_candidate in d_grid:
                d_val = float(d_candidate)
                candidate_diff = apply_by_ticker(
                    col_data,
                    lambda s, _d=d_val: frac_diff_ffd(s, d=_d, thres=self.ffd_thres),
                )
                p_values = [
                    _adf_p_value(_adf_test_stat(tk_s))
                    for _, tk_s in candidate_diff.groupby(level="ticker", sort=False)
                ]
                worst_p = max(p_values) if p_values else 1.0
                if worst_p <= self.significance_level:
                    optimal_d = d_val
                    diff_series = candidate_diff
                    break
            if diff_series is None and self.z_mode == "global":
                diff_series = apply_by_ticker(
                    col_data,
                    lambda s: frac_diff_ffd(s, d=optimal_d, thres=self.ffd_thres),
                )
        else:
            if isinstance(col_data.index, pd.DatetimeIndex):
                ordered = apply_by_ticker(col_data, lambda s: s.copy())
            else:
                ordered = col_data
            diff_series, optimal_d = adf_screened_ffd(
                ordered,
                d=None,
                thres=self.ffd_thres,
                significance_level=self.significance_level,
                d_grid=d_grid,
            )

        z_mean: Any = None
        z_std: Any = None
        if self.z_mode == "global":
            assert diff_series is not None
            if is_multi_index:
                z_mean_map: dict[Any, float] = {}
                z_std_map: dict[Any, float] = {}
                for tk, tk_series in diff_series.groupby(level="ticker", sort=False):
                    clean = tk_series.dropna()
                    z_mean_map[tk] = float(clean.mean()) if len(clean) > 0 else np.nan
                    z_std_map[tk] = float(clean.std()) if len(clean) > 1 else np.nan
                z_mean = z_mean_map
                z_std = z_std_map
            else:
                clean = diff_series.dropna()
                z_mean = float(clean.mean()) if len(clean) > 0 else np.nan
                z_std = float(clean.std()) if len(clean) > 1 else np.nan

        return col_name, float(optimal_d), z_mean, z_std

    def fit(self, X: pd.DataFrame, y=None):
        """
        Determines the optimal differencing order d* for each feature column.
        Dispatches per ticker via ``apply_by_ticker`` to prevent cross-asset leakage
        and requires worst-case (all-ticker) stationarity.

        When ``z_mode='global'``, computes per-ticker ``z_mean_`` and ``z_std_``
        from the FFD-transformed training data.
        """
        self._validate_params()
        d_grid = self._resolve_d_grid()

        # Clear any previously fitted attributes cleanly
        self.optimal_d_: dict[str, float] = {}
        self.z_mean_: dict[str, Any] = {}
        self.z_std_: dict[str, Any] = {}
        self.feature_names_in_ = list(X.columns)

        if len(X.columns) == 0:
            return self

        is_multi_index = isinstance(X.index, pd.MultiIndex)
        if self.n_jobs == 1:
            results = [
                self._fit_column(col, X[col], is_multi_index, d_grid)
                for col in X.columns
            ]
        else:
            results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(self._fit_column)(
                    col, X[col].set_axis(X.index.copy()), is_multi_index, d_grid
                )
                for col in X.columns
            )

        for col, optimal_d, z_mean, z_std in results:
            self.optimal_d_[col] = optimal_d
            if self.z_mode == "global":
                self.z_mean_[col] = z_mean
                self.z_std_[col] = z_std

        return self

    def _transform_column(
        self,
        col_name: str,
        col_data: pd.Series,
        is_multi_index: bool,
    ) -> tuple[str, pd.Series]:
        d = self.optimal_d_.get(col_name, 1.0)
        diff_series = self._apply_ffd_column(
            col_data, d=d, is_multi_index=is_multi_index
        )

        if self.z_mode == "global":
            if is_multi_index:
                z_mean_map = self.z_mean_.get(col_name, {})
                z_std_map = self.z_std_.get(col_name, {})

                def _scale_ticker(tk_series: pd.Series, tk: Any) -> pd.Series:
                    if isinstance(z_mean_map, dict) and tk in z_mean_map:
                        g_mean = z_mean_map[tk]
                        g_std = z_std_map.get(tk, 1.0)
                    else:
                        g_mean = np.nan
                        g_std = np.nan
                    if g_std == 0 or not np.isfinite(g_std):
                        g_std = 1.0
                    return (tk_series - g_mean) / g_std

                parts = [
                    _scale_ticker(tk_s, tk)
                    for tk, tk_s in diff_series.groupby(level="ticker", sort=False)
                ]
                z_score = (
                    pd.concat(parts).reindex(col_data.index)
                    if parts
                    else pd.Series(dtype=np.float64, index=col_data.index)
                )
            else:
                g_mean = self.z_mean_.get(col_name, 0.0)
                g_std = self.z_std_.get(col_name, 1.0)
                if g_std == 0 or not np.isfinite(g_std):
                    g_std = 1.0
                z_score = (diff_series - g_mean) / g_std
        else:
            if is_multi_index or isinstance(diff_series.index, pd.DatetimeIndex):
                z_score = apply_by_ticker(
                    diff_series,
                    lambda s: _rolling_z_score(s, self.rolling_z_window),
                ).reindex(col_data.index)
            else:
                z_score = _rolling_z_score(diff_series, self.rolling_z_window)

        return col_name, z_score

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the FFD transformation using optimal d*, followed by z-score
        standardisation (rolling or global, depending on ``z_mode``).
        """
        check_is_fitted(self, ["optimal_d_", "feature_names_in_"])
        self._validate_params()

        X_out = pd.DataFrame(index=X.index)
        if len(X.columns) == 0:
            return X_out

        is_multi_index = isinstance(X.index, pd.MultiIndex)
        if self.n_jobs == 1:
            results = [
                self._transform_column(col, X[col], is_multi_index) for col in X.columns
            ]
        else:
            results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(self._transform_column)(
                    col, X[col].set_axis(X.index.copy()), is_multi_index
                )
                for col in X.columns
            )

        for col, z_score in results:
            X_out[col] = z_score

        return X_out

    def get_feature_names_out(self, input_features=None):
        """
        Returns feature names for the transformer output.

        Implements the sklearn ``get_feature_names_out`` protocol.
        """
        if input_features is not None:
            return np.asarray(input_features)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_)
        raise ValueError(
            "No feature names available. Call fit() first or provide input_features."
        )


__all__ = [
    "StationaryTransformer",
    "_adf_p_value",
    "_adf_test_stat",
]
