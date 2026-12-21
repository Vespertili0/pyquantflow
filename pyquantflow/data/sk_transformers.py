"""Scikit-learn-compatible transformers and forward-looking labeller wrappers."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from pyquantflow.core.defaults import DEFAULT_FFD_THRES, DEFAULT_VOLATILITY_SPAN
from pyquantflow.core.panel import apply_by_ticker

from .features.fractional_differentiation import frac_diff_ffd
from .features.sadf import get_sadf_jax as gsadf_values
from .labels.trend_scanning import trend_scanning
from .labels.triple_barrier import apply_triple_barrier as triple_barrier_labels

DEFAULT_TREND_SCANNING_WINDOWS: tuple[int, ...] = (
    5,
    10,
    15,
    20,
    30,
    40,
    60,
    80,
    100,
    120,
    150,
    180,
)


class FractionalDiffTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn transformer for Fixed-Width Window Fractional Differentiation (FFD).

    Transforms a price series or DataFrame into a stationary representation while
    preserving memory. ``MultiIndex`` panels are isolated per ticker via
    ``apply_by_ticker`` to prevent cross-ticker bleed.
    """

    def __init__(self, d: float = 0.4, thres: float = DEFAULT_FFD_THRES):
        self.d = d
        self.thres = thres

    def fit(self, X, y=None):
        """Stateless transformer; returns ``self``."""
        _ = X, y
        return self

    def _transform_single(
        self, obj: pd.DataFrame | pd.Series
    ) -> pd.DataFrame | pd.Series:
        if isinstance(obj, pd.DataFrame):
            out = obj.apply(lambda col: frac_diff_ffd(col, self.d, self.thres))
            return pd.DataFrame(out, index=obj.index, columns=obj.columns)
        return frac_diff_ffd(obj, self.d, self.thres)

    def transform(self, X):
        """
        Apply fractional differentiation, preserving dimensionality and index alignment.
        """
        if isinstance(X, (pd.DataFrame, pd.Series)):
            if isinstance(X.index, pd.MultiIndex):
                return apply_by_ticker(X, self._transform_single).reindex(X.index)
            return self._transform_single(X)
        if isinstance(X, np.ndarray):
            if X.ndim == 2:
                df = pd.DataFrame(X)
                return self._transform_single(df)
            return frac_diff_ffd(pd.Series(X), self.d, self.thres)
        return frac_diff_ffd(pd.Series(X), self.d, self.thres)


def _scan_single_series(
    series: pd.Series, windows: Sequence[int] | int
) -> pd.DataFrame:
    """Safely apply trend scanning to a single Series regardless of index dtype or duplicates."""
    win_arg = list(windows) if isinstance(windows, (list, tuple)) else windows
    if pd.api.types.is_datetime64_any_dtype(series.index) and series.index.is_unique:
        return trend_scanning(series, win_arg)

    # Use a unique temporary second-frequency DatetimeIndex to avoid NaT/dtype,
    # duplicate-index, and OutOfBoundsDatetime clashes on long series.
    orig_index = series.index
    dummy_dates = pd.date_range("2000-01-01", periods=len(series), freq="s")
    series_dt = pd.Series(series.to_numpy(dtype=np.float64), index=dummy_dates)
    res = trend_scanning(series_dt, win_arg)

    valid_mask = res["t1"].notna().to_numpy()
    t1_arr = np.full(len(series), np.nan, dtype=object)
    if valid_mask.any():
        sec_diffs = (
            (res.loc[valid_mask, "t1"] - dummy_dates[0])
            .dt.total_seconds()
            .astype(np.int64)
            .to_numpy()
        )
        t1_arr[valid_mask] = orig_index[sec_diffs]

    return pd.DataFrame(
        {"t_value": res["t_value"].to_numpy(), "t1": t1_arr},
        index=orig_index,
    )


class TrendScanningTransformer(BaseEstimator):
    """
    Forward-looking Trend Scanning labeller wrapper.

    Intentionally inherits ``BaseEstimator`` ONLY (not ``TransformerMixin``)
    because trend scanning inspects future bars to generate targets and ``t1``
    horizons, and must not be silently inserted into feature ``Pipeline``s via
    ``.fit_transform()``.
    """

    def __init__(self, windows: Sequence[int] | int | None = None):
        self.windows = windows

    def fit(self, X, y=None):
        """Stateless labeller; returns ``self``."""
        _ = X, y
        return self

    def _resolve_windows(self) -> list[int] | int:
        if self.windows is None:
            return list(DEFAULT_TREND_SCANNING_WINDOWS)
        if isinstance(self.windows, int):
            return self.windows
        return list(self.windows)

    def _transform_frame_or_series(
        self, X: pd.DataFrame | pd.Series, windows: list[int] | int
    ) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if X.shape[1] == 1:
                return _scan_single_series(X.iloc[:, 0], windows)
            # Multi-column: preserve both t_value and t1 per column using positional
            # arrays so duplicate indices never trigger pandas reindex errors.
            data: dict[str, np.ndarray] = {}
            for col in X.columns:
                res = _scan_single_series(X[col], windows)
                data[f"{col}_t_value"] = res["t_value"].to_numpy()
                data[f"{col}_t1"] = res["t1"].to_numpy()
            return pd.DataFrame(data, index=X.index)
        return _scan_single_series(X, windows)

    def transform(self, X) -> pd.DataFrame:
        """
        Compute trend-scanning t-statistics and resolution horizons ``t1``.

        For single-column inputs, returns columns ``['t_value', 't1']``.
        For multi-column DataFrames, returns ``['<col>_t_value', '<col>_t1', ...]``
        preserving sample count ``len(out) == len(X)`` and ``t1`` horizons.
        """
        windows = self._resolve_windows()
        if isinstance(X, (pd.DataFrame, pd.Series)):
            if isinstance(X.index, pd.MultiIndex) and len(X) > 0:
                return apply_by_ticker(
                    X, lambda sub: self._transform_frame_or_series(sub, windows)
                ).reindex(X.index)
            return self._transform_frame_or_series(X, windows)
        if isinstance(X, np.ndarray):
            if X.ndim == 2:
                return self._transform_frame_or_series(pd.DataFrame(X), windows)
            return _scan_single_series(pd.Series(X), windows)
        return _scan_single_series(pd.Series(X), windows)


class GSADFTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn transformer for Generalised SADF (GSADF) bubble detection.

    Honours ``add_trend`` (``False`` -> constant-only ``'no_trend'``,
    ``True`` -> linear trend ``'linear'``) and isolates tickers via
    ``apply_by_ticker`` on ``MultiIndex`` panels.
    """

    def __init__(self, min_length: int = 20, add_trend: bool = False, lags: int = 1):
        self.min_length = min_length
        self.add_trend = add_trend
        self.lags = lags

    def fit(self, X, y=None):
        """Stateless transformer; returns ``self``."""
        _ = X, y
        return self

    def _transform_single_series(
        self, s: pd.Series, min_len: int, model: str
    ) -> pd.Series:
        res = gsadf_values(
            s,
            model=model,
            min_length=min_len,
            lags=self.lags,
            add_const=True,
        )
        return res.reindex(s.index)

    def _transform_single(
        self, obj: pd.DataFrame | pd.Series, min_len: int, model: str
    ) -> pd.DataFrame | pd.Series:
        if isinstance(obj, pd.DataFrame):
            out = obj.apply(
                lambda col: self._transform_single_series(
                    col, min_len=min_len, model=model
                )
            )
            return pd.DataFrame(out, index=obj.index, columns=obj.columns)
        return self._transform_single_series(obj, min_len=min_len, model=model)

    def transform(self, X):
        """
        Calculate GSADF statistics, preserving sample length with ``NaN`` padding.
        """
        min_len = self.min_length if self.min_length is not None else 20
        model = "linear" if self.add_trend else "no_trend"

        if isinstance(X, (pd.DataFrame, pd.Series)):
            if isinstance(X.index, pd.MultiIndex):
                return apply_by_ticker(
                    X,
                    lambda sub: self._transform_single(
                        sub, min_len=min_len, model=model
                    ),
                ).reindex(X.index)
            return self._transform_single(X, min_len=min_len, model=model)
        if isinstance(X, np.ndarray):
            if X.ndim == 2:
                return self._transform_single(
                    pd.DataFrame(X), min_len=min_len, model=model
                )
            return self._transform_single_series(
                pd.Series(X), min_len=min_len, model=model
            )
        return self._transform_single_series(pd.Series(X), min_len=min_len, model=model)


class TripleBarrierLabeler(BaseEstimator):
    """
    Forward-looking Triple-Barrier labelling wrapper.

    Intentionally inherits ``BaseEstimator`` ONLY (not ``TransformerMixin``)
    because triple-barrier labelling uses future prices to generate targets
    and ``t1`` horizons, and must not be silently inserted into feature
    ``Pipeline``s via ``.fit_transform()``.
    """

    def __init__(
        self,
        price_col: str = "Close",
        vol_col: str | None = None,
        vertical_barrier_steps: int = 10,
        pt: float = 1.0,
        sl: float = 1.0,
        vol_span: int = DEFAULT_VOLATILITY_SPAN,
    ):
        self.price_col = price_col
        self.vol_col = vol_col
        self.vertical_barrier_steps = vertical_barrier_steps
        self.pt = pt
        self.sl = sl
        self.vol_span = vol_span

    def fit(self, X, y=None):
        """Stateless labeller; returns ``self``."""
        _ = X, y
        return self

    def _label_single(self, X: pd.DataFrame | pd.Series) -> pd.DataFrame:
        volatility: pd.Series | None = None
        high_col: pd.Series | None = None
        low_col: pd.Series | None = None

        if isinstance(X, pd.DataFrame):
            if self.price_col not in X.columns:
                raise ValueError(
                    f"Price column '{self.price_col}' not found in X. "
                    f"Available columns: {list(X.columns)}."
                )
            prices = X[self.price_col]

            if self.vol_col is not None:
                if self.vol_col not in X.columns:
                    raise ValueError(
                        f"Volatility column '{self.vol_col}' not found in X."
                    )
                volatility = X[self.vol_col]

            for col in ("High", "high"):
                if col in X.columns:
                    high_col = X[col]
                    break
            if high_col is None:
                for col in X.columns:
                    if str(col).lower() == "high":
                        high_col = X[col]
                        break

            for col in ("Low", "low"):
                if col in X.columns:
                    low_col = X[col]
                    break
            if low_col is None:
                for col in X.columns:
                    if str(col).lower() == "low":
                        low_col = X[col]
                        break
        elif isinstance(X, pd.Series):
            prices = X
        else:
            prices = pd.Series(X)

        if volatility is None:
            # Estimate dynamic EWMA return volatility rather than a hardcoded constant
            vol_series = prices.pct_change().ewm(span=self.vol_span).std()
        else:
            vol_series = volatility

        # Geometric (log-normal) barriers ensure SL remains strictly positive
        # even under extreme volatility where sl * vol_series >= 1.0.
        sl_col = prices * np.exp(-vol_series * self.sl)
        tp_col = prices * np.exp(vol_series * self.pt)

        return triple_barrier_labels(
            prices=prices,
            sl_col=sl_col,
            tp_mult=self.pt,
            horizon=self.vertical_barrier_steps,
            tp_col=tp_col,
            high_col=high_col,
            low_col=low_col,
        )

    def transform(self, X) -> pd.DataFrame:
        """
        Generate triple-barrier labels and resolution horizons.

        Parameters
        ----------
        X : pd.DataFrame or pd.Series
            If a DataFrame, must contain ``self.price_col`` (and ``self.vol_col``
            when specified). When ``High`` and ``Low`` columns (matched
            case-insensitively) are present, they are forwarded for intrabar
            barrier evaluation. ``MultiIndex`` panels are isolated per ticker
            via ``apply_by_ticker``.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns ``['label', 't1', 'tbl_return']`` aligned to
            ``X.index``, where ``label`` uses the ordinal ternary schema
            ``{0: stop-loss, 1: vertical barrier, 2: take-profit}``.
        """
        if (
            isinstance(X, (pd.DataFrame, pd.Series))
            and isinstance(X.index, pd.MultiIndex)
            and len(X) > 0
        ):
            return apply_by_ticker(X, self._label_single).reindex(X.index)
        return self._label_single(X)
