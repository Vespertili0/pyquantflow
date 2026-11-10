import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .features.fractional_differentiation import frac_diff_ffd
from .features.sadf import get_sadf_jax as gsadf_values
from .labels.trend_scanning import trend_scanning
from .labels.triple_barrier import apply_triple_barrier as triple_barrier_labels


class FractionalDiffTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn wrapper for Fractional Differentiation (FFD).
    Transforms a price series into a stationary series while preserving memory.
    """

    def __init__(self, d=0.4, thres=1e-3):
        self.d = d
        self.thres = thres

    def fit(self, X, y=None):
        """
        Stateless transformer, fit does nothing.
        """
        return self

    def transform(self, X):
        """
        Applies fractional differentiation.

        Args:
            X (pd.Series or pd.DataFrame): Time series data.

        Returns:
            pd.Series or pd.DataFrame: Fractionally differentiated data.
        """
        if isinstance(X, pd.DataFrame):
            out = X.apply(lambda col: frac_diff_ffd(col, self.d, self.thres))
            return pd.DataFrame(out, index=X.index, columns=X.columns)
        elif isinstance(X, pd.Series):
            return frac_diff_ffd(X, self.d, self.thres)
        elif isinstance(X, np.ndarray):
            if X.ndim == 2:
                df = pd.DataFrame(X)
                out = df.apply(lambda col: frac_diff_ffd(col, self.d, self.thres))
                return out
            else:
                return frac_diff_ffd(pd.Series(X), self.d, self.thres)
        else:
            return frac_diff_ffd(X, self.d, self.thres)


def _scan_single_series(series: pd.Series, windows: list | int) -> pd.DataFrame:
    """Helper to safely apply trend scanning to a single Series regardless of index dtype."""
    if pd.api.types.is_datetime64_any_dtype(series.index):
        return trend_scanning(series, windows)

    # If index is not datetime-like, use temporary DatetimeIndex to avoid NaT/dtype clash in trend_scanning
    orig_index = series.index
    dummy_dates = pd.date_range("2000-01-01", periods=len(series))
    series_dt = pd.Series(series.values, index=dummy_dates)
    res = trend_scanning(series_dt, windows)

    # Reconstruct t1 in terms of original index
    valid_mask = res["t1"].notna()
    t1_col = pd.Series(np.nan, index=orig_index, dtype=object)
    if valid_mask.any():
        day_diffs = (res.loc[valid_mask, "t1"] - dummy_dates[0]).dt.days.values
        t1_col.iloc[valid_mask.values] = orig_index[day_diffs]

    return pd.DataFrame(
        {"t_value": res["t_value"].values, "t1": t1_col.values},
        index=orig_index,
    )


class TrendScanningTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn wrapper for Trend Scanning.
    Transforms a price series into a DataFrame of t-statistics and t1 timestamps.
    """

    def __init__(self, windows=[5, 10, 15, 20, 30, 40, 60, 80, 100, 120, 150, 180]):
        self.windows = windows

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Applies trend scanning.

        Args:
            X (pd.Series or pd.DataFrame): Price series.

        Returns:
            pd.DataFrame: DataFrame containing t-statistics and t1 timestamps.
        """
        if isinstance(X, pd.DataFrame):
            if X.shape[1] == 1:
                return _scan_single_series(X.iloc[:, 0], self.windows)
            # Multi-column: extract numerical t-values for tabular feature compatibility
            out = pd.DataFrame(
                {
                    col: _scan_single_series(X[col], self.windows)["t_value"]
                    for col in X.columns
                },
                index=X.index,
            )
            return out
        elif isinstance(X, pd.Series):
            return _scan_single_series(X, self.windows)
        elif isinstance(X, np.ndarray):
            if X.ndim == 2:
                df = pd.DataFrame(X)
                out = pd.DataFrame(
                    {
                        col: _scan_single_series(df[col], self.windows)["t_value"]
                        for col in df.columns
                    },
                    index=df.index,
                )
                return out
            else:
                return _scan_single_series(pd.Series(X), self.windows)
        else:
            return _scan_single_series(pd.Series(X), self.windows)


class GSADFTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn wrapper for GSADF (Generalized SADF).
    Transforms a log-price series into GSADF statistics for bubble detection.
    """

    def __init__(self, min_length: int = 20, add_trend: bool = False, lags: int = 1):
        self.min_length = min_length
        self.add_trend = add_trend
        self.lags = lags

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Calculates GSADF statistics, preserving sample length with NaN padding.

        Args:
            X (pd.Series or pd.DataFrame): Log-price series.

        Returns:
            pd.Series or pd.DataFrame: GSADF statistics.
        """
        min_len = self.min_length if self.min_length is not None else 20
        if isinstance(X, pd.DataFrame):
            out = X.apply(
                lambda col: gsadf_values(
                    col,
                    model="linear",
                    min_length=min_len,
                    lags=self.lags,
                    add_const=True,
                ).reindex(col.index)
            )
            return pd.DataFrame(out, index=X.index, columns=X.columns)
        elif isinstance(X, pd.Series):
            res = gsadf_values(
                X,
                model="linear",
                min_length=min_len,
                lags=self.lags,
                add_const=True,
            )
            return res.reindex(X.index)
        elif isinstance(X, np.ndarray):
            if X.ndim == 2:
                df = pd.DataFrame(X)
                out = df.apply(
                    lambda col: gsadf_values(
                        col,
                        model="linear",
                        min_length=min_len,
                        lags=self.lags,
                        add_const=True,
                    ).reindex(col.index)
                )
                return out
            else:
                s = pd.Series(X)
                res = gsadf_values(
                    s,
                    model="linear",
                    min_length=min_len,
                    lags=self.lags,
                    add_const=True,
                )
                return res.reindex(s.index)
        else:
            s = pd.Series(X)
            res = gsadf_values(
                s,
                model="linear",
                min_length=min_len,
                lags=self.lags,
                add_const=True,
            )
            return res.reindex(s.index)


class TripleBarrierLabeler(BaseEstimator, TransformerMixin):
    """
    Sklearn wrapper for Triple Barrier Labeling.

    NOTE: Unlike standard transformers, this requires specific column names
    if X is a DataFrame (price vs volatility), or assumes fixed barriers if
    volatility is missing.

    This is typically used to generate 'y' (targets) rather than transform 'X',
    but wrapping it allows for integration into data prep pipelines.
    """

    def __init__(
        self, price_col="close", vol_col=None, vertical_barrier_steps=10, pt=1.0, sl=1.0
    ):
        self.price_col = price_col
        self.vol_col = vol_col
        self.vertical_barrier_steps = vertical_barrier_steps
        self.pt = pt
        self.sl = sl

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Generates labels.

        Args:
            X (pd.DataFrame or pd.Series):
                - If DataFrame: Must contain `price_col`. If `vol_col` is set,
                  must also contain `vol_col` for dynamic barriers.
                - If Series: Treated as price. Volatility is assumed None (fixed barriers).

        Returns:
            pd.Series: Labels (-1, 0, 1).
        """
        volatility = None

        if isinstance(X, pd.DataFrame):
            # Extract Price
            if self.price_col not in X.columns:
                # Fallback: try first column
                prices = X.iloc[:, 0]
            else:
                prices = X[self.price_col]

            # Extract Volatility if specified
            if self.vol_col is not None:
                if self.vol_col in X.columns:
                    volatility = X[self.vol_col]
                else:
                    raise ValueError(
                        f"Volatility column '{self.vol_col}' not found in X."
                    )
        else:
            # Assume Series is Price
            prices = X
            # Volatility remains None

        vol_series = (
            volatility
            if volatility is not None
            else pd.Series(0.01, index=prices.index)
        )
        sl_col = prices - prices * vol_series * self.sl
        tp_col = prices + prices * vol_series * self.pt

        return triple_barrier_labels(
            prices=prices,
            sl_col=sl_col,
            tp_mult=self.pt,
            horizon=self.vertical_barrier_steps,
            tp_col=tp_col,
        )
