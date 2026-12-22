"""Abstract and concrete label factory implementations for FinML pipelines."""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN

from .sample_weights import get_sample_weights
from .trend_scanning import trend_scanning
from .triple_barrier import apply_triple_barrier


class BaseLabelFactory(ABC):
    """
    Abstract base class defining the contract for all labelling and
    sample-weighting factories.
    """

    @abstractmethod
    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
        """
        Generate labels and resolution timestamps (``t1``) from a ticker's DataFrame.

        Parameters
        ----------
        ticker_df : pd.DataFrame
            DataFrame containing price data and any pre-computed features.
            The index must be a ``DatetimeIndex``.
        price_col : str, default "Close"
            Column name representing the price series.

        Returns
        -------
        pd.DataFrame
            DataFrame containing at least ``"label"`` and ``"t1"``.
        """

    @abstractmethod
    def generate_weights(
        self,
        t1: pd.Series,
        returns: pd.Series | None = None,
        bar_index: pd.Index | None = None,
    ) -> pd.Series:
        """
        Calculate sample uniqueness or concurrency-adjusted weights.

        Parameters
        ----------
        t1 : pd.Series
            Resolution timestamps (index must be ``DatetimeIndex``).
        returns : pd.Series or None, default None
            Returns corresponding to the entry timestamps.
        bar_index : pd.Index or None, default None
            Underlying continuous price bar index for discrete half-open
            ``(t0, t1]`` concurrency calculation.

        Returns
        -------
        pd.Series
            Series of sample weights aligned with the input index.
        """


class TripleBarrierLabelFactory(BaseLabelFactory):
    """
    Concrete factory implementing the geometric Triple-Barrier labelling method.

    Parameters
    ----------
    pt_mult : float, default 1.0
        Multiplier for the take-profit barrier.
    sl_mult : float, default 1.0
        Multiplier for the stop-loss barrier.
    horizon : int, default 10
        Maximum number of bars to hold before timeout (vertical barrier).
    vol_span : int, default DEFAULT_VOLATILITY_SPAN
        EWMA span used to calculate dynamic return volatility.
    """

    def __init__(
        self,
        pt_mult: float = 1.0,
        sl_mult: float = 1.0,
        horizon: int = 10,
        vol_span: int = DEFAULT_VOLATILITY_SPAN,
    ):
        self.pt_mult = pt_mult
        self.sl_mult = sl_mult
        self.horizon = horizon
        self.vol_span = vol_span

    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
        """
        Compute geometric Triple-Barrier labels for a single ticker DataFrame.

        Parameters
        ----------
        ticker_df : pd.DataFrame
            Single-asset OHLCV DataFrame (uses ``High``/``Low`` when present
            for intrabar barrier evaluation).
        price_col : str, default "Close"
            Price column used as the entry and volatility anchor.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns ``['label', 't1', 'tbl_return']``.
        """
        prices = ticker_df[price_col]
        vol = prices.pct_change().ewm(span=self.vol_span).std()
        # Geometric (log-normal) barriers ensure SL remains strictly positive
        # even under extreme volatility where sl_mult * vol >= 1.0.
        sl_col = prices * np.exp(-vol * self.sl_mult)
        tp_col = prices * np.exp(vol * self.pt_mult)

        high_col = None
        low_col = None
        for col in ["High", "high"]:
            if col in ticker_df.columns:
                high_col = ticker_df[col]
                break
        for col in ["Low", "low"]:
            if col in ticker_df.columns:
                low_col = ticker_df[col]
                break

        labels_df = apply_triple_barrier(
            prices=prices,
            sl_col=sl_col,
            tp_mult=self.pt_mult,
            horizon=self.horizon,
            tp_col=tp_col,
            high_col=high_col,
            low_col=low_col,
        )
        return labels_df

    def generate_weights(
        self,
        t1: pd.Series,
        returns: pd.Series | None = None,
        bar_index: pd.Index | None = None,
    ) -> pd.Series:
        """
        Calculate half-open ``(t0, t1]`` sample uniqueness weights.

        Parameters
        ----------
        t1 : pd.Series
            Resolution timestamps indexed by event entry timestamp ``t0``.
        returns : pd.Series or None, default None
            Optional returns series used for return-magnitude weighting.
        bar_index : pd.Index or None, default None
            Optional continuous price bar index.

        Returns
        -------
        pd.Series
            UTC-indexed sample weights.
        """
        return get_sample_weights(t1=t1, returns=returns, bar_index=bar_index)


class TrendScanningLabelFactory(BaseLabelFactory):
    """
    Concrete factory implementing the Trend Scanning labelling method.

    Parameters
    ----------
    windows : list[int] or int or None, default None
        Look-forward window sizes to scan (defaults to ``[5, 10, 20, 40, 80, 120]``).
    bins : list[float] or np.ndarray or None, default None
        Bin boundaries passed to ``np.digitize`` to categorise ``t_value`` into
        discrete labels (defaults to ``[-10.0, 12.0]``).
    """

    def __init__(
        self,
        windows: list[int] | int | None = None,
        bins: list[float] | np.ndarray | None = None,
    ):
        if windows is None:
            windows = [5, 10, 20, 40, 80, 120]
        if bins is None:
            bins = [-10.0, 12.0]
        if isinstance(windows, int):
            self.windows = [windows]
        else:
            self.windows = list(windows)
        self.bins = list(bins) if isinstance(bins, list) else bins

    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
        """
        Compute digitised Trend Scanning labels and horizons for a ticker.

        Parameters
        ----------
        ticker_df : pd.DataFrame
            Single-asset DataFrame containing ``price_col``.
        price_col : str, default "Close"
            Price column scanned across look-forward OLS windows.

        Returns
        -------
        pd.DataFrame
            DataFrame containing ``'t_value'``, ``'t1'``, and digitised ``'label'``.
        """
        prices = ticker_df[price_col]

        labels_df = trend_scanning(series=prices, windows=self.windows)

        # Categorise 't_value' into 'label' for standardisation while retaining 't_value'
        if "t_value" in labels_df.columns:
            t_vals = labels_df["t_value"]
            valid = t_vals.notna()
            labels_df["label"] = np.nan
            if valid.any():
                labels_df.loc[valid, "label"] = np.digitize(
                    t_vals.loc[valid].values, self.bins
                ).astype(float)

        return labels_df

    def generate_weights(
        self,
        t1: pd.Series,
        returns: pd.Series | None = None,
        bar_index: pd.Index | None = None,
    ) -> pd.Series:
        """
        Calculate half-open ``(t0, t1]`` sample uniqueness weights.

        Parameters
        ----------
        t1 : pd.Series
            Resolution timestamps indexed by event entry timestamp ``t0``.
        returns : pd.Series or None, default None
            Optional returns series used for return-magnitude weighting.
        bar_index : pd.Index or None, default None
            Optional continuous price bar index.

        Returns
        -------
        pd.Series
            UTC-indexed sample weights.
        """
        return get_sample_weights(t1=t1, returns=returns, bar_index=bar_index)
