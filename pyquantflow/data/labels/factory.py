from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN

from .sample_weights import get_sample_weights
from .trend_scanning import trend_scanning
from .triple_barrier import apply_triple_barrier


class BaseLabelFactory(ABC):
    """
    Abstract Base Class defining the contract for all labelling and
    sample weighting factories.
    """

    @abstractmethod
    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
        """
        Generates labels and resolution timestamps (t1) from a ticker's DataFrame.

        Parameters
        ----------
        ticker_df : pd.DataFrame
            DataFrame containing the price data and any pre-computed features.
            The index must be a DatetimeIndex.
        price_col : str, default='Close'
            The column name representing the price series.

        Returns
        -------
        pd.DataFrame
            DataFrame containing at least:
            - 'label': The categorical or continuous label.
            - 't1': The timestamp when the label was resolved.
        """

    @abstractmethod
    def generate_weights(
        self,
        t1: pd.Series,
        returns: pd.Series | None = None,
        bar_index: pd.Index | None = None,
    ) -> pd.Series:
        """
        Calculates sample uniqueness or concurrency-adjusted weights.

        Parameters
        ----------
        t1 : pd.Series
            Resolution timestamps (index must be DatetimeIndex).
        returns : pd.Series, optional
            Returns corresponding to the entry timestamps.
        bar_index : pd.Index, optional
            Underlying continuous price bar index for discrete half-open
            ``(t0, t1]`` concurrency calculation.

        Returns
        -------
        pd.Series
            Series of sample weights aligned with the input index.
        """


class TripleBarrierLabelFactory(BaseLabelFactory):
    """
    Concrete factory implementing the Triple Barrier labelling method.
    """

    def __init__(
        self,
        pt_mult: float = 1.0,
        sl_mult: float = 1.0,
        horizon: int = 10,
        vol_span: int = DEFAULT_VOLATILITY_SPAN,
    ):
        """
        Initialises the TripleBarrierLabelFactory.

        Args:
            pt_mult (float): Multiplier for the take-profit barrier.
            sl_mult (float): Multiplier for the stop-loss barrier.
            horizon (int): The maximum number of bars to hold before timeout (vertical barrier).
            vol_span (int): The EWMA span used to calculate dynamic volatility.
        """
        self.pt_mult = pt_mult
        self.sl_mult = sl_mult
        self.horizon = horizon
        self.vol_span = vol_span

    def generate_labels(
        self, ticker_df: pd.DataFrame, price_col: str = "Close"
    ) -> pd.DataFrame:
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
        return get_sample_weights(t1=t1, returns=returns, bar_index=bar_index)


class TrendScanningLabelFactory(BaseLabelFactory):
    """
    Concrete factory implementing the Trend Scanning labelling method.
    """

    def __init__(
        self,
        windows: list[int] | int | None = None,
        bins: list[float] | np.ndarray | None = None,
    ):
        """
        Initialises the TrendScanningLabelFactory.

        Args:
            windows (list | int | None): Look-forward window sizes to scan.
            bins (list | np.ndarray | None): Bin boundaries for np.digitize to categorise trends.
        """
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
        return get_sample_weights(t1=t1, returns=returns, bar_index=bar_index)
