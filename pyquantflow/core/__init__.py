"""
Core typed contracts, panel primitives, and canonical defaults for pyquantflow.

This package is strictly pure and free of import-time side effects.
"""

from .dataset import LabelSchema, QuantDataset, TrainTestSplit
from .defaults import (
    DEFAULT_DATETIME_LEVEL,
    DEFAULT_DIAGNOSTIC_VOLATILITY_SPAN,
    DEFAULT_FFD_D_GRID,
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
    DEFAULT_ROLLING_Z_WINDOW,
    DEFAULT_TICKER_LEVEL,
    DEFAULT_VOLATILITY_SPAN,
    RESERVED_METADATA_COLUMNS,
    default_ffd_d_grid,
)
from .panel import (
    align_t1_to_X,
    apply_by_ticker,
    normalise_utc_index,
    normalise_utc_timestamp,
    normalise_utc_timestamps,
    slice_purged_train,
)

__all__ = [
    "DEFAULT_DATETIME_LEVEL",
    "DEFAULT_DIAGNOSTIC_VOLATILITY_SPAN",
    "DEFAULT_FFD_D_GRID",
    "DEFAULT_FFD_SIGNIFICANCE_LEVEL",
    "DEFAULT_FFD_THRES",
    "DEFAULT_ROLLING_Z_WINDOW",
    "DEFAULT_TICKER_LEVEL",
    "DEFAULT_VOLATILITY_SPAN",
    "RESERVED_METADATA_COLUMNS",
    "LabelSchema",
    "QuantDataset",
    "TrainTestSplit",
    "align_t1_to_X",
    "apply_by_ticker",
    "default_ffd_d_grid",
    "normalise_utc_index",
    "normalise_utc_timestamp",
    "normalise_utc_timestamps",
    "slice_purged_train",
]
