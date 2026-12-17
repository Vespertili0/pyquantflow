"""
Canonical shared defaults for pyquantflow.

Centralising these constants eliminates drift across labelling, feature
engineering, stationarity screening, and diagnostic modules. All exported
constants are immutable to prevent accidental cross-module mutation.
"""

from __future__ import annotations

import numpy as np

# Fractional Differentiation (FFD) canonical defaults
DEFAULT_FFD_THRES: float = 1e-4
DEFAULT_FFD_SIGNIFICANCE_LEVEL: float = 0.05
DEFAULT_FFD_D_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(21))

# Volatility estimation & rolling normalisation canonical spans
DEFAULT_VOLATILITY_SPAN: int = 100
DEFAULT_DIAGNOSTIC_VOLATILITY_SPAN: int = 20
DEFAULT_ROLLING_Z_WINDOW: int = 20

# Panel MultiIndex canonical level names
DEFAULT_DATETIME_LEVEL: str = "datetime"
DEFAULT_TICKER_LEVEL: str = "ticker"

# Reserved metadata column names that must never leak into feature matrices X
RESERVED_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "label",
        "t1",
        "tbl_return",
        "weight",
        "sample_weight",
    }
)


def default_ffd_d_grid() -> np.ndarray:
    """Return a fresh NumPy array copy of the canonical FFD differencing grid."""
    return np.array(DEFAULT_FFD_D_GRID, dtype=np.float64)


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
    "default_ffd_d_grid",
]
