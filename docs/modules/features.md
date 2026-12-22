# Features & Microstructure (`pyquantflow.data.features`, `utils`, `sk_transformers`)

This subsystem provides TA-Lib-style technical, volatility, microstructure, and orthogonal alpha indicators alongside pandas panel utilities (`pipe_indicator`, `align_and_ffill_multiasset`), scikit-learn transformers (`FractionalDiffTransformer`, `GSADFTransformer`), forward-looking labeller wrappers (`TrendScanningTransformer`, `TripleBarrierLabeler`), and the `DualGatePipelineFactory` synchronising continuous features with discrete events.

Every indicator preserves input length with `np.nan` cold-start padding and isolates `MultiIndex` panels per ticker via `apply_by_ticker` so rolling windows never bleed across assets. JAX-accelerated kernels (`get_sadf_jax`, `SADF_JAX`) run inside local `jax.enable_x64()` contexts without mutating global JAX state.

## Working Example

```python
import numpy as np
import pandas as pd

from pyquantflow.data.features.indicator import (
    FRACTIONAL_DIFF,
    ICHIMOKU,
    ROGERSATCHELL,
    SADF_JAX,
)
from pyquantflow.data.features.microstructure import CORWIN_SCHULTZ, ROLL_MEASURE
from pyquantflow.data.sk_transformers import FractionalDiffTransformer
from pyquantflow.data.utils import pipe_indicator

rng = np.random.default_rng(7)
dates = pd.date_range("2023-01-01", periods=120, freq="1D", tz="UTC")
close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=120)))
open_p = np.roll(close, 1)
open_p[0] = close[0]
df = pd.DataFrame(
    {
        "Open": open_p,
        "High": np.maximum(open_p, close) * 1.012,
        "Low": np.minimum(open_p, close) * 0.988,
        "Close": close,
        "Volume": rng.uniform(5_000, 30_000, size=120),
    },
    index=dates,
)

enriched = (
    df.pipe(
        pipe_indicator,
        indicator=ICHIMOKU,
        input_map={"high": "High", "low": "Low", "close": "Close"},
        output_names=[
            "Tenkan",
            "Kijun",
            "SpanA",
            "SpanB",
            "SpanA_Live",
            "SpanB_Live",
            None,
        ],
    )
    .pipe(
        pipe_indicator,
        indicator=ROGERSATCHELL,
        input_map={"high": "High", "low": "Low", "open": "Open", "close": "Close"},
        output_names="RS_Vol_20",
        timeperiod=20,
    )
    .pipe(
        pipe_indicator,
        indicator=FRACTIONAL_DIFF,
        input_map=["Close"],
        output_names="Close_FFD",
        d=0.4,
        thres=1e-2,
    )
    .pipe(
        pipe_indicator,
        indicator=SADF_JAX,
        input_map=["Close"],
        output_names="Close_SADF",
        min_length=20,
    )
    .pipe(
        pipe_indicator,
        indicator=CORWIN_SCHULTZ,
        input_map={"high": "High", "low": "Low"},
        output_names="CS_Spread",
        window=10,
    )
    .pipe(
        pipe_indicator,
        indicator=ROLL_MEASURE,
        input_map=["Close"],
        output_names="Roll_Spread",
        window=10,
    )
)

ffd_sklearn = FractionalDiffTransformer(d=0.4, thres=1e-2).fit_transform(df[["Close"]])
print("Enriched columns:", list(enriched.columns))
print("Non-null FFD rows:", int(ffd_sklearn["Close"].notna().sum()))
```

## API Reference

::: pyquantflow.data.features.indicator

::: pyquantflow.data.features.fractional_differentiation
    options:
      members:
        - adf_screened_ffd
        - frac_diff_ffd

::: pyquantflow.data.features.sadf
    options:
      members:
        - get_sadf_jax

::: pyquantflow.data.features.microstructure
    options:
      members:
        - ROLL_MEASURE
        - CORWIN_SCHULTZ

::: pyquantflow.data.features.dualgatepipeline
    options:
      members:
        - DualGatePipelineFactory

::: pyquantflow.data.utils

::: pyquantflow.data.sk_transformers
    options:
      members:
        - DEFAULT_TREND_SCANNING_WINDOWS
        - FractionalDiffTransformer
        - TrendScanningTransformer
        - GSADFTransformer
        - TripleBarrierLabeler
