# Labelling, CUSUM & Sample Weights (`pyquantflow.data.labels`)

`pyquantflow.data.labels` implements path-dependent financial labelling, causal structural-break event sampling, and overlap-adjusted sample weighting:

- **Triple-Barrier Labelling** (`TripleBarrierLabelFactory`, `apply_triple_barrier`): geometric SL/TP barriers with intrabar `High`/`Low` evaluation and conservative SL-first tie-breaking.
- **Trend Scanning** (`TrendScanningLabelFactory`, `trend_scanning`): JAX-accelerated OLS slope `t`-statistics recording the true maximum inspected window horizon in `t1`.
- **Symmetric CUSUM** (`get_cusum_events`, `calibrate_cusum_alpha`): CPU and local-float64 JAX grid search calibrated by `"budget"` or effective-sample-size `"uniqueness"`.
- **Sample Weights** (`get_sample_weights`): half-open `(t0, t1]` concurrency uniqueness `u_i` with optional causal return-magnitude scaling.

## Working Example

```python
import numpy as np
import pandas as pd

from pyquantflow.data.labels import (
    TrendScanningLabelFactory,
    TripleBarrierLabelFactory,
    calibrate_cusum_alpha,
    get_cusum_events,
    get_sample_weights,
)

rng = np.random.default_rng(123)
dates = pd.date_range("2023-01-01", periods=100, freq="1D", tz="UTC")
close = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=100)))
df = pd.DataFrame(
    {
        "Open": close,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
    },
    index=dates,
)

# 1. Triple-Barrier labels and half-open (t0, t1] uniqueness weights
tb_factory = TripleBarrierLabelFactory(pt_mult=1.5, sl_mult=1.5, horizon=5, vol_span=10)
tb_labels = tb_factory.generate_labels(df)
weights = get_sample_weights(tb_labels["t1"].dropna(), bar_index=df.index)

# 2. Symmetric CUSUM calibration on differenced returns
returns = df["Close"].pct_change()
alpha = calibrate_cusum_alpha(returns, target_events=25, span=10, objective="budget")
events = get_cusum_events(returns, threshold=alpha * returns.ewm(span=10).std())

# 3. Trend Scanning labels
ts_labels = TrendScanningLabelFactory(windows=[5, 10, 20]).generate_labels(df)

print(f"TB labels: {tb_labels['label'].value_counts().to_dict()}")
print(
    f"CUSUM alpha={alpha:.2f}, events={len(events)}, mean weight={weights.mean():.3f}"
)
print(f"Trend scanning valid rows: {int(ts_labels['t_value'].notna().sum())}")
```

## API Reference

::: pyquantflow.data.labels.factory

::: pyquantflow.data.labels.triple_barrier
    options:
      members:
        - apply_triple_barrier

::: pyquantflow.data.labels.trend_scanning
    options:
      members:
        - trend_scanning

::: pyquantflow.data.labels.cusum
    options:
      members:
        - get_cusum_events
        - calibrate_cusum_alpha

::: pyquantflow.data.labels.sample_weights
    options:
      members:
        - get_sample_weights
