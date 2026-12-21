# FinML Diagnostics (`pyquantflow.diagnostics`)

`pyquantflow.diagnostics` provides pure, side-effect-free statistical and Plotly visual diagnostics without monkey-patching any core classes. Every plotting helper returns an immutable `DiagnosticResult(figure, metadata, warnings)` container suitable for interactive notebooks, dashboards, or automated assertions.

Available diagnostics span CUSUM event overlays (`plot_cusum_events`, `plot_multi_asset_events`), sample concurrency and Kish's effective sample size (`plot_sample_concurrency`), Triple-Barrier trajectories (`plot_barrier_trajectories`), purged CV split/drift audits (`plot_cv_splits`, `plot_fold_feature_drift`), feature stationarity and down-sampling shift (`plot_stationarity_profile`, `plot_downsampling_shift`), hierarchical feature clusters (`plot_feature_clusters`), meta-label entropy and precision-recall (`plot_meta_label_entropy`, `plot_meta_label_precision_recall`), SADF explosive regimes (`plot_sadf_regimes`), and CSCV Probability of Backtest Overfitting (`compute_pbo`, `plot_cpcv_paths`).

## Working Example

```python
import numpy as np
import pandas as pd

from pyquantflow.data.labels import get_cusum_events, get_sample_weights
from pyquantflow.diagnostics import (
    compute_pbo,
    plot_cpcv_paths,
    plot_cusum_events,
    plot_sample_concurrency,
)

rng = np.random.default_rng(7)
dates = pd.date_range("2023-01-01", periods=120, freq="1D", tz="UTC")
close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=120)))
df = pd.DataFrame({"Close": close}, index=dates)

# 1. CUSUM event overlay diagnostic
rets = df["Close"].pct_change()
events = get_cusum_events(rets, threshold=0.025)
cusum_diag = plot_cusum_events(df, price_col="Close", events=events, ticker="SYN")

# 2. Half-open (t0, t1] sample concurrency & Kish's N_eff diagnostic
t1 = pd.Series(dates[:-5] + pd.Timedelta(days=5), index=dates[:-5], name="t1")
weights = get_sample_weights(t1, bar_index=dates)
conc_diag = plot_sample_concurrency(t1, weight_series=weights, bar_index=dates)

# 3. CSCV Probability of Backtest Overfitting across candidate strategies
returns_matrix = rng.normal(0.0005, 0.01, size=(120, 6))
pbo, rank_dist, pbo_matrix, logits = compute_pbo(returns_matrix, n_splits=6)
returns_df = pd.DataFrame(
    returns_matrix,
    index=dates,
    columns=[f"strat_{i}" for i in range(6)],
)
cpcv_diag = plot_cpcv_paths(returns_df, benchmark_sharpe=0.0)

print("CUSUM events:", cusum_diag.metadata["n_events"])
print("Concurrency metadata keys:", sorted(conc_diag.metadata.keys()))
print(f"CSCV PBO: {pbo:.2%} (logits shape={logits.shape})")
print("CPCV metadata PBO:", round(cpcv_diag.metadata["pbo_estimate"], 4))
```

## API Reference

::: pyquantflow.diagnostics
