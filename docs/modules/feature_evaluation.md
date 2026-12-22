# Feature Evaluation — Dual-Gate (`pyquantflow.model.feature_evaluation`)

`pyquantflow.model.feature_evaluation` implements the decomposed Dual-Gate screening protocol:

- **Gate 1 (`StationaryTransformer`, `FeatureEvaluator.fit_transform_features`)**: fits ADF-screened Fractional Differentiation (`d*`) and causal rolling z-score standardisation strictly before `cutoff_date`, pruning constant or memory-depleted features whose Fisher-z aggregated `|ACF1|` fails `memory_threshold`.
- **Gate 2 (`FeatureClusterer`, `ImportanceEvaluator`, `FeatureEvaluator.evaluate_importance`)**: clusters features hierarchically inside each purged cross-validation fold (using correlation or `tsfeatures` meta-features) and measures out-of-sample Clustered MDA and SFI importance per macro-regime.

## Working Example

```python
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.feature_evaluation import FeatureEvaluator

rng = np.random.default_rng(42)
n_bars = 120
dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
frames: list[pd.DataFrame] = []
for idx, ticker in enumerate(("SYN_A", "SYN_B")):
    t = np.arange(n_bars, dtype=np.float64)
    sig_mom = np.cumsum(
        0.05 * np.sin(2.0 * np.pi * t / 18.0 + idx) + rng.normal(0, 0.02, n_bars)
    )
    sig_mr = np.zeros(n_bars)
    eps = rng.normal(0, 0.5, n_bars)
    for k in range(1, n_bars):
        sig_mr[k] = -0.65 * sig_mr[k - 1] + eps[k]
    labels = ((sig_mr + rng.normal(0, 0.3, n_bars)) > 0).astype(int)
    df_tk = pd.DataFrame(
        {
            "sig_mom": sig_mom,
            "sig_mr": sig_mr,
            "const_noise": np.full(n_bars, 42.0),
            "raw_range": rng.uniform(0.01, 0.03, n_bars),
            "label": labels,
            "weight": np.ones(n_bars),
            "t1": dates + pd.Timedelta(days=2),
            "ticker": ticker,
        },
        index=dates,
    )
    df_tk.index.name = "datetime"
    frames.append(df_tk.reset_index().set_index(["datetime", "ticker"]))

panel = pd.concat(frames).sort_index()
cutoff = dates[90]

evaluator = FeatureEvaluator(
    features=["sig_mom", "sig_mr", "const_noise"],
    raw_features=["raw_range"],
    target_col="label",
    weight_col="weight",
    t1_col="t1",
    cv=PurgedKFoldCV(n_splits=3, t1="t1", embargo_pct=0.01),
    ffd_thres=1e-2,
    rolling_z_window=10,
    memory_threshold=0.05,
    random_state=42,
)

transformed = evaluator.fit_transform_features(panel, cutoff_date=cutoff.isoformat())
train_part = transformed.loc[transformed["t1"] < cutoff].dropna()
importance = evaluator.evaluate_importance(
    df=train_part,
    estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
    metric=log_loss,
    metric_kwargs={"labels": [0, 1]},
    needs_proba=True,
    greater_is_better=False,
)
first_regime = next(iter(importance))
print("Surviving features:", evaluator.selected_features_)
print(importance[first_regime]["MDA"])
```

## API Reference

::: pyquantflow.model.feature_evaluation.evaluator
    options:
      members:
        - FeatureEvaluator

::: pyquantflow.model.feature_evaluation.stationarity
    options:
      members:
        - StationaryTransformer

::: pyquantflow.model.feature_evaluation.clustering
    options:
      members:
        - FeatureClusterer

::: pyquantflow.model.feature_evaluation.importance
    options:
      members:
        - ImportanceEvaluator
