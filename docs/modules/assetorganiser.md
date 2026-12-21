# Asset Organiser (`pyquantflow.data.assetorganiser`)

`AssetOrganiser` orchestrates the multi-asset panel lifecycle through explicit `PipelineStage` transitions (`UNPREPARED` → `PREPARED` → `LABELLED` → `DOWNSAMPLED` → `WEIGHTED`), coordinating `PanelBuilder`, `EventFilter`, and `LabelPipeline`.

It enforces UTC normalisation, purged chronological splitting (`t1 < cutoff_date`), leak-free purged out-of-fold primary prediction bridging (`add_model_predictions`), Ichimoku Cloud regime tagging (`apply_ichimoku_regime`), and validated `TrainTestSplit` payload construction (`get_classifierengine_payload`). `PipelineDataOrganiser` is retained solely as a deprecated thin wrapper.

## Working Example

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.core import LabelSchema
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels import TripleBarrierLabelFactory
from pyquantflow.model.cross_validation import PurgedKFoldCV

rng = np.random.default_rng(9)
dates = pd.date_range("2023-01-01", periods=150, freq="1D", tz="UTC")
data_map: dict[str, pd.DataFrame] = {}
for idx, ticker in enumerate(("AAA", "BBB")):
    rets = (
        0.0005 + 0.01 * np.sin(np.arange(150) / 12.0 + idx) + rng.normal(0, 0.01, 150)
    )
    close = 100.0 * np.exp(np.cumsum(rets))
    data_map[ticker] = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.uniform(1_000, 10_000, 150),
            "ret_1d": pd.Series(rets, index=dates),
        },
        index=dates,
    )

organiser = AssetOrganiser(
    data_map=data_map,
    cutoff_date=dates[105],
    target_features=["label"],
    label_factory=TripleBarrierLabelFactory(
        pt_mult=1.5, sl_mult=1.5, horizon=4, vol_span=10
    ),
)
organiser.prepare_multi_asset_frame()
alphas = organiser.build_learning_pipeline(
    target_events_train=40,
    filter_col="Close",
    price_col="Close",
    span=15,
)
organiser.add_model_predictions(
    model=DecisionTreeClassifier(max_depth=3, random_state=42),
    features=["ret_1d", "Volume"],
    prefix="primary",
    cv=PurgedKFoldCV(n_splits=3, embargo_pct=0.01),
    target_col="label",
    t1_col="t1",
    weight_col="weight",
)
split = organiser.get_classifierengine_payload(
    features=["ret_1d", "Volume", "primary_entropy"],
    label_schema=LabelSchema.ORDINAL_TERNARY,
)
print(
    f"Stage: {organiser.stage.value}, Alphas: {alphas}, "
    f"Train: {split.train.n_samples}, Test: {split.test.n_samples}"
)
```

## API Reference

::: pyquantflow.data.assetorganiser
    options:
      members:
        - AssetOrganiser
        - PipelineStage
        - PanelBuilder
        - EventFilter
        - LabelPipeline

::: pyquantflow.data.pipelinedataorganiser
    options:
      members:
        - PipelineDataOrganiser
