# Core Contracts & Panel Primitives (`pyquantflow.core`)

`pyquantflow.core` defines the pure, side-effect-free data contracts, UTC multi-asset panel primitives, and canonical defaults shared across every layer of `pyquantflow`. Importing `pyquantflow.core` never triggers JAX, scikit-learn, SQLite, or network imports.

By separating feature matrices (`X`) from targets (`y`), horizon bounds (`t1`), sample weights (`sample_weight`), and explicit label schemas (`LabelSchema`), `QuantDataset` and `TrainTestSplit` prevent metadata leakage and catch temporal or horizon overlap at construction time.

## Working Example

```python
import pandas as pd

from pyquantflow.core import (
    DEFAULT_FFD_THRES,
    LabelSchema,
    QuantDataset,
    TrainTestSplit,
    apply_by_ticker,
    normalise_utc_index,
    slice_purged_train,
)

# Build a mixed-timezone MultiIndex panel
raw_dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="America/New_York")
index = pd.MultiIndex.from_product(
    [raw_dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
)
panel = pd.DataFrame(
    {
        "feat_price": range(20),
        "label": [0, 1, 2, 1, 0, 2, 1, 1, 0, 2] * 2,
        "weight": [1.0] * 20,
    },
    index=index,
)
panel = normalise_utc_index(panel)
panel["t1"] = panel.index.get_level_values("datetime") + pd.Timedelta(days=2)

# Per-ticker rolling mean without cross-ticker bleed
panel["feat_ma3"] = apply_by_ticker(
    panel["feat_price"], lambda s: s.rolling(3, min_periods=1).mean()
)

# Chronological split purging any training row whose t1 reaches cutoff_date
cutoff = panel.index.get_level_values("datetime").unique()[6]
train_df, test_df = slice_purged_train(panel, cutoff_date=cutoff, t1_col="t1")

train_ds = QuantDataset.from_dataframe(
    train_df,
    feature_cols=["feat_price", "feat_ma3"],
    target_col="label",
    t1_col="t1",
    weight_col="weight",
    label_schema=LabelSchema.ORDINAL_TERNARY,
)
test_ds = QuantDataset.from_dataframe(
    test_df,
    feature_cols=["feat_price", "feat_ma3"],
    target_col="label",
    t1_col="t1",
    weight_col="weight",
    label_schema=LabelSchema.ORDINAL_TERNARY,
)
split = TrainTestSplit(train=train_ds, test=test_ds, cutoff_date=cutoff)
print(
    f"Train: {split.train.n_samples}, Test: {split.test.n_samples}, "
    f"FFD thres: {DEFAULT_FFD_THRES}"
)
```

## API Reference

::: pyquantflow.core.dataset

::: pyquantflow.core.panel

::: pyquantflow.core.defaults
