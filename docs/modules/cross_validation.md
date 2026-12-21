# Purged Cross-Validation (`pyquantflow.model.cross_validation`)

`pyquantflow.model.cross_validation` provides scikit-learn-compatible temporal cross-validators designed for overlapping financial labels and multi-asset `MultiIndex` panels:

- **`PurgedKFoldCV`**: partitions unique timestamps into contiguous test blocks, purges training observations whose `[t0, t1]` interval intersects the test fold's `[test_min, effective_test_max]`, and embargoes `ceil(n_unique * embargo_pct)` unique timestamps strictly after `effective_test_max`.
- **`CombinatorialPurgedKFold`**: evaluates all `C(n_splits, n_test_splits)` temporal test-block combinations with discrete `purge_limit`, `embargo_limit`, and horizon-overlap purging.

Both splitters accept per-call `t1=...` overrides in `split()` without mutating `self.t1`, keeping cross-sectional dates intact across all tickers.

## Working Example

```python
import pandas as pd

from pyquantflow.model.cross_validation import (
    CombinatorialPurgedKFold,
    PurgedKFoldCV,
)

dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
index = pd.MultiIndex.from_product(
    [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
)
X = pd.DataFrame({"f1": range(len(index))}, index=index)
y = pd.Series([0, 1] * (len(index) // 2), index=index)
t1 = pd.Series(
    index.get_level_values("datetime") + pd.Timedelta(days=2),
    index=index,
    name="t1",
)

pkf = PurgedKFoldCV(n_splits=4, embargo_pct=0.05)
print("PurgedKFoldCV splits:", pkf.get_n_splits(X))
for fold, (train_idx, test_idx) in enumerate(pkf.split(X, y, t1=t1)):
    print(f"  Fold {fold}: train={len(train_idx)}, test={len(test_idx)}")

cpkf = CombinatorialPurgedKFold(
    n_splits=5,
    n_test_splits=2,
    purge_limit=1,
    embargo_limit=1,
)
print("CombinatorialPurgedKFold splits:", cpkf.get_n_splits(X))
first_train, first_test = next(cpkf.split(X, y, t1=t1))
print(f"  First combo: train={len(first_train)}, test={len(first_test)}")
```

## API Reference

::: pyquantflow.model.cross_validation
    options:
      members:
        - PurgedKFoldCV
        - CombinatorialPurgedKFold
