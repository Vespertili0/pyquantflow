# Training, Manager & Classifiers (`pyquantflow.model`)

This layer handles Optuna hyperparameter tuning (`HyperparameterOptimiser`), full model lifecycle orchestration with MLflow/`skops` registration (`ClassifierEngine`, `PipelineResult`), two-stage meta-label derivation (`derive_meta_labels`), inference-only meta-model composition (`PrimarySecondaryClassifier`), and rules-based regime baselines (`IchimokuBaselineClassifier`).

Both `HyperparameterOptimiser.run()` and `ClassifierEngine.run_pipeline()` accept immutable `QuantDataset` / `TrainTestSplit` contracts and route `t1` horizons per call without mutating the cross-validator. `PrimarySecondaryClassifier` intentionally omits `.fit()` so Stage 1 and Stage 2 models are always trained separately using purged out-of-fold predictions.

## Working Example

```python
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.core import LabelSchema, QuantDataset, TrainTestSplit
from pyquantflow.model.classifier import (
    IchimokuBaselineClassifier,
    PrimarySecondaryClassifier,
    derive_meta_labels,
)
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.manager import ClassifierEngine
from pyquantflow.model.training import HyperparameterOptimiser

optuna.logging.set_verbosity(optuna.logging.WARNING)

rng = np.random.default_rng(42)
n = 120
dates = pd.date_range("2023-01-01", periods=n, freq="1D", tz="UTC")
X_df = pd.DataFrame(
    {
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "ichimoku_regime": rng.integers(0, 2, size=n),
    },
    index=dates,
)
y_primary = pd.Series(
    (X_df["f1"] + rng.normal(0, 0.5, size=n) > 0).astype(int),
    index=dates,
    name="label",
)
t1 = pd.Series(dates + pd.Timedelta(days=1), index=dates, name="t1")
weights = pd.Series(1.0, index=dates, name="weight")

cutoff = dates[85]
tr_mask = t1 < cutoff
te_mask = dates >= cutoff

split_s1 = TrainTestSplit(
    train=QuantDataset(
        X=X_df.loc[tr_mask, ["f1", "f2"]],
        y=y_primary.loc[tr_mask],
        t1=t1.loc[tr_mask],
        sample_weight=weights.loc[tr_mask],
        label_schema=LabelSchema.BINARY,
    ),
    test=QuantDataset(
        X=X_df.loc[te_mask, ["f1", "f2"]],
        y=y_primary.loc[te_mask],
        t1=t1.loc[te_mask],
        sample_weight=weights.loc[te_mask],
        label_schema=LabelSchema.BINARY,
    ),
    cutoff_date=cutoff,
)

cv = PurgedKFoldCV(n_splits=3, embargo_pct=0.01)

with tempfile.TemporaryDirectory() as tmpdir:
    prev_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{Path(tmpdir) / 'mlflow.db'}")
    try:
        # Stage 1: Primary classifier tuned with Optuna and logged to MLflow
        engine_s1 = ClassifierEngine(
            optimiser=HyperparameterOptimiser(
                study_name="stage1_doc", direction="minimize"
            )
        )
        res_s1 = engine_s1.run_pipeline(
            split_s1,
            model_factory=lambda trial: DecisionTreeClassifier(
                max_depth=trial.suggest_int("max_depth", 2, 4),
                random_state=42,
            ),
            cv=cv,
            metric=log_loss,
            metric_kwargs={"labels": [0, 1]},
            needs_proba=True,
            n_trials=3,
        )

        # Stage 2: Derive binary meta-labels from out-of-fold primary predictions
        oof_preds = cross_val_predict(
            DecisionTreeClassifier(**res_s1.best_params, random_state=42),
            split_s1.train.X,
            split_s1.train.y,
            cv=list(cv.split(split_s1.train.X, split_s1.train.y, t1=split_s1.train.t1)),
        )
        meta_y = derive_meta_labels(oof_preds, split_s1.train.y, LabelSchema.BINARY)
        oof_proba = np.column_stack([1.0 - oof_preds, oof_preds]).clip(1e-6, 1 - 1e-6)
        sec_X = split_s1.train.X[["f2"]].copy()
        sec_X["primary_pred"] = oof_preds
        sec_X["primary_entropy"] = -(oof_proba * np.log(oof_proba)).sum(axis=1)
        sec_model = DecisionTreeClassifier(max_depth=2, random_state=42).fit(
            sec_X, meta_y
        )
    finally:
        mlflow.set_tracking_uri(prev_uri)

# Inference-only combiner
meta_clf = PrimarySecondaryClassifier(
    primary_model=res_s1.best_estimator,
    secondary_model=sec_model,
    primary_features=["f1", "f2"],
    secondary_features=["f2"],
    label_schema=LabelSchema.BINARY,
)
signals = meta_clf.transform(split_s1.test)

# Stateless Ichimoku baseline
baseline = IchimokuBaselineClassifier(regime_col="ichimoku_regime").fit(
    X_df.loc[tr_mask], y_primary.loc[tr_mask]
)
print("Primary val log_loss:", round(res_s1.validation_metrics["log_loss"], 4))
print("Meta decisions:", signals["final_decision"].value_counts().to_dict())
print("Baseline test preds shape:", baseline.predict(X_df.loc[te_mask]).shape)
```

## API Reference

::: pyquantflow.model.training
    options:
      members:
        - HyperparameterOptimiser

::: pyquantflow.model.manager
    options:
      members:
        - ClassifierEngine
        - PipelineResult
        - BaseModelEngine

::: pyquantflow.model.classifier
    options:
      members:
        - derive_meta_labels
        - PrimarySecondaryClassifier
        - IchimokuBaselineClassifier
        - BaseQuantClassifier
