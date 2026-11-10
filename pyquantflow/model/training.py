from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import BaseCrossValidator


class HyperparameterOptimiser:
    """
    A factory class to manage Optuna studies for Sklearn model development.
    Supports stopping early (Pruning) if cross-validation folds perform poorly.
    """

    def __init__(
        self,
        study_name: str,
        storage_uri: str | None = None,
        direction: str = "maximize",
        sampler: optuna.samplers.BaseSampler | None = None,
    ):
        """
        Args:
            study_name: Unique identifier for the study.
            storage_uri: SQL connection string for persistence.
            direction: 'maximize' or 'minimize'.
        """
        self.study_name = study_name
        self.storage_uri = storage_uri
        self.direction = direction
        self.sampler = sampler or optuna.samplers.TPESampler(seed=42)

        # Initialize the study as a class attribute immediately
        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage_uri,
            direction=self.direction,
            load_if_exists=True,
            sampler=self.sampler,
        )

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | pd.DataFrame,
        features: list[str],
        model_factory: Callable[[optuna.Trial], Any],
        cv: BaseCrossValidator,
        weight_col: str | None = None,
        t1_col: str | None = None,
        metric: Callable = f1_score,
        n_trials: int = 50,
        timeout: int | None = None,
        metric_kwargs: dict | None = None,
        needs_proba: bool = False,
        balance_classes: bool = True,
    ) -> optuna.Study:
        """
        Executes the optimization loop using the existing self.study attribute.

        Args:
            X, y: Training data (X must be a pandas DataFrame containing features & metadata).
            features: List of column names in X to strictly use as training features.
            model_factory: Function taking a 'trial' returning an un-fitted sklearn estimator.
            cv: Sklearn-compatible CV splitter.
            weight_col: Optional column name for sample weights.
            t1_col: Optional column name for event end times (purging metadata).
            metric: Scoring function (y_true, y_pred) -> float.
            needs_proba: If True, calls model.predict_proba() and uses the
                positive-class column for binary classifiers, instead of model.predict().
            balance_classes: If True, dynamically scales sample weights by inverse class frequencies in the training fold.
        """
        metric_kwargs = metric_kwargs or {}

        if t1_col is not None and hasattr(cv, "t1") and cv.t1 is None:
            cv.t1 = t1_col

        # Define optuna objective function
        def objective(trial: optuna.Trial):
            model = model_factory(trial)
            fold_scores = []

            # Loop over CV splits using the Numpy arrays
            for step, (train_idx, val_idx) in enumerate(cv.split(X, y)):
                # Slice entire rows to capture metadata
                X_train_fold = X.iloc[train_idx]
                X_val_fold = X.iloc[val_idx]

                y_train_fold = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]
                y_val_fold = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]

                fit_params = {}
                sample_weight = None

                if weight_col and weight_col in X_train_fold.columns:
                    sample_weight = X_train_fold[weight_col].values.copy()

                if balance_classes:
                    from sklearn.utils.class_weight import compute_sample_weight

                    y_array = np.ravel(y_train_fold)
                    class_weights = compute_sample_weight("balanced", y_array)

                    if sample_weight is not None:
                        sample_weight = sample_weight * class_weights
                    else:
                        sample_weight = class_weights

                if sample_weight is not None:
                    if sample_weight.sum() > 0:
                        sample_weight = sample_weight / sample_weight.mean()

                    # Extract final step name if pipeline, else just use sample_weight
                    if hasattr(model, "steps"):
                        final_step_name = model.steps[-1][0]
                        fit_params[f"{final_step_name}__sample_weight"] = sample_weight
                    else:
                        fit_params["sample_weight"] = sample_weight

                # Isolate pure features for fitting and predicting
                X_train_features = X_train_fold[features]
                X_val_features = X_val_fold[features]

                model.fit(X_train_features, y_train_fold, **fit_params)

                # Predict logic
                if needs_proba and hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_val_features)
                    preds = proba[:, 1] if proba.shape[1] == 2 else proba
                else:
                    preds = model.predict(X_val_features)

                # Score
                score_kwargs = dict(metric_kwargs)
                if weight_col and weight_col in X_val_fold.columns:
                    val_sw = X_val_fold[weight_col].values
                    try:
                        import inspect

                        sig = inspect.signature(metric)
                        if "sample_weight" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in sig.parameters.values()
                        ):
                            score_kwargs["sample_weight"] = val_sw
                            score = metric(y_val_fold, preds, **score_kwargs)
                        else:
                            score = metric(y_val_fold, preds, **score_kwargs)
                    except (TypeError, ValueError):
                        score = metric(y_val_fold, preds, **metric_kwargs)
                else:
                    score = metric(y_val_fold, preds, **score_kwargs)

                fold_scores.append(score)

                # Report & Prune based on mean of current folds (or simply current fold)
                # Reporting the running average gives a smoother pruning curve
                trial.report(np.mean(fold_scores), step=step)

                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            return np.mean(fold_scores)

        # Optimise the existing study object
        self.study.optimize(objective, n_trials=n_trials, timeout=timeout)

        return self.study
