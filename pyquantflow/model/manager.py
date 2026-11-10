import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import BaseCrossValidator

try:
    import mlflow
    from mlflow.models import infer_signature
except ImportError:
    mlflow = None
    logging.getLogger(__name__).warning("mlflow not found")

from pyquantflow.model.training import HyperparameterOptimiser

logger = logging.getLogger(__name__)


class BaseModelEngine(ABC):
    """
    Abstract base class for model lifecycle management.
    Enforces a structure for validation and registration.
    """

    @abstractmethod
    def validate(
        self,
        model: Any,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        metric: Callable,
        sample_weight: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Validate the model on a hold-out set.
        Should return a dictionary of metrics.
        """

    @abstractmethod
    def register_mlflow_evaluation(
        self,
        model: Any,
        params: dict[str, Any],
        metrics: dict[str, float],
        experiment_name: str | None = None,
        run_name: str | None = None,
    ) -> None:
        """
        Register the model, parameters, and metrics to a tracking server (e.g. MLflow).
        """


class ClassifierEngine(BaseModelEngine):
    """
    Orchestrates the full ML pipeline:
    1. Hyperparameter Optimization (via HyperparameterOptimiser)
    2. Re-training best model on full training set
    3. Evaluation on hold-out test set
    4. Optional MLflow registration
    """

    def __init__(self, optimiser: HyperparameterOptimiser):
        self.optimiser = optimiser
        self.best_estimator_ = None

    def validate(
        self,
        model: Any,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        metric: Callable = f1_score,
        metric_kwargs: dict | None = None,
        needs_proba: bool = False,
        sample_weight: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Computes the metric score on X, y.
        """
        metric_kwargs = metric_kwargs or {}

        # Ensure model is fitted (assumed to be done by caller or prior step)
        # We try to handle proba if the metric suggests it, similar to training.py
        if needs_proba and hasattr(model, "predict_proba"):
            preds = model.predict_proba(X)
            # Handle binary classification if needed
            if preds.ndim > 1 and preds.shape[1] == 2:
                preds = preds[:, 1]
        else:
            preds = model.predict(X)

        score_kwargs = dict(metric_kwargs)
        if sample_weight is not None:
            try:
                import inspect

                sig = inspect.signature(metric)
                if "sample_weight" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                ):
                    score_kwargs["sample_weight"] = sample_weight
                score = metric(y, preds, **score_kwargs)
            except (TypeError, ValueError):
                score = metric(y, preds, **metric_kwargs)
        else:
            score = metric(y, preds, **score_kwargs)

        return {metric.__name__: score}

    def register_mlflow_evaluation(
        self,
        model: Any,
        params: dict[str, Any],
        metrics: dict[str, float],
        experiment_name: str | None = None,
        run_name: str | None = None,
        X: pd.DataFrame | np.ndarray | None = None,
        y: pd.Series | np.ndarray | None = None,
        tags: dict[str, str] | None = None,
        evaluator_config: dict | None = None,
        skops_trusted_types: list[str] | None = None,
    ) -> None:
        """
        Registers to MLflow if available.
        """
        if evaluator_config is None:
            evaluator_config = {
                "log_explainer": True,
                "explainer_type": "exact",
                "average": "weighted",
            }

        if mlflow is None:
            logger.warning("MLflow is not installed. Skipping registration.")
            return

        # Set or create experiment
        if experiment_name:
            mlflow.set_experiment(experiment_name)

        trusted_types = [
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
            "sklearn.tree._tree.Tree",
        ]
        if skops_trusted_types:
            for item in skops_trusted_types:
                if item not in trusted_types:
                    trusted_types.append(item)

        with mlflow.start_run(run_name=run_name):
            # Log model
            signature = infer_signature(X, model.predict(X)) if X is not None else None
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=signature,
                serialization_format="skops",
                skops_trusted_types=trusted_types,
            )
            logger.info(f"Model saved to {model_info.model_uri}")

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if tags is not None:
                mlflow.set_tags(tags)

            # Evaluate against hold-out data when available
            if X is not None and y is not None:
                if isinstance(X, np.ndarray):
                    X_df = pd.DataFrame(X)
                else:
                    X_df = X.copy()
                eval_data = X_df.copy()
                eval_data["label"] = y
                _ = mlflow.models.evaluate(
                    model_info.model_uri,
                    eval_data,
                    targets="label",
                    model_type="classifier",
                    evaluator_config=evaluator_config,
                )

            logger.info("Model registered to MLflow successfully.")
            logger.info(
                f"Model registered to MLflow experiment '{experiment_name}' with run_name '{run_name}'."
            )

    def run_pipeline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series | pd.DataFrame,
        features: list[str],
        model_factory: Callable[[optuna.Trial], Any],
        cv: BaseCrossValidator,
        weight_col: str | None = None,
        t1_col: str | None = None,
        metric: Callable = f1_score,
        n_trials: int = 50,
        timeout: int | None = None,
        metric_kwargs: dict | None = None,
        experiment_name: str | None = None,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        balance_classes: bool = True,
        needs_proba: bool = False,
        skops_trusted_types: list[str] | None = None,
    ) -> None:
        """
        Executes the full pipeline.
        """
        # 1. Run Optimisation
        logger.info("Starting Hyperparameter Optimisation...")
        study = self.optimiser.run(
            X=X_train,
            y=y_train,
            features=features,
            model_factory=model_factory,
            cv=cv,
            weight_col=weight_col,
            t1_col=t1_col,
            metric=metric,
            n_trials=n_trials,
            timeout=timeout,
            metric_kwargs=metric_kwargs,
            balance_classes=balance_classes,
            needs_proba=needs_proba,
        )

        best_params = study.best_params
        best_value = study.best_value
        logger.info(f"Optimisation complete. Best CV Score: {best_value}")
        logger.info(f"Best Params: {best_params}")

        # 2. Re-instantiate the best model using FixedTrial
        # This allows us to use the same logic in model_factory without modification
        logger.info("Re-instantiating best model...")
        fixed_trial = optuna.trial.FixedTrial(best_params)
        self.best_estimator_ = model_factory(fixed_trial)
        if self.best_estimator_ is None:
            raise RuntimeError(
                "Hyperparameter optimization did not produce a best estimator."
            )

        # 3. Fit on ALL training data
        logger.info("Retraining best model on full training set...")
        fit_params = {}
        sample_weight = None
        if weight_col and weight_col in X_train.columns:
            sample_weight = X_train[weight_col].values.copy()

        if balance_classes:
            from sklearn.utils.class_weight import compute_sample_weight

            y_array = np.ravel(y_train)
            class_weights = compute_sample_weight("balanced", y_array)
            if sample_weight is not None:
                sample_weight = sample_weight * class_weights
            else:
                sample_weight = class_weights

        if sample_weight is not None:
            if sample_weight.sum() > 0:
                sample_weight = sample_weight / sample_weight.mean()
            if hasattr(self.best_estimator_, "steps"):
                final_step_name = self.best_estimator_.steps[-1][0]
                fit_params[f"{final_step_name}__sample_weight"] = sample_weight
            else:
                fit_params["sample_weight"] = sample_weight

        self.best_estimator_.fit(X_train[features], y_train, **fit_params)

        # 4. Validate on Hold-out Test Set
        logger.info("Validating on hold-out test set...")
        test_sample_weight = None
        if weight_col and weight_col in X_test.columns:
            test_sample_weight = X_test[weight_col].values

        validation_metrics = self.validate(
            self.best_estimator_,
            X_test[features],
            y_test,
            metric,
            metric_kwargs,
            needs_proba=needs_proba,
            sample_weight=test_sample_weight,
        )
        logger.info(f"Validation Metrics: {validation_metrics}")

        # 5. Register
        logger.info("Attempting MLflow registration...")
        # Combine best params and extra info if needed
        self.register_mlflow_evaluation(
            model=self.best_estimator_,
            params=best_params,
            metrics=validation_metrics,
            experiment_name=experiment_name,
            run_name=run_name,
            X=X_test[features],
            y=y_test,
            tags=tags,
            skops_trusted_types=skops_trusted_types,
        )
