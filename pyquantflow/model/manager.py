"""Model lifecycle orchestration, hold-out validation, and MLflow registration."""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.class_weight import compute_sample_weight

try:
    import mlflow
    from mlflow.models import infer_signature
except ImportError:
    mlflow = None
    logging.getLogger(__name__).warning("mlflow not found")

from pyquantflow.core import QuantDataset, TrainTestSplit
from pyquantflow.model.training import (
    HyperparameterOptimiser,
    _build_sample_weight_fit_params,
    _extract_1d_target,
    _resolve_metric_name,
    _score_with_sample_weight,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    """
    Immutable result container emitted by
    [`ClassifierEngine.run_pipeline`][pyquantflow.model.manager.ClassifierEngine.run_pipeline].

    Attributes
    ----------
    best_estimator : Any
        Estimator re-instantiated with ``best_params`` and fitted on the full
        training set.
    best_params : dict[str, Any]
        Optimal hyperparameters selected by the Optuna study.
    best_cv_score : float
        Cross-validation objective score achieved by ``best_params``.
    validation_metrics : dict[str, float]
        Hold-out test-set evaluation metrics keyed by metric name.
    study : optuna.Study
        Completed Optuna study instance containing trial history.
    """

    best_estimator: Any
    best_params: dict[str, Any]
    best_cv_score: float
    validation_metrics: dict[str, float]
    study: optuna.Study


class BaseModelEngine(ABC):
    """
    Abstract base class for model lifecycle management.

    Enforces a structure for validation and experiment-tracker registration.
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
        """Validate the model on a hold-out set and return a dictionary of metrics."""

    @abstractmethod
    def register_mlflow_evaluation(
        self,
        model: Any,
        params: dict[str, Any],
        metrics: dict[str, float],
        experiment_name: str | None = None,
        run_name: str | None = None,
    ) -> None:
        """Register the model, parameters, and metrics to a tracking server."""


class ClassifierEngine(BaseModelEngine):
    """
    Orchestrates the full ML pipeline:

    1. Hyperparameter optimisation via
       [`HyperparameterOptimiser`][pyquantflow.model.training.HyperparameterOptimiser].
    2. Retraining the best model on the full training set.
    3. Evaluation on the hold-out test set.
    4. Optional MLflow registration with ``skops`` serialisation.

    Parameters
    ----------
    optimiser : HyperparameterOptimiser
        Configured Optuna optimiser used during hyperparameter search.
    """

    def __init__(self, optimiser: HyperparameterOptimiser) -> None:
        self.optimiser = optimiser
        self.best_estimator_ = None

    def validate(
        self,
        model: Any,
        X: QuantDataset | pd.DataFrame | np.ndarray,
        y: pd.Series | pd.DataFrame | np.ndarray | None = None,
        metric: Callable = f1_score,
        metric_kwargs: dict[str, Any] | None = None,
        needs_proba: bool = False,
        sample_weight: np.ndarray | pd.Series | None = None,
    ) -> dict[str, float]:
        """
        Compute the metric score on hold-out data.

        Parameters
        ----------
        model : Any
            Fitted estimator supporting ``predict`` (and ``predict_proba`` when
            ``needs_proba=True``).
        X : QuantDataset or pd.DataFrame or np.ndarray
            Hold-out features or typed dataset container.
        y : pd.Series or pd.DataFrame or np.ndarray or None, default None
            Hold-out target labels. Optional when ``X`` is a ``QuantDataset``
            containing ``y``.
        metric : Callable, default sklearn.metrics.f1_score
            Scoring callable accepting ``(y_true, y_pred, ...)``.
        metric_kwargs : dict[str, Any] or None, default None
            Extra keyword arguments forwarded to ``metric``.
        needs_proba : bool, default False
            When ``True``, evaluate ``metric`` on predicted probabilities rather
            than discrete class predictions.
        sample_weight : np.ndarray or pd.Series or None, default None
            Optional sample weights applied when ``metric`` accepts them.

        Returns
        -------
        dict[str, float]
            Single-entry mapping from resolved metric name to score.

        Raises
        ------
        ValueError
            If target ``y`` is missing.
        TypeError
            If ``needs_proba=True`` and ``model`` lacks ``predict_proba()``.
        """
        metric_kwargs = metric_kwargs or {}

        if isinstance(X, QuantDataset):
            X_eval: pd.DataFrame | np.ndarray = X.X
            raw_y = X.y if y is None else y
            if raw_y is None:
                raise ValueError("Target 'y' is required when QuantDataset.y is None.")
            y_eval = _extract_1d_target(raw_y)
            sw_raw = X.sample_weight if sample_weight is None else sample_weight
        else:
            if y is None:
                raise ValueError("Target 'y' is required when X is not a QuantDataset.")
            X_eval = X
            y_eval = _extract_1d_target(y)
            sw_raw = sample_weight

        sw_arr = np.asarray(sw_raw, dtype=np.float64) if sw_raw is not None else None
        model_classes = getattr(model, "classes_", None)
        class_parts: list[np.ndarray] = [np.unique(np.asarray(y_eval).ravel())]
        if model_classes is not None:
            mc_arr = np.asarray(model_classes).ravel()
            if len(mc_arr) > 0:
                class_parts.append(mc_arr)
        if isinstance(X, QuantDataset) and X.label_schema is not None:
            schema_arr = np.asarray(sorted(X.label_schema.allowed_values))
            if len(schema_arr) > 0:
                class_parts.append(schema_arr)
        non_empty_parts = [part for part in class_parts if len(part) > 0]
        global_classes = (
            np.unique(np.concatenate(non_empty_parts))
            if non_empty_parts
            else np.asarray([], dtype=np.asarray(y_eval).dtype)
        )

        if needs_proba:
            if not hasattr(model, "predict_proba"):
                raise TypeError(
                    f"needs_proba=True requires {type(model).__name__} to implement predict_proba()."
                )
            raw_proba = np.asarray(model.predict_proba(X_eval), dtype=float)
            if model_classes is not None:
                aligned = np.zeros((len(X_eval), len(global_classes)), dtype=float)
                cls_to_col = {c: idx for idx, c in enumerate(global_classes)}
                for src_idx, cls_val in enumerate(model_classes):
                    if cls_val in cls_to_col:
                        aligned[:, cls_to_col[cls_val]] = raw_proba[:, src_idx]
            else:
                aligned = raw_proba

            if len(global_classes) == 2 and (
                aligned.ndim == 1 or aligned.shape[1] == 2
            ):
                explicit_labels = metric_kwargs.get("labels")
                if explicit_labels is not None and len(explicit_labels) == 2:
                    pos_matches = np.where(
                        global_classes == np.asarray(explicit_labels)[1]
                    )[0]
                    pos_idx = int(pos_matches[0]) if len(pos_matches) > 0 else 1
                else:
                    pos_idx = 1
                preds = aligned[:, pos_idx] if aligned.ndim == 2 else aligned
            elif len(global_classes) == 1 and (
                aligned.ndim == 1 or aligned.shape[1] == 1
            ):
                preds = aligned[:, 0] if aligned.ndim == 2 else aligned
            else:
                preds = aligned
        else:
            preds = np.asarray(model.predict(X_eval))

        score = _score_with_sample_weight(
            metric=metric,
            y_val=y_eval,
            preds=preds,
            val_sw=sw_arr,
            metric_kwargs=metric_kwargs,
            global_classes=global_classes,
            needs_proba=needs_proba,
        )
        return {_resolve_metric_name(metric): score}

    def register_mlflow_evaluation(
        self,
        model: Any,
        params: dict[str, Any],
        metrics: dict[str, float],
        experiment_name: str | None = None,
        run_name: str | None = None,
        X: QuantDataset | pd.DataFrame | np.ndarray | None = None,
        y: pd.Series | pd.DataFrame | np.ndarray | None = None,
        tags: dict[str, str] | None = None,
        evaluator_config: dict[str, Any] | None = None,
        skops_trusted_types: list[str] | None = None,
    ) -> None:
        """
        Register the model, parameters, and hold-out evaluation to MLflow if available.

        Parameters
        ----------
        model : Any
            Fitted estimator serialised via ``skops``.
        params : dict[str, Any]
            Model hyperparameters to log.
        metrics : dict[str, float]
            Validation metrics to log.
        experiment_name : str or None, default None
            Optional MLflow experiment name.
        run_name : str or None, default None
            Optional MLflow run name.
        X : QuantDataset or pd.DataFrame or np.ndarray or None, default None
            Optional hold-out features used for signature inference and evaluation.
        y : pd.Series or pd.DataFrame or np.ndarray or None, default None
            Optional hold-out target labels for evaluation.
        tags : dict[str, str] or None, default None
            Optional MLflow run tags.
        evaluator_config : dict[str, Any] or None, default None
            Configuration forwarded to ``mlflow.models.evaluate``.
        skops_trusted_types : list[str] or None, default None
            Additional fully qualified type names added to the ``skops`` allow-list.
        """
        if evaluator_config is None:
            evaluator_config = {
                "log_explainer": False,
                "average": "weighted",
            }

        if mlflow is None:
            logger.warning("MLflow is not installed. Skipping registration.")
            return

        if isinstance(X, QuantDataset):
            X_eval: pd.DataFrame | np.ndarray | None = X.X
            y_eval = X.y if y is None else y
        else:
            X_eval = X
            y_eval = y

        if experiment_name:
            mlflow.set_experiment(experiment_name)

        trusted_types = [
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
            "sklearn.tree._tree.Tree",
            "pyquantflow.model.classifier.BaseQuantClassifier",
            "pyquantflow.model.classifier.PrimarySecondaryClassifier",
            "pyquantflow.model.classifier.IchimokuBaselineClassifier",
        ]
        if skops_trusted_types:
            for item in skops_trusted_types:
                if item not in trusted_types:
                    trusted_types.append(item)

        with mlflow.start_run(run_name=run_name):
            signature = (
                infer_signature(X_eval, model.predict(X_eval))
                if X_eval is not None
                else None
            )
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

            if X_eval is not None and y_eval is not None:
                if isinstance(X_eval, np.ndarray):
                    X_df = pd.DataFrame(X_eval)
                else:
                    X_df = X_eval.copy()
                eval_data = X_df.copy()
                eval_data["label"] = np.asarray(y_eval).ravel()
                eval_cfg = dict(evaluator_config)
                model_classes = getattr(model, "classes_", None)
                observed_classes = set(np.unique(eval_data["label"]).tolist())
                if model_classes is not None:
                    expected_classes = np.asarray(model_classes).tolist()
                    missing_classes = set(expected_classes) - observed_classes
                    if missing_classes or len(observed_classes) < 2:
                        logger.warning(
                            "Skipping mlflow.models.evaluate because hold-out targets "
                            "are missing trained class(es) %s (observed=%s); "
                            "validation metrics were already logged via log_metrics.",
                            sorted(missing_classes),
                            sorted(observed_classes),
                        )
                    else:
                        if "label_list" not in eval_cfg and len(expected_classes) >= 2:
                            eval_cfg["label_list"] = expected_classes
                        _ = mlflow.models.evaluate(
                            model_info.model_uri,
                            eval_data,
                            targets="label",
                            model_type="classifier",
                            evaluator_config=eval_cfg,
                        )
                else:
                    _ = mlflow.models.evaluate(
                        model_info.model_uri,
                        eval_data,
                        targets="label",
                        model_type="classifier",
                        evaluator_config=eval_cfg,
                    )

            logger.info(
                f"Model registered to MLflow experiment '{experiment_name}' with run_name '{run_name}'."
            )

    def run_pipeline(
        self,
        split_or_X_train: TrainTestSplit | pd.DataFrame | np.ndarray | None = None,
        y_train: pd.Series | pd.DataFrame | np.ndarray | None = None,
        X_test: pd.DataFrame | np.ndarray | None = None,
        y_test: pd.Series | pd.DataFrame | np.ndarray | None = None,
        features: Sequence[str] | None = None,
        model_factory: Callable[[optuna.Trial], Any] | None = None,
        cv: BaseCrossValidator | None = None,
        weight_col: str | None = None,
        t1_col: str | None = None,
        t1_train: pd.Series | None = None,
        t1_test: pd.Series | None = None,
        metric: Callable = f1_score,
        n_trials: int = 50,
        timeout: int | None = None,
        metric_kwargs: dict[str, Any] | None = None,
        experiment_name: str | None = None,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        balance_classes: bool = False,
        needs_proba: bool = False,
        skops_trusted_types: list[str] | None = None,
        *,
        split: TrainTestSplit | None = None,
        X_train: pd.DataFrame | np.ndarray | None = None,
    ) -> PipelineResult:
        """
        Execute the full ML pipeline and return a
        [`PipelineResult`][pyquantflow.model.manager.PipelineResult].

        Accepts either a [`TrainTestSplit`][pyquantflow.core.dataset.TrainTestSplit]
        (as first positional argument or ``split=...``) or legacy
        ``(X_train, y_train, X_test, y_test, features, ...)`` inputs.

        Parameters
        ----------
        split_or_X_train : TrainTestSplit or pd.DataFrame or np.ndarray or None, default None
            Primary train/test split container or legacy training feature matrix.
        y_train : pd.Series or pd.DataFrame or np.ndarray or None, default None
            Training targets for legacy array/DataFrame inputs.
        X_test : pd.DataFrame or np.ndarray or None, default None
            Test features for legacy inputs.
        y_test : pd.Series or pd.DataFrame or np.ndarray or None, default None
            Test targets for legacy inputs.
        features : Sequence[str] or None, default None
            Ordered feature column names to use.
        model_factory : Callable[[optuna.Trial], Any] or None, default None
            Factory producing an unfitted estimator per Optuna trial.
        cv : BaseCrossValidator or None, default None
            Cross-validator passed to ``HyperparameterOptimiser.run()``.
        weight_col : str or None, default None
            Sample-weight column name for legacy DataFrame inputs.
        t1_col : str or None, default None
            Horizon column name for legacy DataFrame inputs.
        t1_train : pd.Series or None, default None
            Explicit training horizon timestamps.
        t1_test : pd.Series or None, default None
            Reserved parameter for callers supplying split-level horizons.
        metric : Callable, default sklearn.metrics.f1_score
            Metric optimised in CV and evaluated on the hold-out test set.
        n_trials : int, default 50
            Maximum Optuna trials to execute.
        timeout : int or None, default None
            Optional wall-clock timeout in seconds.
        metric_kwargs : dict[str, Any] or None, default None
            Extra keyword arguments forwarded to ``metric``.
        experiment_name : str or None, default None
            Optional MLflow experiment name.
        run_name : str or None, default None
            Optional MLflow run name.
        tags : dict[str, str] or None, default None
            Optional MLflow run tags.
        balance_classes : bool, default False
            When ``True``, multiply sample weights by balanced class weights.
        needs_proba : bool, default False
            When ``True``, score predicted probabilities instead of discrete labels.
        skops_trusted_types : list[str] or None, default None
            Additional ``skops`` trusted types for MLflow logging.
        split : TrainTestSplit or None, default None
            Keyword-only alias for passing a typed ``TrainTestSplit``.
        X_train : pd.DataFrame or np.ndarray or None, default None
            Keyword-only alias for passing legacy training features.

        Returns
        -------
        PipelineResult
            Immutable summary containing ``best_estimator``, ``best_params``,
            ``best_cv_score``, ``validation_metrics``, and ``study``.

        Raises
        ------
        ValueError
            If inputs are ambiguous or required parameters are missing.
        RuntimeError
            If zero Optuna trials complete or ``model_factory`` returns ``None``.
        """
        supplied = [
            name
            for name, val in (
                ("split_or_X_train", split_or_X_train),
                ("split", split),
                ("X_train", X_train),
            )
            if val is not None
        ]
        if len(supplied) != 1:
            raise ValueError(
                "Supply exactly one of 'split_or_X_train', 'split', or 'X_train'."
            )

        primary = (
            split
            if split is not None
            else (X_train if X_train is not None else split_or_X_train)
        )

        if model_factory is None:
            raise ValueError("model_factory must be provided.")
        if cv is None:
            raise ValueError("cv splitter must be provided.")

        if isinstance(primary, TrainTestSplit):
            if primary.train.y is None or primary.test.y is None:
                raise ValueError(
                    "TrainTestSplit train and test datasets must include target 'y'."
                )
            resolved_features = (
                list(features)
                if features is not None
                else list(primary.train.feature_names)
            )
            X_tr_df = primary.train.X
            y_tr_target = _extract_1d_target(primary.train.y)
            X_te_df = primary.test.X
            y_te_target = _extract_1d_target(primary.test.y)
            train_sw_series = primary.train.sample_weight
            test_sw_series = primary.test.sample_weight
            resolved_t1_train = t1_train if t1_train is not None else primary.train.t1
            _ = t1_test  # reserved for callers passing split-level horizons
            opt_input: QuantDataset | pd.DataFrame = primary.train
        else:
            if y_train is None or X_test is None or y_test is None:
                raise ValueError(
                    "y_train, X_test, and y_test are required when not passing a TrainTestSplit."
                )
            X_tr_df = (
                primary if isinstance(primary, pd.DataFrame) else pd.DataFrame(primary)
            )
            X_te_df = (
                X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test)
            )
            y_tr_target = _extract_1d_target(y_train)
            y_te_target = _extract_1d_target(y_test)
            resolved_features = (
                list(features) if features is not None else list(X_tr_df.columns)
            )
            train_sw_series = (
                X_tr_df[weight_col]
                if weight_col is not None and weight_col in X_tr_df.columns
                else None
            )
            test_sw_series = (
                X_te_df[weight_col]
                if weight_col is not None and weight_col in X_te_df.columns
                else None
            )
            if t1_train is not None:
                resolved_t1_train = t1_train
            elif t1_col is not None and t1_col in X_tr_df.columns:
                resolved_t1_train = X_tr_df[t1_col]
            else:
                resolved_t1_train = None
            opt_input = X_tr_df

        # 1. Run Optimisation
        logger.info("Starting Hyperparameter Optimisation...")
        study = self.optimiser.run(
            X_or_dataset=opt_input,
            y=None if isinstance(opt_input, QuantDataset) else y_tr_target,
            features=resolved_features,
            model_factory=model_factory,
            cv=cv,
            weight_col=None if isinstance(opt_input, QuantDataset) else weight_col,
            t1_col=None if isinstance(opt_input, QuantDataset) else t1_col,
            t1=resolved_t1_train,
            metric=metric,
            n_trials=n_trials,
            timeout=timeout,
            metric_kwargs=metric_kwargs,
            needs_proba=needs_proba,
            balance_classes=balance_classes,
        )

        completed_trials = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]
        if not completed_trials:
            raise RuntimeError(
                "Optuna study finished with zero completed trials (all trials were pruned or failed); "
                "cannot select best_params."
            )

        best_params = dict(study.best_params)
        best_value = float(study.best_value)
        logger.info(f"Optimisation complete. Best CV Score: {best_value}")
        logger.info(f"Best Params: {best_params}")

        # 2. Re-instantiate the best model using FixedTrial
        logger.info("Re-instantiating best model...")
        fixed_trial = optuna.trial.FixedTrial(best_params)
        self.best_estimator_ = model_factory(fixed_trial)
        if self.best_estimator_ is None:
            raise RuntimeError(
                "Hyperparameter optimisation did not produce a best estimator."
            )

        # 3. Fit on ALL training data
        logger.info("Retraining best model on full training set...")
        fit_params: dict[str, Any] = {}
        sample_weight: np.ndarray | None = (
            np.asarray(train_sw_series, dtype=np.float64).copy()
            if train_sw_series is not None
            else None
        )

        if balance_classes:
            if needs_proba:
                warnings.warn(
                    "balance_classes=True combined with needs_proba=True alters class "
                    "priors and may distort predicted probability calibration.",
                    UserWarning,
                    stacklevel=2,
                )
            y_array = np.asarray(y_tr_target).ravel()
            class_weights = compute_sample_weight("balanced", y_array)
            sample_weight = (
                sample_weight * class_weights
                if sample_weight is not None
                else class_weights
            )

        if sample_weight is not None:
            if float(sample_weight.sum()) > 0.0:
                sample_weight = sample_weight / sample_weight.mean()
            fit_params.update(
                _build_sample_weight_fit_params(self.best_estimator_, sample_weight)
            )

        X_tr_features = X_tr_df[resolved_features]
        X_te_features = X_te_df[resolved_features]

        self.best_estimator_.fit(X_tr_features, y_tr_target, **fit_params)

        # 4. Validate on Hold-out Test Set
        logger.info("Validating on hold-out test set...")
        test_sample_weight = (
            np.asarray(test_sw_series, dtype=np.float64)
            if test_sw_series is not None
            else None
        )

        if isinstance(primary, TrainTestSplit):
            val_input: QuantDataset | pd.DataFrame = QuantDataset(
                X=X_te_features,
                y=primary.test.y,
                t1=primary.test.t1,
                sample_weight=primary.test.sample_weight,
                label_schema=primary.test.label_schema,
                reserved_columns=primary.test.reserved_columns,
            )
            val_y = None
            val_sw = None
        else:
            val_input = X_te_features
            val_y = y_te_target
            val_sw = test_sample_weight

        validation_metrics = self.validate(
            self.best_estimator_,
            val_input,
            val_y,
            metric=metric,
            metric_kwargs=metric_kwargs,
            needs_proba=needs_proba,
            sample_weight=val_sw,
        )
        logger.info(f"Validation Metrics: {validation_metrics}")

        # 5. Register
        logger.info("Attempting MLflow registration...")
        self.register_mlflow_evaluation(
            model=self.best_estimator_,
            params=best_params,
            metrics=validation_metrics,
            experiment_name=experiment_name,
            run_name=run_name,
            X=X_te_features,
            y=y_te_target,
            tags=tags,
            skops_trusted_types=skops_trusted_types,
        )

        return PipelineResult(
            best_estimator=self.best_estimator_,
            best_params=best_params,
            best_cv_score=best_value,
            validation_metrics=validation_metrics,
            study=study,
        )


__all__ = ["BaseModelEngine", "ClassifierEngine", "PipelineResult"]
