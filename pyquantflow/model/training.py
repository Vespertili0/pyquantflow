"""Optuna-backed hyperparameter optimisation with purged cross-validation support."""

from __future__ import annotations

import copy
import inspect
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.class_weight import compute_sample_weight

from pyquantflow.core import QuantDataset


def _resolve_metric_name(metric: Callable) -> str:
    name = getattr(metric, "__name__", None)
    if name is not None:
        return str(name)
    func = getattr(metric, "func", None)
    if func is not None and getattr(func, "__name__", None) is not None:
        return str(func.__name__)
    return type(metric).__name__


def _build_sample_weight_fit_params(
    estimator: Any,
    sample_weight: np.ndarray | None,
    *,
    warn_if_unsupported: bool = True,
) -> dict[str, np.ndarray]:
    """
    Build ``sample_weight`` fit kwargs for a bare estimator or (possibly
    nested) scikit-learn ``Pipeline``.

    Inspects the terminal estimator's ``.fit`` signature and emits a
    ``UserWarning`` (rather than raising ``TypeError`` or dropping weights
    silently) when ``sample_weight`` is unsupported.
    """
    if sample_weight is None:
        return {}

    prefix_parts: list[str] = []
    target = estimator
    while hasattr(target, "steps") and target.steps:
        step_name, target = target.steps[-1]
        prefix_parts.append(str(step_name))

    if target is None or not hasattr(target, "fit"):
        return {}

    fit_params = inspect.signature(target.fit).parameters
    accepts_sw = "sample_weight" in fit_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_params.values()
    )
    if not accepts_sw:
        if warn_if_unsupported:
            warnings.warn(
                f"Estimator {type(target).__name__} does not accept "
                f"'sample_weight' in fit(); fitting without sample weights.",
                UserWarning,
                stacklevel=2,
            )
        return {}

    key = (
        f"{'__'.join(prefix_parts)}__sample_weight" if prefix_parts else "sample_weight"
    )
    return {key: sample_weight}


def _extract_1d_target(
    y: pd.Series | pd.DataFrame | np.ndarray,
) -> pd.Series | np.ndarray:
    """Validate and squeeze single-column 2D targets to 1D without silent multi-column ravel."""
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"Target y must be 1-dimensional (or a single-column DataFrame), "
                f"got shape {y.shape}."
            )
        return y.iloc[:, 0]
    if isinstance(y, np.ndarray):
        if y.ndim == 2:
            if y.shape[1] != 1:
                raise ValueError(
                    f"Target y must be 1-dimensional (or a single-column array), "
                    f"got shape {y.shape}."
                )
            return y[:, 0]
        if y.ndim > 2:
            raise ValueError(f"Target y must be 1-dimensional, got {y.ndim}D array.")
    return y


def _score_with_sample_weight(
    metric: Callable,
    y_val: pd.Series | np.ndarray,
    preds: np.ndarray,
    val_sw: np.ndarray | None,
    metric_kwargs: dict[str, Any],
    global_classes: np.ndarray | None = None,
    needs_proba: bool = False,
) -> float:
    """Evaluate metric with explicit handling of sample_weight and class labels."""
    score_kwargs = dict(metric_kwargs)
    sig = inspect.signature(metric)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if (
        needs_proba
        and global_classes is not None
        and len(global_classes) >= 2
        and "labels" not in score_kwargs
        and ("labels" in params or has_var_kw)
    ):
        score_kwargs["labels"] = global_classes

    if val_sw is not None:
        accepts_sw = "sample_weight" in params or has_var_kw
        if accepts_sw:
            score_kwargs["sample_weight"] = val_sw
            return float(metric(y_val, preds, **score_kwargs))
        warnings.warn(
            f"Metric '{_resolve_metric_name(metric)}' does not accept 'sample_weight'; "
            "evaluating unweighted validation score.",
            UserWarning,
            stacklevel=3,
        )

    return float(metric(y_val, preds, **score_kwargs))


class HyperparameterOptimiser:
    """
    Factory class to manage Optuna studies for scikit-learn model development.

    Supports early pruning of poorly performing cross-validation folds, typed
    ``QuantDataset`` inputs, per-call ``t1`` horizon routing without mutating
    the cross-validator, and isolated Optuna studies by default.

    Parameters
    ----------
    study_name : str
        Name assigned to the underlying Optuna study.
    storage_uri : str or None, default None
        Optional Optuna storage URI (e.g. SQLite path) for persistent studies.
    direction : str, default "maximize"
        Optimisation direction (``"maximize"`` or ``"minimize"``).
    sampler : optuna.samplers.BaseSampler or None, default None
        Optional Optuna sampler. Defaults to ``TPESampler(seed=42)``.
    pruner : optuna.pruners.BasePruner or None, default None
        Optional Optuna fold pruner.
    resume : bool, default False
        When ``True``, load an existing study matching ``study_name`` if present.
    """

    def __init__(
        self,
        study_name: str,
        storage_uri: str | None = None,
        direction: str = "maximize",
        sampler: optuna.samplers.BaseSampler | None = None,
        pruner: optuna.pruners.BasePruner | None = None,
        resume: bool = False,
    ) -> None:
        self.study_name = study_name
        self.storage_uri = storage_uri
        self.direction = direction
        self.sampler = sampler or optuna.samplers.TPESampler(seed=42)
        self.pruner = pruner
        self.resume = resume

        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage_uri,
            direction=self.direction,
            load_if_exists=self.resume,
            sampler=self.sampler,
            pruner=self.pruner,
        )

    def run(
        self,
        X_or_dataset: QuantDataset | pd.DataFrame | np.ndarray | None = None,
        y: pd.Series | np.ndarray | pd.DataFrame | None = None,
        features: Sequence[str] | None = None,
        model_factory: Callable[[optuna.Trial], Any] | None = None,
        cv: BaseCrossValidator | None = None,
        weight_col: str | None = None,
        t1_col: str | None = None,
        t1: pd.Series | None = None,
        metric: Callable = f1_score,
        n_trials: int = 50,
        timeout: int | None = None,
        metric_kwargs: dict[str, Any] | None = None,
        needs_proba: bool = False,
        balance_classes: bool = False,
        *,
        dataset: QuantDataset | None = None,
        X: pd.DataFrame | np.ndarray | None = None,
    ) -> optuna.Study:
        """
        Execute the hyperparameter optimisation loop using ``self.study``.

        Accepts either a [`QuantDataset`][pyquantflow.core.dataset.QuantDataset]
        (first positional argument or ``dataset=...``) or legacy
        ``(X, y, features, ...)`` arguments. Routes ``t1`` per call into
        ``cv.split(..., t1=resolved_t1)`` without mutating ``cv.t1``.

        Parameters
        ----------
        X_or_dataset : QuantDataset or pd.DataFrame or np.ndarray or None, default None
            Primary input dataset or feature matrix.
        y : pd.Series or np.ndarray or pd.DataFrame or None, default None
            Target labels when passing raw ``X``.
        features : Sequence[str] or None, default None
            Ordered feature column names to select.
        model_factory : Callable[[optuna.Trial], Any] or None, default None
            Callable returning an unfitted scikit-learn-compatible estimator for
            a given Optuna trial.
        cv : BaseCrossValidator or None, default None
            Cross-validator producing ``(train_idx, val_idx)`` splits.
        weight_col : str or None, default None
            Sample-weight column name for legacy DataFrame inputs.
        t1_col : str or None, default None
            Horizon column name for legacy DataFrame inputs.
        t1 : pd.Series or None, default None
            Explicit horizon resolution timestamps overriding ``dataset.t1`` or
            ``t1_col``.
        metric : Callable, default sklearn.metrics.f1_score
            Evaluation metric optimised across cross-validation folds.
        n_trials : int, default 50
            Maximum number of Optuna trials to execute.
        timeout : int or None, default None
            Optional wall-clock timeout in seconds.
        metric_kwargs : dict[str, Any] or None, default None
            Extra keyword arguments forwarded to ``metric``.
        needs_proba : bool, default False
            When ``True``, score predicted probabilities instead of hard labels.
        balance_classes : bool, default False
            When ``True``, multiply sample weights by balanced class weights.
        dataset : QuantDataset or None, default None
            Keyword-only alias for passing a typed ``QuantDataset``.
        X : pd.DataFrame or np.ndarray or None, default None
            Keyword-only alias for passing a raw feature matrix.

        Returns
        -------
        optuna.Study
            The updated Optuna study containing completed and pruned trials.

        Raises
        ------
        ValueError
            If zero or multiple primary inputs are supplied, required arguments
            are missing, or the CV splitter yields zero folds.
        KeyError
            If requested feature, weight, or horizon columns are absent.
        TypeError
            If ``t1`` is supplied with a CV splitter whose ``split()`` does not
            accept ``t1``, or ``needs_proba=True`` on an estimator lacking
            ``predict_proba()``.
        """
        metric_kwargs = metric_kwargs or {}

        supplied = [
            name
            for name, val in (
                ("X_or_dataset", X_or_dataset),
                ("dataset", dataset),
                ("X", X),
            )
            if val is not None
        ]
        if len(supplied) != 1:
            raise ValueError("Supply exactly one of 'X_or_dataset', 'dataset', or 'X'.")

        primary_input = (
            dataset if dataset is not None else (X if X is not None else X_or_dataset)
        )

        if model_factory is None:
            raise ValueError("model_factory must be provided.")
        if cv is None:
            raise ValueError("cv splitter must be provided.")

        if isinstance(primary_input, QuantDataset):
            if primary_input.y is None:
                raise ValueError(
                    "QuantDataset supplied to HyperparameterOptimiser.run must include 'y'."
                )
            X_df = primary_input.X
            y_target: pd.Series | np.ndarray = _extract_1d_target(primary_input.y)
            resolved_features: list[str] | list[int] = (
                list(features)
                if features is not None
                else list(primary_input.feature_names)
            )
            resolved_t1 = t1 if t1 is not None else primary_input.t1
            resolved_sw: pd.Series | None = primary_input.sample_weight
        else:
            if y is None:
                raise ValueError("Target 'y' is required when passing raw X.")
            if isinstance(primary_input, pd.DataFrame):
                X_df = primary_input
            elif isinstance(primary_input, np.ndarray):
                X_df = pd.DataFrame(primary_input)
            else:
                raise TypeError(
                    f"Expected QuantDataset, pd.DataFrame, or np.ndarray; "
                    f"got {type(primary_input).__name__}."
                )
            y_target = _extract_1d_target(y)
            resolved_features = (
                list(features) if features is not None else list(X_df.columns)
            )

            if t1 is not None:
                resolved_t1 = t1
            elif t1_col is not None:
                if t1_col not in X_df.columns:
                    raise KeyError(f"t1_col '{t1_col}' not found in X.")
                resolved_t1 = X_df[t1_col]
            else:
                resolved_t1 = None

            if weight_col is not None:
                if weight_col not in X_df.columns:
                    raise KeyError(f"weight_col '{weight_col}' not found in X.")
                resolved_sw = X_df[weight_col]
            else:
                resolved_sw = None

        missing_feats = [c for c in resolved_features if c not in X_df.columns]
        if missing_feats:
            raise KeyError(f"Feature columns missing from X: {missing_feats}")

        if balance_classes and needs_proba:
            warnings.warn(
                "balance_classes=True combined with needs_proba=True alters class "
                "priors and may distort predicted probability calibration.",
                UserWarning,
                stacklevel=2,
            )

        split_params = inspect.signature(cv.split).parameters
        accepts_t1 = "t1" in split_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in split_params.values()
        )
        if resolved_t1 is not None and not accepts_t1:
            raise TypeError(
                f"CV splitter {type(cv).__name__}.split() does not accept 't1'; "
                "cannot enforce temporal purging with the supplied t1 horizon."
            )

        global_classes = np.unique(np.asarray(y_target).ravel())

        def objective(trial: optuna.Trial) -> float:
            base_model = model_factory(trial)
            if base_model is None:
                raise ValueError(
                    "model_factory(trial) returned None; expected a scikit-learn compatible estimator."
                )

            fold_scores: list[float] = []
            splits = (
                cv.split(X_df, y_target, t1=resolved_t1)
                if accepts_t1
                else cv.split(X_df, y_target)
            )

            for step, (train_idx, val_idx) in enumerate(splits):
                if len(train_idx) == 0 or len(val_idx) == 0:
                    continue
                model = (
                    clone(base_model)
                    if (
                        isinstance(base_model, BaseEstimator)
                        or hasattr(base_model, "get_params")
                    )
                    else copy.deepcopy(base_model)
                )

                X_train_fold = X_df.iloc[train_idx][resolved_features]
                X_val_fold = X_df.iloc[val_idx][resolved_features]

                y_train_fold = (
                    y_target.iloc[train_idx]
                    if hasattr(y_target, "iloc")
                    else y_target[train_idx]
                )
                y_val_fold = (
                    y_target.iloc[val_idx]
                    if hasattr(y_target, "iloc")
                    else y_target[val_idx]
                )

                fit_params: dict[str, Any] = {}
                sample_weight: np.ndarray | None = None

                if resolved_sw is not None:
                    sample_weight = np.asarray(
                        resolved_sw.iloc[train_idx]
                        if hasattr(resolved_sw, "iloc")
                        else resolved_sw[train_idx],
                        dtype=np.float64,
                    ).copy()

                if balance_classes:
                    y_arr = np.asarray(y_train_fold).ravel()
                    class_weights = compute_sample_weight("balanced", y_arr)
                    sample_weight = (
                        sample_weight * class_weights
                        if sample_weight is not None
                        else class_weights
                    )

                if sample_weight is not None:
                    sw_sum = float(sample_weight.sum())
                    if sw_sum > 0.0:
                        sample_weight = sample_weight / sample_weight.mean()
                    fit_params.update(
                        _build_sample_weight_fit_params(model, sample_weight)
                    )

                model.fit(X_train_fold, y_train_fold, **fit_params)

                if needs_proba:
                    if not hasattr(model, "predict_proba"):
                        raise TypeError(
                            f"needs_proba=True requires {type(model).__name__} to implement predict_proba()."
                        )
                    raw_proba = np.asarray(model.predict_proba(X_val_fold), dtype=float)
                    model_classes = getattr(model, "classes_", None)
                    if model_classes is not None:
                        aligned = np.zeros(
                            (len(X_val_fold), len(global_classes)), dtype=float
                        )
                        cls_to_col = {c: idx for idx, c in enumerate(global_classes)}
                        for src_idx, cls_val in enumerate(model_classes):
                            if cls_val in cls_to_col:
                                aligned[:, cls_to_col[cls_val]] = raw_proba[:, src_idx]
                    else:
                        aligned = raw_proba

                    if len(global_classes) == 2:
                        explicit_labels = metric_kwargs.get("labels")
                        if explicit_labels is not None and len(explicit_labels) == 2:
                            pos_matches = np.where(
                                global_classes == np.asarray(explicit_labels)[1]
                            )[0]
                            pos_idx = int(pos_matches[0]) if len(pos_matches) > 0 else 1
                        else:
                            pos_idx = 1
                        preds = aligned[:, pos_idx]
                    elif len(global_classes) == 1:
                        preds = aligned[:, 0]
                    else:
                        preds = aligned
                else:
                    preds = np.asarray(model.predict(X_val_fold))

                val_sw: np.ndarray | None = None
                if resolved_sw is not None:
                    val_sw = np.asarray(
                        resolved_sw.iloc[val_idx]
                        if hasattr(resolved_sw, "iloc")
                        else resolved_sw[val_idx],
                        dtype=np.float64,
                    )

                score = _score_with_sample_weight(
                    metric=metric,
                    y_val=y_val_fold,
                    preds=preds,
                    val_sw=val_sw,
                    metric_kwargs=metric_kwargs,
                    global_classes=global_classes,
                    needs_proba=needs_proba,
                )
                fold_scores.append(score)

                trial.report(float(np.mean(fold_scores)), step=step)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            if not fold_scores:
                raise ValueError(
                    "Cross-validation splitter produced zero folds; cannot compute objective score."
                )

            return float(np.mean(fold_scores))

        self.study.optimize(objective, n_trials=n_trials, timeout=timeout)
        return self.study


__all__ = ["HyperparameterOptimiser"]
