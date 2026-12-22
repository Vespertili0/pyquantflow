"""Two-track Dual-Gate pipeline synchronising continuous features and discrete events."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from pyquantflow.core.panel import slice_purged_train
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.model.feature_evaluation import FeatureEvaluator


class DualGatePipelineFactory:
    """
    Orchestrates the synchronisation and execution of the Two-Track Dual-Gate pipeline.

    Handles continuous feature evaluation alongside discrete price-action labelling.

    Parameters
    ----------
    price_col : str, default "Close"
        Name of the column containing price data for labelling.
    filter_col : str, default "Close"
        Name of the column used for event filtering (e.g. CUSUM).
    vol_col : str or None, default None
        Optional pre-calculated volatility column name.
    """

    def __init__(
        self,
        price_col: str = "Close",
        filter_col: str = "Close",
        vol_col: str | None = None,
    ):
        self.price_col = price_col
        self.filter_col = filter_col
        self.vol_col = vol_col

    def execute(
        self,
        organiser: AssetOrganiser,
        evaluator: FeatureEvaluator,
        target_events_train: int | dict[str, int] | None = None,
        target_labels: list[str] | None = None,
        span: int = 50,
        estimator: BaseEstimator | None = None,
        balance_classes: bool = True,
        greater_is_better: bool = False,
        needs_proba: bool = True,
        objective: str = "budget",
        t1_col: str | None = None,
        alpha_min: float = 0.5,
        alpha_max: float = 3.0,
        alpha_step: float = 0.1,
        metric: Callable | None = None,
        metric_kwargs: dict | None = None,
        random_state: int = 42,
    ) -> tuple[AssetOrganiser, pd.DataFrame | None]:
        """
        Execute the Two-Track Dual-Gate pipeline end-to-end.

        Runs continuous feature transformations, discrete CUSUM event
        down-sampling, alignment merge, Gate 1 memory validation, and purged
        Gate 2 importance evaluation, committing surviving stationary features
        back to ``organiser``.

        Parameters
        ----------
        organiser : AssetOrganiser
            Panel organiser managing Track A labelling and event sampling.
        evaluator : FeatureEvaluator
            Dual-Gate evaluator managing Track B transforms and importance.
        target_events_train : int or dict[str, int] or None, default None
            Target training event budget forwarded to ``build_learning_pipeline``.
        target_labels : list[str] or None, default None
            Metadata columns joined from Track A back onto Track B.
        span : int, default 50
            EWMA volatility span for CUSUM calibration.
        estimator : BaseEstimator or None, default None
            Optional Gate 2 estimator (defaults to ``HistGradientBoostingClassifier``).
        balance_classes : bool, default True
            Apply balanced class weights during Gate 2 evaluation.
        greater_is_better : bool, default False
            Direction flag matching ``metric`` (must be ``False`` for ``log_loss``).
        needs_proba : bool, default True
            Whether ``metric`` consumes probabilities (must be ``True`` for ``log_loss``).
        objective : str, default "budget"
            CUSUM alpha calibration objective (``"budget"`` or ``"uniqueness"``).
        t1_col : str or None, default None
            Horizon column name used for purging.
        alpha_min, alpha_max, alpha_step : float
            Grid bounds and step size for CUSUM alpha search.
        metric : Callable or None, default None
            Gate 2 scoring callable (defaults to ``sklearn.metrics.log_loss``).
        metric_kwargs : dict or None, default None
            Extra keyword arguments forwarded to ``metric``.
        random_state : int, default 42
            Seed for Gate 2 estimator and permutation importance.

        Returns
        -------
        tuple[AssetOrganiser, pd.DataFrame | None]
            Updated ``organiser`` and Gate 2 ``importance_df``.
        """
        resolved_metric = log_loss if metric is None else metric
        if resolved_metric is log_loss:
            if not needs_proba:
                raise ValueError(
                    "Contradictory Gate 2 configuration: log_loss requires needs_proba=True."
                )
            if greater_is_better:
                raise ValueError(
                    "Contradictory Gate 2 configuration: log_loss is a loss metric and requires greater_is_better=False."
                )

        resolved_target = evaluator.target_col or (
            organiser.target_features[0] if organiser.target_features else None
        )
        resolved_t1 = evaluator.t1_col or t1_col or "t1"
        resolved_weight = evaluator.weight_col or organiser.weight_col

        if target_labels is None:
            target_labels = list(
                dict.fromkeys(
                    c
                    for c in (resolved_target, resolved_t1, resolved_weight)
                    if c is not None
                )
            )

        if organiser.multi_asset is None:
            organiser.prepare_multi_asset_frame()

        # Track original transform-path features (evaluator.features stays unmutated)
        original_features = list(evaluator.features)

        # TRACK B (Part 1): Snapshot the unbroken continuous timeline
        all_eval_cols = original_features + (evaluator.raw_features or [])
        continuous_df = organiser.multi_asset[all_eval_cols].copy()

        # TRACK A: Structural label & event generation (pure price action)
        organiser.build_learning_pipeline(
            target_events_train=target_events_train,
            filter_col=self.filter_col,
            price_col=self.price_col,
            vol_col=self.vol_col,
            span=span,
            objective=objective,
            t1_col=resolved_t1,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            alpha_step=alpha_step,
        )

        # Isolate the sparse event timestamps generated by Track A
        labeled_events_df = organiser.multi_asset[target_labels]
        cusum_index = labeled_events_df.index

        # Synchronisation bridge: map sparse metadata back to unbroken timeline
        continuous_df = continuous_df.join(labeled_events_df)

        # TRACK B (Part 2): Leak-free stationarity transformations & Gate 1 pruning
        continuous_transformed_df = evaluator.fit_transform_features(
            continuous_df, cutoff_date=organiser.cutoff_date
        )
        del continuous_df

        # State re-injection: slice CUSUM event milestones out of transformed matrix
        merged_df = continuous_transformed_df.loc[cusum_index]
        del continuous_transformed_df

        # Drop any remaining NaN rows generated by rolling operations or cold-start padding
        merged_df = merged_df.dropna()

        # Re-attach resolved_target if stripped by fit_transform_features (e.g. target_col=None)
        if (
            resolved_target is not None
            and resolved_target not in merged_df.columns
            and resolved_target in labeled_events_df.columns
        ):
            merged_df[resolved_target] = labeled_events_df[resolved_target].reindex(
                merged_df.index
            )
            merged_df = merged_df.dropna(subset=[resolved_target])

        # Isolate strictly the horizon-purged training partition for Gate 2 evaluation
        purged_t1_col = resolved_t1 if resolved_t1 in merged_df.columns else None
        purged_t1_series = (
            labeled_events_df[resolved_t1].reindex(merged_df.index)
            if purged_t1_col is None and resolved_t1 in labeled_events_df.columns
            else None
        )
        train_merged_df, _ = slice_purged_train(
            merged_df,
            organiser.cutoff_date,
            t1_col=purged_t1_col,
            t1=purged_t1_series,
        )
        if (
            resolved_t1 is not None
            and resolved_t1 not in train_merged_df.columns
            and resolved_t1 in labeled_events_df.columns
        ):
            train_merged_df = train_merged_df.copy()
            train_merged_df[resolved_t1] = labeled_events_df[resolved_t1].reindex(
                train_merged_df.index
            )
        if (
            resolved_weight is not None
            and resolved_weight not in train_merged_df.columns
            and resolved_weight in labeled_events_df.columns
        ):
            train_merged_df = train_merged_df.copy()
            train_merged_df[resolved_weight] = labeled_events_df[
                resolved_weight
            ].reindex(train_merged_df.index)
            train_merged_df = train_merged_df.dropna(subset=[resolved_weight])

        selected_features = list(
            getattr(evaluator, "selected_features_", evaluator.features)
        )
        if not selected_features and not evaluator.raw_features:
            raise ValueError(
                "No features survived Gate 1 screening and raw_features is empty."
            )

        if estimator is None:
            estimator = HistGradientBoostingClassifier(random_state=random_state)

        if metric_kwargs is not None:
            resolved_metric_kwargs = dict(metric_kwargs)
        elif resolved_metric is log_loss and resolved_target is not None:
            resolved_metric_kwargs = {
                "labels": np.sort(train_merged_df[resolved_target].dropna().unique())
            }
        else:
            resolved_metric_kwargs = {}

        evaluator.evaluate_importance(
            df=train_merged_df,
            estimator=estimator,
            metric=resolved_metric,
            metric_kwargs=resolved_metric_kwargs,
            needs_proba=needs_proba,
            greater_is_better=greater_is_better,
            balance_classes=balance_classes,
            features=selected_features,
            random_state=random_state,
            target_col=resolved_target,
            t1_col=(
                resolved_t1
                if (resolved_t1 is not None and resolved_t1 in train_merged_df.columns)
                else None
            ),
            weight_col=(
                resolved_weight
                if (
                    resolved_weight is not None
                    and resolved_weight in train_merged_df.columns
                )
                else None
            ),
        )

        # Commit the clean, stationary panel back into the organiser's state machine
        organiser.replace_features(merged_df, original_features)

        return organiser, evaluator.importance_df
