"""Out-of-sample SFI and Clustered MDA feature importance evaluation."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.utils.class_weight import compute_sample_weight

from pyquantflow.core.panel import slice_purged_train
from pyquantflow.model.training import _build_sample_weight_fit_params

from .clustering import FeatureClusterer


def _safe_mean_std(values: list[float]) -> tuple[float, float]:
    """Compute mean and std over finite fold scores without NaN poisoning."""
    valid = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(valid) == 0:
        return np.nan, np.nan
    return float(np.mean(valid)), float(np.std(valid))


class ImportanceEvaluator:
    """Evaluates out-of-sample SFI and Clustered MDA feature importance per regime."""

    def __init__(
        self,
        clusterer: FeatureClusterer,
        cv,
        target_col,
        weight_col,
        t1_col,
        random_state: int | None = 42,
    ) -> None:
        self.clusterer = clusterer
        self.cv = cv
        self.target_col = target_col
        self.weight_col = weight_col
        self.t1_col = t1_col
        self.random_state = random_state
        self.importance_df: pd.DataFrame | None = None
        self.regime_clusters_: dict[int, list[Any]] | None = None

    @staticmethod
    def _predict_for_metric(
        est: BaseEstimator,
        X_eval: pd.DataFrame,
        needs_proba: bool,
        metric_kwargs: dict,
    ) -> np.ndarray:
        if needs_proba:
            if not hasattr(est, "predict_proba"):
                raise TypeError(
                    f"needs_proba=True requires estimator {type(est).__name__} to implement predict_proba()."
                )
            preds = np.asarray(est.predict_proba(X_eval), dtype=float)
            expected_labels = metric_kwargs.get("labels")
            est_classes = np.asarray(est.classes_) if hasattr(est, "classes_") else None

            if expected_labels is not None and est_classes is not None:
                expected_arr = np.asarray(expected_labels)
                if len(expected_arr) == 2:
                    pos_label = expected_arr[1]
                    match = np.where(est_classes == pos_label)[0]
                    if len(match) > 0:
                        return preds[:, match[0]]
                    return np.zeros(len(X_eval), dtype=float)

                if len(expected_arr) > 2:
                    if preds.shape[1] == len(expected_arr) and np.array_equal(
                        est_classes, expected_arr
                    ):
                        return preds
                    aligned = np.zeros((len(X_eval), len(expected_arr)), dtype=float)
                    for col_i, cls_val in enumerate(est_classes):
                        match_idx = np.where(expected_arr == cls_val)[0]
                        if len(match_idx) > 0:
                            aligned[:, match_idx[0]] = preds[:, col_i]
                    row_sums = aligned.sum(axis=1, keepdims=True)
                    zero_rows = row_sums.squeeze(-1) <= 0.0
                    if np.any(zero_rows):
                        aligned[zero_rows] = 1.0 / len(expected_arr)
                        row_sums = aligned.sum(axis=1, keepdims=True)
                    aligned /= row_sums
                    return aligned

            if preds.ndim > 1 and preds.shape[1] == 2:
                return preds[:, 1]
            if preds.ndim > 1 and preds.shape[1] == 1:
                if est_classes is not None and est_classes[0] != 1:
                    return np.zeros(len(X_eval), dtype=float)
                return preds[:, 0]
            return preds

        return est.predict(X_eval)

    @staticmethod
    def _eval_metric(
        metric: Callable,
        y_true: Any,
        y_pred: Any,
        sample_weight: np.ndarray | None = None,
        metric_kwargs: dict[str, Any] | None = None,
    ) -> float:
        kwargs = dict(metric_kwargs or {})
        if sample_weight is not None and "sample_weight" not in kwargs:
            try:
                sig = inspect.signature(metric)
                accepts_sw = any(
                    p.name == "sample_weight" or p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            except (ValueError, TypeError):
                accepts_sw = True

            if accepts_sw:
                return float(
                    metric(y_true, y_pred, sample_weight=sample_weight, **kwargs)
                )
        return float(metric(y_true, y_pred, **kwargs))

    @staticmethod
    def _permute_validation_columns(
        X_val: pd.DataFrame,
        X_train: pd.DataFrame,
        cols: list[str],
        entity_level: str | None,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """
        Permute ``cols`` in ``X_val`` within each entity when ``len >= 2``.
        For 1-row singleton entities in sparse folds, sample replacement values
        from the same entity in ``X_train`` (preserving longitudinal entity
        isolation) or permute across unmatched singletons if needed.
        """
        X_val_pert = X_val.copy()

        def _assign_rows(
            target_locs: np.ndarray, source_df: pd.DataFrame, src_locs: np.ndarray
        ) -> None:
            for col in cols:
                col_idx = X_val_pert.columns.get_loc(col)
                X_val_pert.iloc[target_locs, col_idx] = (
                    source_df[col].iloc[src_locs].to_numpy()
                )

        if (
            entity_level is not None
            and isinstance(X_val_pert.index, pd.MultiIndex)
            and entity_level in X_val_pert.index.names
        ):
            val_entities = X_val_pert.index.get_level_values(entity_level)
            train_entities = (
                X_train.index.get_level_values(entity_level)
                if isinstance(X_train.index, pd.MultiIndex)
                and entity_level in X_train.index.names
                else None
            )
            unmatched_singleton_locs: list[int] = []

            for tk in val_entities.unique():
                locs = np.where(val_entities == tk)[0]
                if len(locs) > 1:
                    perm = rng.permutation(len(locs))
                    _assign_rows(locs, X_val, locs[perm])
                elif len(locs) == 1:
                    if train_entities is not None:
                        tk_train_locs = np.where(train_entities == tk)[0]
                        if len(tk_train_locs) > 0:
                            pick = tk_train_locs[
                                int(rng.integers(0, len(tk_train_locs)))
                            ]
                            _assign_rows(locs, X_train, np.array([pick]))
                            continue
                    unmatched_singleton_locs.append(int(locs[0]))

            if len(unmatched_singleton_locs) > 1:
                s_locs = np.asarray(unmatched_singleton_locs, dtype=int)
                perm = rng.permutation(len(s_locs))
                _assign_rows(s_locs, X_val, s_locs[perm])
            elif len(unmatched_singleton_locs) == 1:
                warnings.warn(
                    "Validation fold contains a single 1-row entity absent from training fold; "
                    "MDA permutation cannot alter this row.",
                    UserWarning,
                )
        else:
            if len(X_val_pert) > 1:
                perm_idx = rng.permutation(len(X_val_pert))
                _assign_rows(np.arange(len(X_val_pert)), X_val_pert, perm_idx)
            else:
                warnings.warn(
                    "Validation fold contains a single row; MDA permutation cannot alter this row.",
                    UserWarning,
                )

        return X_val_pert

    def evaluate_importance(
        self,
        df: pd.DataFrame,
        estimator: BaseEstimator,
        metric: Callable,
        metric_kwargs: dict | None = None,
        balance_classes: bool = True,
        greater_is_better: bool = True,
        needs_proba: bool = True,
        features: list[str] | None = None,
        raw_features: list[str] | None = None,
        cutoff_date: str | None = None,
        random_state: int | None = None,
        target_col: str | None = None,
        t1_col: str | None = None,
        weight_col: str | None = None,
    ) -> dict[int, dict[str, pd.DataFrame]]:
        """
        Runs the Macro-Regime Loop with purged CV and per-fold causal clustering.
        """
        metric_kwargs = metric_kwargs or {}
        if self.cv is None:
            raise ValueError(
                "A cross-validator 'cv' must be provided to evaluate feature importance."
            )

        active_t1_col = self.t1_col if t1_col is None else t1_col

        if cutoff_date is not None:
            df, _ = slice_purged_train(df, cutoff_date, t1_col=active_t1_col)

        active_target_col = self.target_col if target_col is None else target_col
        active_weight_col = self.weight_col if weight_col is None else weight_col
        if active_target_col is None or active_target_col not in df.columns:
            raise KeyError(
                f"Target column {active_target_col!r} not found in DataFrame."
            )
        if active_weight_col is not None and active_weight_col not in df.columns:
            raise KeyError(
                f"Weight column {active_weight_col!r} not found in DataFrame."
            )
        if active_t1_col is not None and active_t1_col not in df.columns:
            raise KeyError(f"Horizon column {active_t1_col!r} not found in DataFrame.")

        groupby_level = "ticker"
        all_features = list(features or []) + list(raw_features or [])
        if not all_features:
            raise ValueError(
                "At least one feature (transformed or raw) must be provided to evaluate_importance."
            )

        # 1. Macro-Regime Profiling & Asset Clustering (strictly on purged df)
        if isinstance(df.index, pd.MultiIndex) and groupby_level in df.index.names:
            numeric_profile_feats = (
                df[all_features].select_dtypes(include=[np.number]).columns.tolist()
            )
            if numeric_profile_feats:
                profiles = self.clusterer.compute_time_series_profiles(
                    df, numeric_profile_feats, groupby_level=groupby_level
                )
                entity_profiles = profiles.unstack(level="feature")
                entity_profiles.columns = [
                    f"{col[0]}_{col[1]}" for col in entity_profiles.columns
                ]
                self.regime_clusters_ = self.clusterer.cluster_entities(
                    entity_profiles, method="euclidean"
                )
            else:
                self.regime_clusters_ = {
                    0: df.index.get_level_values(groupby_level).unique().tolist()
                }
        else:
            self.regime_clusters_ = {0: [None]}

        seed = self.random_state if random_state is None else random_state
        rng = np.random.default_rng(seed)

        regime_results: dict[int, dict[str, pd.DataFrame]] = {}

        for regime_id, entities in self.regime_clusters_.items():
            if entities == [None]:
                df_regime = df.copy()
            else:
                df_regime = df[
                    df.index.get_level_values(groupby_level).isin(entities)
                ].copy()

            if len(df_regime) == 0:
                continue

            X = df_regime[all_features]
            y = df_regime[active_target_col]

            cv_eval = clone(self.cv) if isinstance(self.cv, BaseEstimator) else self.cv
            split_params = inspect.signature(cv_eval.split).parameters
            accepts_t1 = "t1" in split_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in split_params.values()
            )
            if active_t1_col is not None:
                if not accepts_t1:
                    raise TypeError(
                        f"t1_col={active_t1_col!r} is configured, but {type(cv_eval).__name__}.split() "
                        "does not accept a 't1' parameter."
                    )
                t1_regime = df_regime[active_t1_col]
                splits = list(cv_eval.split(df_regime, y, t1=t1_regime))
            else:
                splits = list(cv_eval.split(df_regime, y))

            if not splits:
                raise ValueError(
                    f"Cross-validator produced 0 splits for regime {regime_id}."
                )

            fold_cluster_records: list[dict[int, list[str]]] = []
            fold_sfi_records: list[dict[int, float]] = []
            fold_mda_records: list[dict[int, float]] = []
            per_feat_sfi: dict[str, list[float]] = {f: [] for f in all_features}
            per_feat_mda: dict[str, list[float]] = {f: [] for f in all_features}
            train_corr_matrices: list[pd.DataFrame] = []

            for step, (train_idx, val_idx) in enumerate(splits):
                if len(train_idx) == 0 or len(val_idx) == 0:
                    warnings.warn(
                        f"Skipping empty CV fold {step} for regime {regime_id} after purging.",
                        UserWarning,
                    )
                    continue

                X_train_raw = X.iloc[train_idx]
                X_val_raw = X.iloc[val_idx]
                y_train = y.iloc[train_idx]
                y_val = y.iloc[val_idx]

                # Fit OrdinalEncoder strictly on training fold and transform validation fold
                X_train, enc_state = FeatureClusterer.fit_ordinal_encoder(X_train_raw)
                X_val = FeatureClusterer.transform_ordinal_encoder(X_val_raw, enc_state)

                # Per-fold correlation clustering strictly on training fold
                feature_clusters = self.clusterer.cluster_entities(
                    X_train, method="correlation"
                )
                fold_cluster_records.append(
                    {
                        int(cid): [str(c) for c in cols]
                        for cid, cols in feature_clusters.items()
                    }
                )
                train_corr_matrices.append(
                    X_train.replace([np.inf, -np.inf], np.nan)
                    .corr(method="pearson")
                    .fillna(0.0)
                )

                fit_params: dict[str, Any] = {}
                val_sample_weight = (
                    df_regime[active_weight_col]
                    .iloc[val_idx]
                    .to_numpy(dtype=float, copy=True)
                    if active_weight_col is not None
                    else None
                )

                if active_weight_col is not None:
                    train_sw: np.ndarray | None = (
                        df_regime[active_weight_col]
                        .iloc[train_idx]
                        .to_numpy(dtype=float, copy=True)
                    )
                elif balance_classes:
                    train_sw = np.ones(len(y_train), dtype=float)
                else:
                    train_sw = None

                if balance_classes and train_sw is not None:
                    class_weights = compute_sample_weight("balanced", np.ravel(y_train))
                    train_sw = train_sw * class_weights

                if train_sw is not None:
                    if train_sw.sum() > 0:
                        train_sw = train_sw / train_sw.mean()
                    fit_params.update(
                        _build_sample_weight_fit_params(estimator, train_sw)
                    )

                fold_sfi: dict[int, float] = {}
                fold_mda: dict[int, float] = {}

                # --- SFI ---
                for c_id, cols in feature_clusters.items():
                    est_sfi = clone(estimator)
                    est_sfi.fit(X_train[cols], y_train, **fit_params)
                    preds = self._predict_for_metric(
                        est_sfi, X_val[cols], needs_proba, metric_kwargs
                    )
                    try:
                        score = self._eval_metric(
                            metric, y_val, preds, val_sample_weight, metric_kwargs
                        )
                    except ValueError as exc:
                        warnings.warn(
                            f"SFI metric scoring failed on regime {regime_id}, fold {step}, "
                            f"cluster {c_id}: {exc}",
                            UserWarning,
                        )
                        score = np.nan
                    fold_sfi[int(c_id)] = score
                    for feat in cols:
                        per_feat_sfi[str(feat)].append(score)

                # --- MDA ---
                est_mda = clone(estimator)
                est_mda.fit(X_train, y_train, **fit_params)
                base_preds = self._predict_for_metric(
                    est_mda, X_val, needs_proba, metric_kwargs
                )
                try:
                    baseline_score = self._eval_metric(
                        metric, y_val, base_preds, val_sample_weight, metric_kwargs
                    )
                except ValueError as exc:
                    warnings.warn(
                        f"MDA baseline metric scoring failed on regime {regime_id}, "
                        f"fold {step}: {exc}",
                        UserWarning,
                    )
                    baseline_score = np.nan

                for c_id, cols in feature_clusters.items():
                    X_val_pert = self._permute_validation_columns(
                        X_val=X_val,
                        X_train=X_train,
                        cols=list(cols),
                        entity_level=groupby_level,
                        rng=rng,
                    )
                    pert_preds = self._predict_for_metric(
                        est_mda, X_val_pert, needs_proba, metric_kwargs
                    )
                    try:
                        pert_score = self._eval_metric(
                            metric, y_val, pert_preds, val_sample_weight, metric_kwargs
                        )
                    except ValueError as exc:
                        warnings.warn(
                            f"MDA perturbed metric scoring failed on regime {regime_id}, "
                            f"fold {step}, cluster {c_id}: {exc}",
                            UserWarning,
                        )
                        pert_score = np.nan

                    if greater_is_better:
                        mda = baseline_score - pert_score
                    else:
                        mda = pert_score - baseline_score
                    fold_mda[int(c_id)] = mda
                    for feat in cols:
                        per_feat_mda[str(feat)].append(mda)

                fold_sfi_records.append(fold_sfi)
                fold_mda_records.append(fold_mda)

            if not fold_cluster_records:
                raise ValueError(
                    f"All CV folds for regime {regime_id} produced empty training or validation splits."
                )

            # Aggregate cluster results across folds
            first_sets = {frozenset(cols) for cols in fold_cluster_records[0].values()}
            partitions_match = all(
                {frozenset(cols) for cols in rec.values()} == first_sets
                for rec in fold_cluster_records[1:]
            )

            sfi_agg = []
            mda_agg = []

            if partitions_match:
                canonical_clusters = fold_cluster_records[0]
                for c_id, cols in canonical_clusters.items():
                    key_set = frozenset(cols)
                    c_sfi_vals: list[float] = []
                    c_mda_vals: list[float] = []
                    for step_idx, rec in enumerate(fold_cluster_records):
                        matched_cid = next(
                            k for k, v in rec.items() if frozenset(v) == key_set
                        )
                        c_sfi_vals.append(fold_sfi_records[step_idx][matched_cid])
                        c_mda_vals.append(fold_mda_records[step_idx][matched_cid])

                    sfi_mean, sfi_std = _safe_mean_std(c_sfi_vals)
                    mda_mean, mda_std = _safe_mean_std(c_mda_vals)
                    feat_str = ", ".join(str(c) for c in cols)
                    sfi_agg.append(
                        {
                            "cluster_id": c_id,
                            "features": feat_str,
                            "sfi_mean": sfi_mean,
                            "sfi_std": sfi_std,
                        }
                    )
                    mda_agg.append(
                        {
                            "cluster_id": c_id,
                            "features": feat_str,
                            "mda_mean": mda_mean,
                            "mda_std": mda_std,
                        }
                    )
            else:
                # Consensus clusters derived strictly from mean of training-fold correlations
                mean_corr = sum(train_corr_matrices) / len(train_corr_matrices)
                np.fill_diagonal(mean_corr.values, 1.0)
                consensus_clusters = self.clusterer.cluster_correlation_matrix(
                    mean_corr
                )
                for c_id, cols in consensus_clusters.items():
                    n_folds = len(fold_cluster_records)
                    fold_sfi_means = [
                        _safe_mean_std([per_feat_sfi[str(f)][s] for f in cols])[0]
                        for s in range(n_folds)
                    ]
                    fold_mda_means = [
                        _safe_mean_std([per_feat_mda[str(f)][s] for f in cols])[0]
                        for s in range(n_folds)
                    ]
                    sfi_mean, sfi_std = _safe_mean_std(fold_sfi_means)
                    mda_mean, mda_std = _safe_mean_std(fold_mda_means)
                    feat_str = ", ".join(str(c) for c in cols)
                    sfi_agg.append(
                        {
                            "cluster_id": int(c_id),
                            "features": feat_str,
                            "sfi_mean": sfi_mean,
                            "sfi_std": sfi_std,
                        }
                    )
                    mda_agg.append(
                        {
                            "cluster_id": int(c_id),
                            "features": feat_str,
                            "mda_mean": mda_mean,
                            "mda_std": mda_std,
                        }
                    )

            regime_results[regime_id] = {
                "SFI": pd.DataFrame(sfi_agg).set_index("cluster_id"),
                "MDA": pd.DataFrame(mda_agg).set_index("cluster_id"),
            }

        self.importance_df = self._convert_results_to_table(regime_results)
        return regime_results

    @staticmethod
    def _convert_results_to_table(
        results: dict[int, dict[str, pd.DataFrame]],
    ) -> pd.DataFrame:
        """
        Converts the nested dictionary of regime results into a single consolidated DataFrame.
        """
        if not results:
            return pd.DataFrame()

        regime_dfs = []
        for inner_dict in results.values():
            sfi_df = inner_dict["SFI"]
            mda_df = inner_dict["MDA"]
            merged = sfi_df.join(mda_df[["mda_mean", "mda_std"]], how="outer")
            regime_dfs.append(merged)

        return pd.concat(regime_dfs, keys=results.keys(), axis=0)


__all__ = ["ImportanceEvaluator"]
