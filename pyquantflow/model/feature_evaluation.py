import inspect
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy
import scipy.spatial.distance
import scipy.stats
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import silhouette_score

# Shared FFD + ADF utilities (canonical source: data.features.fractional_differentiation)
from pyquantflow.data.features.fractional_differentiation import (
    _adf_p_value,
    _adf_test_stat,
    adf_screened_ffd,
    frac_diff_ffd,
)
from pyquantflow.data.utils import safe_stack


def _import_tsfeatures():
    """Import ``tsfeatures`` lazily while preserving ``warnings.warn``."""
    orig_warn = warnings.warn
    try:
        from tsfeatures import tsfeatures
    finally:
        warnings.warn = orig_warn
    return tsfeatures


class StationaryTransformer(BaseEstimator, TransformerMixin):
    """
    Transforms non-stationary features using Fractional Differentiation (FFD)
    and applies z-score standardisation to normalise volatility regimes.

    Supports two z-score modes via ``z_mode``:

    * ``"rolling"`` (default) — causal rolling z-score computed per
      timestep from past data only.  Already leak-safe by construction;
      no future data enters the rolling window.  Best for financial data
      with regime shifts.
    * ``"global"`` — traditional mean / std frozen during ``fit()`` and
      projected unchanged during ``transform()``.  Suitable for use
      inside ``sklearn.pipeline.Pipeline`` objects where the
      cross-validator calls ``fit`` on training data and ``transform``
      on validation data, guaranteeing strict train/test separation.
    """

    def __init__(
        self,
        d_grid: np.ndarray = np.arange(0.0, 1.05, 0.05),
        significance_level: float = 0.05,
        rolling_z_window: int = 20,
        ffd_thres: float = 1e-4,
        z_mode: str = "rolling",
    ):
        self.d_grid = d_grid
        self.significance_level = significance_level
        self.rolling_z_window = rolling_z_window
        self.ffd_thres = ffd_thres
        self.z_mode = z_mode
        self.optimal_d_: dict[str, float] = {}
        self.z_mean_: dict[str, Any] = {}
        self.z_std_: dict[str, Any] = {}

    def _fit_column(
        self,
        col_name: str,
        col_data: pd.Series,
        is_multi_index: bool,
        index_names: list,
    ) -> tuple:
        optimal_d = 1.0
        if is_multi_index:
            # Apply FFD per ticker group to prevent cross-asset leakage,
            # then evaluate stationarity globally across the differenced panel.
            for d_candidate in self.d_grid:
                try:
                    unstacked = col_data.unstack(level="ticker")
                    diff_unstacked = unstacked.apply(
                        lambda s: frac_diff_ffd(s, d=d_candidate, thres=self.ffd_thres)
                    )
                    # Calculate ADF per ticker and aggregate using Fisher's combined probability test
                    t_stats = diff_unstacked.apply(_adf_test_stat)
                    p_values = t_stats.apply(_adf_p_value)
                    valid_p = p_values.dropna().values
                    if len(valid_p) > 0:
                        _, p_value = scipy.stats.combine_pvalues(
                            np.clip(valid_p, 1e-15, 1.0), method="fisher"
                        )
                    else:
                        p_value = 1.0
                except Exception:
                    diff_series = frac_diff_ffd(
                        col_data, d=d_candidate, thres=self.ffd_thres
                    )
                    t_stat = _adf_test_stat(diff_series)
                    p_value = _adf_p_value(t_stat)

                if p_value <= self.significance_level:
                    optimal_d = d_candidate
                    break
        else:
            # Single-asset path: delegate entirely to adf_screened_ffd
            _, optimal_d = adf_screened_ffd(
                col_data,
                d=None,
                thres=self.ffd_thres,
                significance_level=self.significance_level,
                d_grid=self.d_grid,
            )

        z_mean, z_std = None, None
        if self.z_mode == "global":
            if is_multi_index:
                try:
                    unstacked = col_data.unstack(level="ticker")
                    diff_unstacked = unstacked.apply(
                        lambda s: adf_screened_ffd(
                            s, d=optimal_d, thres=self.ffd_thres
                        )[0]
                    )
                    diff_series = safe_stack(diff_unstacked, level="ticker")
                    if diff_series.index.names != index_names:
                        diff_series = diff_series.reorder_levels(index_names)
                    diff_series = diff_series.reindex(col_data.index)
                except Exception:
                    diff_series, _ = adf_screened_ffd(
                        col_data, d=optimal_d, thres=self.ffd_thres
                    )
            else:
                diff_series, _ = adf_screened_ffd(
                    col_data, d=optimal_d, thres=self.ffd_thres
                )

            clean = diff_series.dropna()
            z_mean = float(clean.mean())
            z_std = float(clean.std())

        return col_name, optimal_d, z_mean, z_std

    def fit(self, X: pd.DataFrame, y=None):
        """
        Determines the optimal differencing order d* for each feature column.
        Groups by 'ticker' if X is a MultiIndex DataFrame to prevent leakage.

        When ``z_mode='global'``, also computes and stores per-column
        ``z_mean_`` and ``z_std_`` from the FFD-transformed training data.
        """
        is_multi_index = isinstance(X.index, pd.MultiIndex)
        index_names = list(X.index.names)

        results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(self._fit_column)(col, X[col], is_multi_index, index_names)
            for col in X.columns
        )

        for col, optimal_d, z_mean, z_std in results:
            self.optimal_d_[col] = optimal_d
            if self.z_mode == "global":
                self.z_mean_[col] = z_mean
                self.z_std_[col] = z_std

        self.feature_names_in_ = list(X.columns)

        return self

    def _transform_column(
        self,
        col_name: str,
        col_data: pd.Series,
        is_multi_index: bool,
        index_names: list,
    ) -> tuple:
        d = self.optimal_d_.get(col_name, 1.0)

        # 1. Apply FFD via adf_screened_ffd in explicit mode
        if is_multi_index:
            try:
                unstacked = col_data.unstack(level="ticker")
                diff_unstacked = unstacked.apply(
                    lambda s: adf_screened_ffd(s, d=d, thres=self.ffd_thres)[0]
                )
                diff_series = safe_stack(diff_unstacked, level="ticker")

                if diff_series.index.names != index_names:
                    diff_series = diff_series.reorder_levels(index_names)

                diff_series = diff_series.reindex(col_data.index)
            except Exception:
                diff_series, _ = adf_screened_ffd(col_data, d=d, thres=self.ffd_thres)
        else:
            diff_series, _ = adf_screened_ffd(col_data, d=d, thres=self.ffd_thres)

        # 2. Z-Score Standardisation
        if self.z_mode == "global":
            # Frozen parameters from fit()
            g_mean = self.z_mean_.get(col_name, 0.0)
            g_std = self.z_std_.get(col_name, 1.0)
            if g_std == 0 or np.isnan(g_std):
                g_std = 1.0
            z_score = (diff_series - g_mean) / g_std
        else:
            # Causal Rolling Z-Score Normalisation
            if is_multi_index:
                roll = diff_series.groupby(level="ticker")
                mean = roll.transform(lambda s: s.rolling(self.rolling_z_window).mean())
                std = roll.transform(lambda s: s.rolling(self.rolling_z_window).std())
            else:
                mean = diff_series.rolling(self.rolling_z_window).mean()
                std = diff_series.rolling(self.rolling_z_window).std()

            # To avoid division by zero for constant periods
            std = std.replace(0, np.nan)
            z_score = (diff_series - mean) / std

        return col_name, z_score

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the FFD transformation using optimal d*, followed by z-score
        standardisation (rolling or global, depending on ``z_mode``).
        """
        X_out = pd.DataFrame(index=X.index)
        is_multi_index = isinstance(X.index, pd.MultiIndex)
        index_names = list(X.index.names)

        results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(self._transform_column)(col, X[col], is_multi_index, index_names)
            for col in X.columns
        )

        for col, z_score in results:
            X_out[col] = z_score

        return X_out

    def get_feature_names_out(self, input_features=None):
        """
        Returns feature names for the transformer output.

        Implements the sklearn ``get_feature_names_out`` protocol so that
        ``StationaryTransformer`` integrates seamlessly into
        ``sklearn.pipeline.Pipeline`` objects.

        Parameters
        ----------
        input_features : array-like of str, optional
            Input feature names.  If ``None``, uses ``feature_names_in_``
            stored during ``fit()``.

        Returns
        -------
        np.ndarray of str
            Output feature names (identical to input — no columns are
            added or removed).
        """
        if input_features is not None:
            return np.asarray(input_features)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_)
        raise ValueError(
            "No feature names available. Call fit() first or provide input_features."
        )


class FeatureClusterer:
    def __init__(self, freq: int = 1) -> None:
        self.freq = freq

    def compute_time_series_profiles(
        self,
        df: pd.DataFrame,
        columns: list[str],
        groupby_level: str | None = "ticker",
    ) -> pd.DataFrame:
        """
        Uses Nixtla's tsfeatures to compute statistical metrics.
        Reshapes the MultiIndex panel data into ['unique_id', 'ds', 'y']
        before passing to tsfeatures.
        """
        if groupby_level == "ticker":
            # Use-Case B: Asset Clustering. unique_id = ticker (or ticker::feature)
            df_reset = df[columns].reset_index()
            if len(columns) == 1:
                col = columns[0]
                df_ts = df_reset.rename(
                    columns={"ticker": "unique_id", "datetime": "ds", col: "y"}
                )
                df_ts = df_ts[["unique_id", "ds", "y"]].dropna(subset=["y"])
            else:
                # Multiple columns: unique_id becomes ticker::feature
                df_melt = pd.melt(
                    df_reset,
                    id_vars=["datetime", "ticker"],
                    value_vars=columns,
                    var_name="feature",
                    value_name="y",
                )
                df_melt["unique_id"] = (
                    df_melt["ticker"].astype(str)
                    + "::"
                    + df_melt["feature"].astype(str)
                )
                df_ts = df_melt.rename(columns={"datetime": "ds"})[
                    ["unique_id", "ds", "y"]
                ].dropna(subset=["y"])
        else:
            # Use-Case A: Feature Diagnostics. unique_id = feature
            df_reset = df[columns].reset_index()
            if "datetime" in df_reset.columns:
                id_vars = ["datetime"]
                if "ticker" in df_reset.columns:
                    id_vars.append("ticker")
            else:
                df_reset["datetime"] = np.arange(len(df_reset))
                id_vars = ["datetime"]

            df_melt = pd.melt(
                df_reset,
                id_vars=id_vars,
                value_vars=columns,
                var_name="unique_id",
                value_name="y",
            )
            df_ts = df_melt.rename(columns={"datetime": "ds"})[
                ["unique_id", "ds", "y"]
            ].dropna(subset=["y"])

        # Run tsfeatures
        tsfeatures = _import_tsfeatures()
        profiles = tsfeatures(df_ts, freq=self.freq, threads=1)
        return profiles.set_index("unique_id")

    @staticmethod
    def _coerce_numeric(data: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures all columns in ``data`` are numeric before distance-matrix
        computation.  Non-numeric columns (boolean, string, object, category)
        are encoded via ``OrdinalEncoder`` so that hierarchical clustering
        does not raise a ``ValueError`` on mixed-type inputs.

        A warning is emitted listing the columns that were encoded so the
        caller is aware that ordinal encoding was applied.
        """
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [c for c in data.columns if c not in numeric_cols]

        if not non_numeric_cols:
            return data

        warnings.warn(
            f"Non-numeric columns detected in cluster_entities: {non_numeric_cols}. "
            "Applying OrdinalEncoder before distance-matrix computation. "
            "Consider pre-processing categorical features if the default ordinal "
            "encoding does not reflect their true relationship."
        )

        from sklearn.preprocessing import OrdinalEncoder

        enc = OrdinalEncoder()
        encoded = pd.DataFrame(
            enc.fit_transform(data[non_numeric_cols].astype(str)),
            columns=non_numeric_cols,
            index=data.index,
        )
        # Reconstruct in original column order
        return pd.concat([data[numeric_cols], encoded], axis=1)[data.columns]

    def cluster_entities(
        self,
        data: pd.DataFrame,
        method: str = "correlation",
        n_clusters: int | None = None,
    ) -> dict[int, list[str | int]]:
        """
        Groups entities hierarchically.
        If method == 'correlation', clusters the columns of data (features).
        If method == 'euclidean', clusters the rows of data (assets).

        Non-numeric columns (boolean, string, category) are automatically
        encoded via ``OrdinalEncoder`` before the distance matrix is
        constructed so that mixed-type feature sets do not cause a
        ``ValueError`` inside ``scipy.cluster.hierarchy``.
        """
        # Type-safe coercion: encode any non-numeric columns before clustering
        data = self._coerce_numeric(data)
        data = data.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        if method == "correlation":
            labels_list = data.columns.tolist()
            if len(labels_list) == 0:
                return {}
            if len(labels_list) == 1:
                return {1: [labels_list[0]]}
            corr = (
                data.corr(method="pearson")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
            )
            dist_vals = np.sqrt(0.5 * (1.0 - corr.clip(-1.0, 1.0).values))
            np.fill_diagonal(dist_vals, 0.0)
            dist_matrix = pd.DataFrame(
                dist_vals, index=corr.index, columns=corr.columns
            )
            condensed_dist = scipy.spatial.distance.squareform(
                dist_matrix.values, checks=False
            )
        elif method == "euclidean":
            labels_list = data.index.tolist()
            if len(labels_list) == 0:
                return {}
            if len(labels_list) == 1:
                return {1: [labels_list[0]]}
            from sklearn.preprocessing import StandardScaler

            scaled_data = StandardScaler().fit_transform(data)
            scaled_data = np.nan_to_num(scaled_data, nan=0.0, posinf=0.0, neginf=0.0)
            condensed_dist = scipy.spatial.distance.pdist(
                scaled_data, metric="euclidean"
            )
        else:
            raise ValueError(f"Unknown clustering method: {method}")

        Z = scipy.cluster.hierarchy.linkage(condensed_dist, method="ward")

        if n_clusters is None:
            best_score = -1.0
            best_n = 2
            max_clusters = max(2, len(labels_list) - 1)
            if len(labels_list) <= 2:
                n_clusters = len(labels_list)
            else:
                if method == "correlation":
                    dist_sq = dist_matrix.values
                else:
                    dist_sq = scipy.spatial.distance.squareform(condensed_dist)

                for k in range(2, max_clusters + 1):
                    labels = scipy.cluster.hierarchy.fcluster(
                        Z, k, criterion="maxclust"
                    )
                    if len(np.unique(labels)) > 1:
                        score = silhouette_score(dist_sq, labels, metric="precomputed")
                        if score > best_score:
                            best_score = score
                            best_n = k
                n_clusters = best_n

        labels = scipy.cluster.hierarchy.fcluster(Z, n_clusters, criterion="maxclust")
        clusters: dict[int, list[str | int]] = {}
        for i, lbl in enumerate(labels_list):
            if labels[i] not in clusters:
                clusters[labels[i]] = []
            clusters[labels[i]].append(lbl)

        return clusters


class ImportanceEvaluator:
    def __init__(
        self, clusterer: FeatureClusterer, cv, target_col, weight_col, t1_col
    ) -> None:
        self.clusterer = clusterer
        self.cv = cv
        self.target_col = target_col
        self.weight_col = weight_col
        self.t1_col = t1_col
        self.importance_df: pd.DataFrame | None = None
        self.regime_clusters_: dict[int, list[Any]] | None = None

    @staticmethod
    def _predict_for_metric(
        est: BaseEstimator,
        X_eval: pd.DataFrame,
        needs_proba: bool,
        metric_kwargs: dict,
    ) -> np.ndarray:
        if needs_proba and hasattr(est, "predict_proba"):
            preds = est.predict_proba(X_eval)
            expected_labels = metric_kwargs.get("labels")
            if expected_labels is not None and hasattr(est, "classes_"):
                expected_arr = np.asarray(expected_labels)
                if len(expected_arr) > 2 and preds.shape[1] < len(expected_arr):
                    padded = np.full(
                        (len(X_eval), len(expected_arr)), 1e-15, dtype=float
                    )
                    for col_i, cls_val in enumerate(est.classes_):
                        match_idx = np.where(expected_arr == cls_val)[0]
                        if len(match_idx) > 0:
                            padded[:, match_idx[0]] = preds[:, col_i]
                    padded /= padded.sum(axis=1, keepdims=True)
                    return padded
                if len(expected_arr) == 2 and preds.ndim > 1 and preds.shape[1] == 2:
                    return preds[:, 1]
            elif preds.ndim > 1 and preds.shape[1] == 2:
                return preds[:, 1]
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
                try:
                    return float(
                        metric(y_true, y_pred, sample_weight=sample_weight, **kwargs)
                    )
                except TypeError as e:
                    if "sample_weight" in str(e):
                        return float(metric(y_true, y_pred, **kwargs))
                    raise
        return float(metric(y_true, y_pred, **kwargs))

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
    ) -> dict[int, dict[str, pd.DataFrame]]:
        """
        Runs the Macro-Regime Loop.
        1. Clusters assets into regimes based on their statistical profiles.
        2. Iteratively performs Clustered MDA and SFI on each regime's data slice.

        Parameters
        ----------
        df : pd.DataFrame
            The prepared panel DataFrame (output of ``fit_transform_features``).
        estimator : BaseEstimator
            A scikit-learn-compatible estimator.
        metric : Callable
            A scoring/loss callable with signature ``metric(y_true, y_pred, **metric_kwargs)``.
        metric_kwargs : dict, optional
            Extra keyword arguments forwarded to ``metric``.
        balance_classes : bool, default True
            Whether to multiply sample weights by balanced class weights during fitting.
        greater_is_better : bool, default True
            Set to ``True`` for accuracy/score metrics (e.g. ``f1_score``, ``accuracy_score``)
            where a higher value is better.  Set to ``False`` for loss metrics
            (e.g. ``brier_score_loss``, ``log_loss``) where a lower value is better.
            This flag determines the sign convention of the MDA calculation:
            - ``True``  → importance = baseline_score − perturbed_score
            - ``False`` → importance = perturbed_score − baseline_score
        needs_proba : bool, default True
            Set to ``True`` if the metric requires probability outputs
            (e.g. ``log_loss``, ``roc_auc_score``, ``brier_score_loss``).
            Set to ``False`` if the metric operates on hard class labels
            (e.g. ``f1_score``, ``accuracy_score``).
        """
        metric_kwargs = metric_kwargs or {}
        if self.cv is None:
            raise ValueError(
                "A cross-validator 'cv' must be provided to evaluate feature importance."
            )
        groupby_level = "ticker"

        # Combined ordered list: transformed features first, then raw pass-through
        all_features = (features or []) + (raw_features or [])

        # 1. Macro-Regime Profiling & Asset Clustering
        if isinstance(df.index, pd.MultiIndex) and groupby_level in df.index.names:
            profiles = self.clusterer.compute_time_series_profiles(
                df, all_features, groupby_level=groupby_level
            )

            if len(all_features) == 1:
                entity_profiles = profiles.fillna(0)
            else:
                idx_df = profiles.index.to_series().str.split("::", n=1, expand=True)
                idx_df.columns = ["ticker", "feature"]
                profiles_copy = profiles.copy()
                profiles_copy.index = pd.MultiIndex.from_arrays(
                    [idx_df["ticker"], idx_df["feature"]]
                )
                entity_profiles = profiles_copy.unstack(level="feature")
                entity_profiles.columns = [
                    f"{col[0]}_{col[1]}" for col in entity_profiles.columns
                ]
                entity_profiles = entity_profiles.fillna(0)

            self.regime_clusters_ = self.clusterer.cluster_entities(
                entity_profiles, method="euclidean"
            )
        else:
            self.regime_clusters_ = {0: [None]}

        regime_results = {}

        for regime_id, entities in self.regime_clusters_.items():
            if entities == [None]:
                df_regime = df.copy()
            else:
                df_regime = df[
                    df.index.get_level_values(groupby_level).isin(entities)
                ].copy()

            if len(df_regime) == 0:
                continue

            # 2. Cluster Features (Multicollinearity neutralisation for this regime)
            feature_clusters = self.clusterer.cluster_entities(
                df_regime[all_features], method="correlation"
            )

            X = df_regime[all_features]
            y = df_regime[self.target_col]

            mda_scores: dict[int, list[float]] = {c_id: [] for c_id in feature_clusters}
            sfi_scores: dict[int, list[float]] = {c_id: [] for c_id in feature_clusters}

            for step, (train_idx, val_idx) in enumerate(self.cv.split(df_regime, y)):
                X_train = X.iloc[train_idx]
                X_val = X.iloc[val_idx]
                y_train = y.iloc[train_idx]
                y_val = y.iloc[val_idx]

                fit_params = {}
                val_sample_weight = None
                if self.weight_col and self.weight_col in df_regime.columns:
                    sample_weight = (
                        df_regime[self.weight_col].iloc[train_idx].values.copy()
                    )
                    val_sample_weight = (
                        df_regime[self.weight_col].iloc[val_idx].values.copy()
                    )
                    if balance_classes:
                        from sklearn.utils.class_weight import compute_sample_weight

                        class_weights = compute_sample_weight(
                            "balanced", np.ravel(y_train)
                        )
                        sample_weight = sample_weight * class_weights
                    if sample_weight.sum() > 0:
                        sample_weight = sample_weight / sample_weight.mean()

                    if hasattr(estimator, "steps"):
                        final_step = estimator.steps[-1][0]
                        fit_params[f"{final_step}__sample_weight"] = sample_weight
                    else:
                        fit_params["sample_weight"] = sample_weight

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
                    except Exception:
                        score = np.nan
                    sfi_scores[c_id].append(score)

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
                except Exception:
                    baseline_score = np.nan

                rng = np.random.default_rng(42)
                for c_id, cols in feature_clusters.items():
                    X_val_pert = X_val.copy()
                    if (
                        isinstance(X_val_pert.index, pd.MultiIndex)
                        and (
                            "ticker" in X_val_pert.index.names
                            or (groupby_level and groupby_level in X_val_pert.index.names)
                        )
                    ):
                        entity_level = (
                            "ticker"
                            if "ticker" in X_val_pert.index.names
                            else groupby_level
                        )
                        tickers = X_val_pert.index.get_level_values(entity_level).unique()
                        col_locs = X_val_pert.columns.get_indexer(cols)
                        for tk in tickers:
                            mask = (
                                X_val_pert.index.get_level_values(entity_level) == tk
                            )
                            locs = np.where(mask)[0]
                            if len(locs) > 1:
                                perm = rng.permutation(len(locs))
                                X_val_pert.iloc[locs, col_locs] = (
                                    X_val.iloc[locs[perm]][cols].to_numpy()
                                )
                    else:
                        perm_idx = rng.permutation(len(X_val_pert))
                        X_val_pert[cols] = X_val_pert[cols].iloc[perm_idx].to_numpy()

                    pert_preds = self._predict_for_metric(
                        est_mda, X_val_pert, needs_proba, metric_kwargs
                    )

                    try:
                        pert_score = self._eval_metric(
                            metric, y_val, pert_preds, val_sample_weight, metric_kwargs
                        )
                    except Exception:
                        pert_score = np.nan

                    # greater_is_better=True  (accuracy/score): importance = drop in performance
                    # greater_is_better=False (loss metric):     importance = rise in loss
                    if greater_is_better:
                        mda = baseline_score - pert_score
                    else:
                        mda = pert_score - baseline_score
                    mda_scores[c_id].append(mda)

            # Aggregate results for this regime
            results = {}
            sfi_agg = []
            for c_id, cols in feature_clusters.items():
                sfi_agg.append(
                    {
                        "cluster_id": c_id,
                        "features": ", ".join(str(c) for c in cols),
                        "sfi_mean": np.mean(sfi_scores[c_id]),
                        "sfi_std": np.std(sfi_scores[c_id]),
                    }
                )
            results["SFI"] = pd.DataFrame(sfi_agg).set_index("cluster_id")

            mda_agg = []
            for c_id, cols in feature_clusters.items():
                mda_agg.append(
                    {
                        "cluster_id": c_id,
                        "features": ", ".join(str(c) for c in cols),
                        "mda_mean": np.mean(mda_scores[c_id]),
                        "mda_std": np.std(mda_scores[c_id]),
                    }
                )
            results["MDA"] = pd.DataFrame(mda_agg).set_index("cluster_id")

            regime_results[regime_id] = results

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

            # Join SFI and MDA on cluster_id, keeping the features list from one side
            merged = sfi_df.join(mda_df[["mda_mean", "mda_std"]], how="outer")
            regime_dfs.append(merged)

        return pd.concat(regime_dfs, keys=results.keys(), axis=0)


class FeatureEvaluator:
    """
    A pipeline manager for financial feature diagnosis, transformation,
    clustering, and out-of-sample evaluation.
    """

    def __init__(
        self,
        features: list[str],
        target_col: str | None = None,
        weight_col: str | None = None,
        t1_col: str | None = None,
        cv: BaseEstimator | None = None,
        significance_level: float = 0.05,
        freq: int = 1,
        memory_threshold: float = 0.10,
        raw_features: list[str] | None = None,
    ):
        """
        Parameters
        ----------
        features : List[str]
            Columns to be fractionally differentiated and screened by Gate 1
            (ACF1 memory check) via ``StationaryTransformer``.
        raw_features : Optional[List[str]], default None
            Columns that bypass the ``StationaryTransformer`` entirely and are
            passed through as-is.  No FFD, no rolling z-score, and no Gate 1
            ACF1 pruning is applied.  Useful for natively stationary features
            such as microstructure spreads, volume, or categorical metadata.
        """
        self.features = list(features)
        self.raw_features: list[str] = list(raw_features) if raw_features else []
        self.target_col = target_col
        self.weight_col = weight_col
        self.t1_col = t1_col
        self.cv = cv
        self.significance_level = significance_level
        self.freq = freq
        self.memory_threshold = memory_threshold
        self.stationary_transformer = StationaryTransformer(
            significance_level=self.significance_level
        )
        self._clusterer = FeatureClusterer(freq=self.freq)
        self._importance = ImportanceEvaluator(
            clusterer=self._clusterer,
            cv=self.cv,
            target_col=self.target_col,
            weight_col=self.weight_col,
            t1_col=self.t1_col,
        )

    @property
    def importance_df(self):
        return self._importance.importance_df

    @importance_df.setter
    def importance_df(self, value):
        self._importance.importance_df = value

    @property
    def regime_clusters_(self):
        return self._importance.regime_clusters_

    def compute_time_series_profiles(
        self,
        df: pd.DataFrame,
        columns: list[str],
        groupby_level: str | None = "ticker",
    ) -> pd.DataFrame:
        return self._clusterer.compute_time_series_profiles(df, columns, groupby_level)

    @staticmethod
    def _coerce_numeric(data: pd.DataFrame) -> pd.DataFrame:
        return FeatureClusterer._coerce_numeric(data)

    @staticmethod
    def _convert_results_to_table(
        results: dict[int, dict[str, pd.DataFrame]],
    ) -> pd.DataFrame:
        return ImportanceEvaluator._convert_results_to_table(results)

    def fit_transform_features(
        self, df: pd.DataFrame, cutoff_date: str | None = None
    ) -> pd.DataFrame:
        """
        Dual-path feature ingestion:

        **Transform path** (``self.features``)
            1. Apply ``StationaryTransformer`` (FFD + rolling z-score).
            2. Gate 1 Pruning — drop features whose autocorrelation magnitude
               ``|ACF1|`` falls below ``self.memory_threshold`` or where
               autocorrelation is undefined/NaN (zero-information/constant feature).
               ``self.features`` is updated in-place to reflect survivors.

        **Raw pass-through path** (``self.raw_features``)
            Columns are extracted from ``df`` unchanged.  No FFD,
            no rolling z-score, and no ACF1 pruning is applied.
            ``self.raw_features`` is **never mutated** by this method.

        Both paths are concatenated with metadata columns and returned as a
        single unified DataFrame.

        NaNs generated by FFD are propagated to preserve panel integrity.
        """
        # --- Transform path ---
        X = df[self.features]

        if cutoff_date is not None:
            if isinstance(X.index, pd.MultiIndex) and "datetime" in X.index.names:
                dt_vals = pd.to_datetime(
                    X.index.get_level_values("datetime"), utc=True
                )
            else:
                dt_vals = pd.to_datetime(X.index, utc=True)
            cutoff_ts = pd.to_datetime(cutoff_date, utc=True)
            train_mask = dt_vals < cutoff_ts
            X_fit = X[train_mask] if train_mask.any() else X
        else:
            train_mask = None
            X_fit = X

        self.stationary_transformer.fit(X_fit)
        X_trans = self.stationary_transformer.transform(X)
        X_gate1 = (
            X_trans[train_mask]
            if (train_mask is not None and train_mask.any())
            else X_trans
        )

        # Gate 1 Pruning: memory check (ACF1)
        # We evaluate ACF1 per ticker and aggregate with Fisher's z-transformation.
        # Zero-information features (constant or all-NaN autocorrelation) are pruned.
        valid_features = []
        for feat in self.features:
            try:
                if (
                    isinstance(X_gate1.index, pd.MultiIndex)
                    and "ticker" in X_gate1.index.names
                ):
                    r_series = (
                        X_gate1[feat]
                        .groupby(level="ticker")
                        .apply(lambda s: s.autocorr(lag=1))
                    )
                    r_valid = r_series.dropna().values
                    if len(r_valid) > 0:
                        # Fisher's z-transformation for unbiased Pearson correlation aggregation
                        z = np.arctanh(np.clip(r_valid, -0.9999, 0.9999))
                        z_mean = np.mean(z)
                        acf1_val = float(np.tanh(z_mean))
                    else:
                        acf1_val = np.nan
                else:
                    r_val = X_gate1[feat].autocorr(lag=1)
                    acf1_val = float(r_val) if pd.notna(r_val) else np.nan
            except (ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
                acf1_val = np.nan

            if (
                pd.notna(acf1_val)
                and np.isfinite(acf1_val)
                and abs(acf1_val) > self.memory_threshold
            ):
                valid_features.append(feat)
            else:
                if pd.isna(acf1_val) or not np.isfinite(acf1_val):
                    reason = "undefined or NaN autocorrelation (zero-information/constant feature)"
                else:
                    reason = (
                        f"|ACF1| = {abs(acf1_val):.4f} <= threshold {self.memory_threshold:.4f}"
                    )
                warnings.warn(
                    f"Feature '{feat}' failed Gate 1 memory check ({reason}) and was dropped."
                )

        self.features = valid_features
        X_trans = X_trans[self.features]

        # --- Raw pass-through path ---
        frames_to_concat = [X_trans]
        if self.raw_features:
            # Validate that all requested raw columns exist in df
            missing = [c for c in self.raw_features if c not in df.columns]
            if missing:
                raise KeyError(
                    f"raw_features columns not found in DataFrame: {missing}"
                )
            frames_to_concat.append(df[self.raw_features])

        # Merge back with targets and metadata
        cols_to_keep = [
            c for c in [self.target_col, self.weight_col, self.t1_col] if c is not None
        ]
        if cols_to_keep:
            frames_to_concat.append(df[cols_to_keep])
        df_out = pd.concat(frames_to_concat, axis=1)

        # We do NOT drop NaNs here. They are propagated to preserve panel integrity.
        return df_out

    def cluster_entities(
        self,
        data: pd.DataFrame,
        method: str = "correlation",
        n_clusters: int | None = None,
    ) -> dict[int, list[str | int]]:
        return self._clusterer.cluster_entities(data, method, n_clusters)

    def evaluate_importance(
        self,
        df: pd.DataFrame,
        estimator: BaseEstimator,
        metric: Callable,
        metric_kwargs: dict | None = None,
        balance_classes: bool = True,
        greater_is_better: bool = True,
        needs_proba: bool = True,
    ) -> dict[int, dict[str, pd.DataFrame]]:
        return self._importance.evaluate_importance(
            df,
            estimator,
            metric,
            metric_kwargs,
            balance_classes,
            greater_is_better,
            needs_proba,
            features=self.features,
            raw_features=self.raw_features,
        )
