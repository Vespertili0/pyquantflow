"""Time-series profiling and hierarchical clustering for assets and features."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy
import scipy.spatial.distance
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


def _import_tsfeatures():
    """Import ``tsfeatures`` lazily while preserving ``warnings.warn``."""
    orig_warn = warnings.warn
    try:
        from tsfeatures import tsfeatures
    finally:
        warnings.warn = orig_warn
    return tsfeatures


class FeatureClusterer:
    """Computes time-series meta-features and performs hierarchical clustering."""

    def __init__(
        self,
        freq: int = 1,
        homogeneous_silhouette_threshold: float = 0.25,
    ) -> None:
        self.freq = freq
        self.homogeneous_silhouette_threshold = homogeneous_silhouette_threshold

    def compute_time_series_profiles(
        self,
        df: pd.DataFrame,
        columns: list[str],
        groupby_level: str | None = "ticker",
    ) -> pd.DataFrame:
        """
        Uses Nixtla's ``tsfeatures`` to compute statistical metrics.

        When ``groupby_level`` is present in a MultiIndex DataFrame, always
        returns a DataFrame indexed by a unified ``MultiIndex([groupby_level, "feature"])``
        preserving original entity identifier types regardless of whether one or
        multiple columns are supplied.

        When ``groupby_level`` is ``None`` on a multi-entity panel, profiles are
        computed per ``(ticker, feature)`` and averaged across entities per
        feature so duplicate timestamps never interleave.
        """
        if not columns:
            raise ValueError("columns must be a non-empty list of column names.")

        tsfeatures = _import_tsfeatures()

        if (
            groupby_level is not None
            and isinstance(df.index, pd.MultiIndex)
            and groupby_level in df.index.names
        ):
            dt_level = "datetime" if "datetime" in df.index.names else None
            frames: list[pd.DataFrame] = []
            id_to_pair: dict[str, tuple[Any, str]] = {}
            uid_counter = 0

            for entity_val, group in df.groupby(level=groupby_level, sort=False):
                sub = group.droplevel(groupby_level)
                if dt_level is not None and dt_level in sub.index.names:
                    sub = sub.sort_index()
                    ds_base = sub.index
                else:
                    ds_base = pd.Index(np.arange(len(sub)))

                for col in columns:
                    uid = f"__uid_{uid_counter}"
                    uid_counter += 1
                    id_to_pair[uid] = (entity_val, col)
                    y_vals = sub[col]
                    part = pd.DataFrame(
                        {
                            "unique_id": uid,
                            "ds": ds_base,
                            "y": y_vals.to_numpy(),
                        }
                    ).dropna(subset=["y"])
                    if len(part) > 0:
                        frames.append(part)

            if not frames:
                return pd.DataFrame(
                    index=pd.MultiIndex.from_tuples(
                        [], names=[groupby_level, "feature"]
                    )
                )

            df_ts = pd.concat(frames, ignore_index=True)
            profiles = tsfeatures(df_ts, freq=self.freq, threads=1)
            mapped_pairs = [id_to_pair[uid] for uid in profiles["unique_id"]]
            profiles = profiles.drop(columns=["unique_id"])
            profiles.index = pd.MultiIndex.from_tuples(
                mapped_pairs, names=[groupby_level, "feature"]
            )
            return profiles

        # Multi-asset panel with groupby_level=None: compute per (ticker, feature)
        # and average across entities so duplicate ds never interleave.
        if isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names:
            per_entity = self.compute_time_series_profiles(
                df, columns=columns, groupby_level="ticker"
            )
            if per_entity.empty:
                return pd.DataFrame(index=pd.Index([], name="unique_id"))
            numeric_cols = per_entity.select_dtypes(include=[np.number]).columns
            grouped = (
                per_entity[numeric_cols].groupby(level="feature", sort=False).mean()
            )
            grouped.index.name = "unique_id"
            return grouped

        # Single-entity DataFrame
        work = df[columns].copy()
        if isinstance(work.index, pd.DatetimeIndex):
            if not work.index.is_unique:
                raise ValueError(
                    "Duplicate timestamps detected in single-entity index when computing time-series profiles."
                )
            work = work.sort_index()
            ds_vals = work.index
        else:
            ds_vals = pd.Index(np.arange(len(work)))

        frames = []
        for col in columns:
            part = pd.DataFrame(
                {
                    "unique_id": col,
                    "ds": ds_vals,
                    "y": work[col].to_numpy(),
                }
            ).dropna(subset=["y"])
            if len(part) > 0:
                frames.append(part)

        if not frames:
            return pd.DataFrame(index=pd.Index([], name="unique_id"))

        df_ts = pd.concat(frames, ignore_index=True)
        profiles = tsfeatures(df_ts, freq=self.freq, threads=1)
        return profiles.set_index("unique_id")

    @staticmethod
    def fit_ordinal_encoder(
        data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        """
        Fit an ``OrdinalEncoder`` on non-numeric columns of ``data`` (training fold)
        and return the encoded DataFrame together with the fitted encoder state.
        """
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [c for c in data.columns if c not in numeric_cols]

        if not non_numeric_cols:
            return data, None

        warnings.warn(
            f"Non-numeric columns detected in cluster_entities: {non_numeric_cols}. "
            "Applying OrdinalEncoder before distance-matrix computation. "
            "Consider pre-processing categorical features if the default ordinal "
            "encoding does not reflect their true relationship."
        )

        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        encoded = pd.DataFrame(
            enc.fit_transform(data[non_numeric_cols].astype(str)),
            columns=non_numeric_cols,
            index=data.index,
        )
        ordered = pd.concat([data[numeric_cols], encoded], axis=1)[data.columns]
        return ordered, {"cols": non_numeric_cols, "encoder": enc}

    @staticmethod
    def transform_ordinal_encoder(
        data: pd.DataFrame,
        encoder_state: dict[str, Any] | None,
    ) -> pd.DataFrame:
        """Transform validation/test data using an already-fitted ``OrdinalEncoder``."""
        if encoder_state is None:
            return data
        non_numeric_cols: list[str] = encoder_state["cols"]
        enc: OrdinalEncoder = encoder_state["encoder"]
        numeric_cols = [c for c in data.columns if c not in non_numeric_cols]
        encoded = pd.DataFrame(
            enc.transform(data[non_numeric_cols].astype(str)),
            columns=non_numeric_cols,
            index=data.index,
        )
        return pd.concat([data[numeric_cols], encoded], axis=1)[data.columns]

    @staticmethod
    def _coerce_numeric(data: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures all columns in ``data`` are numeric before distance-matrix
        computation via ``OrdinalEncoder``.
        """
        encoded, _ = FeatureClusterer.fit_ordinal_encoder(data)
        return encoded

    def cluster_correlation_matrix(
        self,
        corr_df: pd.DataFrame,
        n_clusters: int | None = None,
    ) -> dict[int, list[str | int]]:
        """
        Hierarchically cluster features directly from a precomputed ``p x p``
        correlation matrix without re-computing pairwise correlations.
        """
        labels_list = corr_df.columns.tolist()
        if len(labels_list) == 0:
            return {}
        if len(labels_list) == 1:
            return {1: [labels_list[0]]}

        corr_vals = corr_df.replace([np.inf, -np.inf], np.nan).to_numpy(
            dtype=float, copy=True
        )
        corr_vals = np.where(np.isnan(corr_vals), 0.0, corr_vals)
        np.fill_diagonal(corr_vals, 1.0)
        corr_vals = np.clip(corr_vals, -1.0, 1.0)

        dist_vals = np.sqrt(0.5 * (1.0 - corr_vals))
        np.fill_diagonal(dist_vals, 0.0)
        condensed_dist = scipy.spatial.distance.squareform(dist_vals, checks=False)

        if n_clusters is None:
            if np.allclose(condensed_dist, 0.0, atol=1e-8):
                return {1: list(labels_list)}
            if len(labels_list) == 2:
                if corr_vals[0, 1] > 0.5:
                    return {1: list(labels_list)}
                return {1: [labels_list[0]], 2: [labels_list[1]]}

        Z = scipy.cluster.hierarchy.linkage(condensed_dist, method="ward")

        if n_clusters is None:
            best_score = -1.0
            best_n = 2
            max_clusters = max(2, len(labels_list) - 1)
            for k in range(2, max_clusters + 1):
                labels = scipy.cluster.hierarchy.fcluster(Z, k, criterion="maxclust")
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(dist_vals, labels, metric="precomputed")
                    if score > best_score:
                        best_score = score
                        best_n = k
            n_clusters = best_n

        labels = scipy.cluster.hierarchy.fcluster(Z, n_clusters, criterion="maxclust")
        clusters: dict[int, list[str | int]] = {}
        for i, lbl in enumerate(labels_list):
            cid = int(labels[i])
            if cid not in clusters:
                clusters[cid] = []
            clusters[cid].append(lbl)
        return clusters

    def cluster_entities(
        self,
        data: pd.DataFrame,
        method: str = "correlation",
        n_clusters: int | None = None,
    ) -> dict[int, list[str | int]]:
        """
        Groups entities hierarchically.
        If ``method == 'correlation'``, clusters the columns of ``data`` (features).
        If ``method == 'euclidean'``, clusters the rows of ``data`` (assets).
        """
        data = self._coerce_numeric(data)
        data = data.replace([np.inf, -np.inf], np.nan)

        if method == "correlation":
            if len(data.columns) <= 1:
                return self.cluster_correlation_matrix(
                    pd.DataFrame(index=data.columns, columns=data.columns),
                    n_clusters=n_clusters,
                )
            corr_df = data.corr(method="pearson")
            return self.cluster_correlation_matrix(corr_df, n_clusters=n_clusters)

        if method != "euclidean":
            raise ValueError(f"Unknown clustering method: {method}")

        labels_list = data.index.tolist()
        if len(labels_list) == 0:
            return {}
        if len(labels_list) == 1:
            return {1: [labels_list[0]]}

        work = data.dropna(axis=1, how="all")
        if work.shape[1] == 0:
            return {1: list(labels_list)}
        work = work.fillna(work.median(axis=0))

        scaled_data = StandardScaler().fit_transform(work)
        scaled_data = np.nan_to_num(scaled_data, nan=0.0, posinf=0.0, neginf=0.0)
        condensed_dist = scipy.spatial.distance.pdist(scaled_data, metric="euclidean")

        if n_clusters is None:
            if np.allclose(condensed_dist, 0.0, atol=1e-8):
                return {1: list(labels_list)}
            if len(labels_list) == 2:
                return {1: list(labels_list)}

        Z = scipy.cluster.hierarchy.linkage(condensed_dist, method="ward")

        if n_clusters is None:
            best_score = -1.0
            best_n = 2
            max_clusters = max(2, len(labels_list) - 1)
            dist_sq = scipy.spatial.distance.squareform(condensed_dist)

            for k in range(2, max_clusters + 1):
                labels = scipy.cluster.hierarchy.fcluster(Z, k, criterion="maxclust")
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(dist_sq, labels, metric="precomputed")
                    if score > best_score:
                        best_score = score
                        best_n = k

            if best_score < self.homogeneous_silhouette_threshold:
                return {1: list(labels_list)}
            n_clusters = best_n

        labels = scipy.cluster.hierarchy.fcluster(Z, n_clusters, criterion="maxclust")
        clusters: dict[int, list[str | int]] = {}
        for i, lbl in enumerate(labels_list):
            cid = int(labels[i])
            if cid not in clusters:
                clusters[cid] = []
            clusters[cid].append(lbl)

        return clusters


__all__ = [
    "FeatureClusterer",
    "_import_tsfeatures",
]
