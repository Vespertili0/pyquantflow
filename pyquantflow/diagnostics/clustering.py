"""
Clustering & Multicollinearity Diagnostics

Visualises feature cluster structures and Importance scores (MDA/SFI) side-by-side
to help resolve multicollinearity distortion.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots
import scipy.cluster.hierarchy as sch
import scipy.spatial.distance as ssd

from ._renderer import PALETTE, DiagnosticResult


def _pooled_std(means: pd.Series, stds: pd.Series) -> float:
    """Computes pooled standard deviation across regimes via Law of Total Variance."""
    m = means.to_numpy(dtype=float)
    s = stds.to_numpy(dtype=float)
    valid = np.isfinite(m) & np.isfinite(s)
    if not np.any(valid):
        return 0.0
    m = m[valid]
    s = s[valid]
    return float(np.sqrt(max(0.0, float(np.mean(s**2)) + float(np.var(m, ddof=0)))))


def _normalise_cluster_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``cluster_id`` and ``features`` columns exist without duplicates."""
    out = df.copy()
    if "cluster_id" not in out.columns:
        if (
            "index" in out.columns
            and "features" in out.columns
            and pd.api.types.is_integer_dtype(out["index"])
        ):
            out = out.rename(columns={"index": "cluster_id"})
        else:
            out["cluster_id"] = np.arange(len(out))
    if "features" not in out.columns:
        if "index" in out.columns:
            out = out.rename(columns={"index": "features"})
        else:
            out["features"] = out.index.astype(str)
    return out


def _aggregate_regimes(df_all: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates cluster importance across regimes without cross-regime cluster_id
    label-switching corruption, using pooled dispersion for standard deviations.
    """
    if df_all.empty:
        return pd.DataFrame(
            columns=[
                "cluster_id",
                "features",
                "sfi_mean",
                "sfi_std",
                "mda_mean",
                "mda_std",
            ]
        )

    work = _normalise_cluster_frame(df_all)

    # Canonicalise feature membership so permuted cluster_ids across regimes align cleanly
    work["_canonical_features"] = work["features"].apply(
        lambda val: ", ".join(
            sorted(f.strip() for f in str(val).split(",") if f.strip())
        )
    )

    rows = []
    used_ids: set[int] = set()
    next_id = 1
    for feat_key, grp in work.groupby("_canonical_features", sort=True):
        candidate_ids = sorted(int(c) for c in grp["cluster_id"].dropna().unique())
        if len(candidate_ids) == 1 and candidate_ids[0] not in used_ids:
            cid = candidate_ids[0]
        else:
            while next_id in used_ids:
                next_id += 1
            cid = next_id
            next_id += 1
        used_ids.add(cid)

        rows.append(
            {
                "cluster_id": cid,
                "features": feat_key,
                "sfi_mean": float(grp["sfi_mean"].mean()),
                "sfi_std": _pooled_std(grp["sfi_mean"], grp["sfi_std"]),
                "mda_mean": float(grp["mda_mean"].mean()),
                "mda_std": _pooled_std(grp["mda_mean"], grp["mda_std"]),
            }
        )

    return pd.DataFrame(rows)


def plot_feature_clusters(
    regime_results: dict[int, dict[str, pd.DataFrame]] | pd.DataFrame,
    correlation_matrix: pd.DataFrame,
    linkage_matrix: np.ndarray | None = None,
    method: str = "ward",
    regime_id: int | None = None,
) -> DiagnosticResult:
    """
    Renders a dendrogram-ordered correlation heatmap alongside cluster importance scores.

    Parameters
    ----------
    regime_results : dict or pd.DataFrame
        Either the raw nested dict from `evaluate_importance()` or the
        consolidated `importance_df` from `FeatureEvaluator`.
    correlation_matrix : pd.DataFrame
        Pearson correlation matrix of the features.
    linkage_matrix : Optional[np.ndarray], default=None
        Pre-computed linkage matrix. If None, it is computed internally.
    method : str, default="ward"
        Linkage method to use if computing linkage internally.
    regime_id : Optional[int], default=None
        Specific regime ID to plot. If None, aggregates across all regimes
        by canonical feature membership with pooled dispersion.

    Returns
    -------
    DiagnosticResult
        Dual-panel figure with correlation heatmap and importance bar chart.
    """
    # 1. Prepare Data
    if isinstance(regime_results, pd.DataFrame):
        if regime_results.index.nlevels > 1:
            if regime_id is not None:
                df = regime_results.loc[regime_id].copy().reset_index()
            else:
                df_flat = regime_results.reset_index()
                if "cluster_id" not in df_flat.columns:
                    # Fallback to second index level name
                    level_col = regime_results.index.names[1] or "level_1"
                    df_flat = df_flat.rename(columns={level_col: "cluster_id"})
                df = _aggregate_regimes(df_flat)
        else:
            df = regime_results.copy().reset_index()
    else:
        if regime_id is not None:
            if regime_id not in regime_results:
                raise KeyError(f"Regime {regime_id} not found in regime_results")

            sfi_df = regime_results[regime_id]["SFI"]
            mda_df = regime_results[regime_id]["MDA"]
            df = sfi_df.join(mda_df[["mda_mean", "mda_std"]], how="outer").reset_index()
        else:
            regime_dfs = []
            for inner_dict in regime_results.values():
                sfi_df = inner_dict["SFI"]
                mda_df = inner_dict["MDA"]
                merged = sfi_df.join(mda_df[["mda_mean", "mda_std"]], how="outer")
                regime_dfs.append(merged)

            df_all = (
                pd.concat(regime_dfs, axis=0).reset_index()
                if regime_dfs
                else pd.DataFrame()
            )
            df = _aggregate_regimes(df_all)

    df = _normalise_cluster_frame(df)

    # Build cluster assignments map
    cluster_assignments = {}
    for _, row in df.iterrows():
        c_id = int(row["cluster_id"])
        features_str = str(row["features"])
        for feat in (f.strip() for f in features_str.split(",") if f.strip()):
            cluster_assignments[feat] = c_id

    # 2. Linkage Computation (preserve 1.0 diagonal on constant features before distance)
    n_corr = len(correlation_matrix)
    if n_corr < 2:
        leaves = list(range(n_corr))
    else:
        if linkage_matrix is None:
            corr_clean = (
                correlation_matrix.fillna(0.0)
                .clip(-1.0, 1.0)
                .to_numpy(dtype=float, copy=True)
            )
            np.fill_diagonal(corr_clean, 1.0)
            dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr_clean)))
            np.fill_diagonal(dist, 0.0)
            condensed = ssd.squareform(dist, checks=False)
            linkage_matrix = sch.linkage(condensed, method=method)

        # Get dendrogram leaf ordering
        dendro = sch.dendrogram(linkage_matrix, no_plot=True)
        leaves = dendro["leaves"]

    # Reorder correlation matrix
    ordered_labels = [correlation_matrix.columns[i] for i in leaves]
    reordered_corr = correlation_matrix.iloc[leaves, leaves]

    # 3. Build Figure
    fig = plotly.subplots.make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=(
            "Feature Correlation (Dendrogram Sorted)",
            "Cluster Importance (MDA vs SFI)",
        ),
        horizontal_spacing=0.1,
    )

    # Left panel: Heatmap
    fig.add_trace(
        go.Heatmap(
            z=reordered_corr.values,
            x=ordered_labels,
            y=ordered_labels,
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            showscale=True,
            colorbar={"title": "Correlation", "x": 0.5, "thickness": 15},
        ),
        row=1,
        col=1,
    )

    # Right panel: Bar Chart
    PALETTE_LIST = list(PALETTE.values())
    sorted_cluster_ids = sorted(df["cluster_id"].unique())
    cluster_colour = {
        cid: PALETTE_LIST[i % len(PALETTE_LIST)]
        for i, cid in enumerate(sorted_cluster_ids)
    }

    for _, row in df.iterrows():
        cid = int(row["cluster_id"])
        c_colour = cluster_colour[cid]
        c_name = f"Cluster {cid}"

        # MDA Bar
        fig.add_trace(
            go.Bar(
                name=f"{c_name} MDA",
                x=[row["mda_mean"]],
                y=[c_name],
                error_x={"type": "data", "array": [row["mda_std"]], "visible": True},
                marker_color=c_colour,
                orientation="h",
                legendgroup=c_name,
            ),
            row=1,
            col=2,
        )

        # SFI Bar
        fig.add_trace(
            go.Bar(
                name=f"{c_name} SFI",
                x=[row["sfi_mean"]],
                y=[c_name],
                error_x={"type": "data", "array": [row["sfi_std"]], "visible": True},
                marker_color=c_colour,
                marker_pattern_shape="/",
                orientation="h",
                legendgroup=c_name,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        barmode="group",
        height=600,
    )

    # Find top cluster
    if len(df) > 0 and "mda_mean" in df.columns and df["mda_mean"].notna().any():
        top_idx = df["mda_mean"].idxmax()
        top_cluster_id = int(df.loc[top_idx, "cluster_id"])
        top_cluster_mda = float(df.loc[top_idx, "mda_mean"])
    else:
        top_cluster_id = -1
        top_cluster_mda = 0.0

    metadata = {
        "cluster_assignments": cluster_assignments,
        "top_cluster_id": top_cluster_id,
        "top_cluster_mda": top_cluster_mda,
        "n_clusters": len(sorted_cluster_ids),
        "n_features": len(correlation_matrix.columns),
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
