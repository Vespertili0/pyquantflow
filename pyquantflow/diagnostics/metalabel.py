"""
Meta-Labelling & Entropy Diagnostics

Validates whether the secondary meta-model is genuinely gating on primary
prediction uncertainty (Shannon entropy) or filtering arbitrarily.
"""

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots
from scipy.stats import spearmanr
from sklearn.metrics import auc, precision_recall_curve

from pyquantflow.core.dataset import LabelSchema

from ._renderer import PALETTE, DiagnosticResult, FigureFactory


def plot_meta_label_entropy(
    df: pd.DataFrame,
    primary_pred_col: str = "primary_pred",
    entropy_col: str = "primary_entropy",
    target_col: str = "label",
    return_col: str | None = None,
    decision_col: str = "final_decision",
    label_schema: LabelSchema | str | None = None,
    actionable_labels: Iterable[Any] | None = None,
) -> DiagnosticResult:
    """
    Renders the relationship between primary model entropy and secondary model filtering.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing predictions, entropy, labels, and final decisions.
    primary_pred_col : str, default="primary_pred"
        Column name for primary model prediction.
    entropy_col : str, default="primary_entropy"
        Column name for primary model prediction entropy.
    target_col : str, default="label"
        Column name for true labels.
    return_col : Optional[str], default=None
        Column name for returns, used for y-axis if provided.
    decision_col : str, default="final_decision"
        Column name for secondary-gated final decision.
    label_schema : Optional[LabelSchema | str], default=None
        Canonical label schema (`BINARY`, `SIGNED_TERNARY`, or `ORDINAL_TERNARY`)
        used to resolve actionable decisions and label display styling.
    actionable_labels : Optional[Iterable[Any]], default=None
        Explicit collection of decision values treated as passed/actionable.
        Takes precedence over ``label_schema`` when supplied. Defaults to ``{1}``
        when neither ``actionable_labels`` nor ``label_schema`` is specified.

    Returns
    -------
    DiagnosticResult
        Dual-panel figure with entropy scatter, decision histograms, and metadata
        including `meta_pass_rate` (acceptance fraction) and `meta_filter_rate`
        (rejection fraction = ``1.0 - meta_pass_rate``).
    """
    schema = LabelSchema(label_schema) if label_schema is not None else None
    if actionable_labels is not None:
        actionable_set = set(actionable_labels)
    elif schema is not None:
        actionable_set = set(schema.actionable_values)
    else:
        actionable_set = {1}

    fig = plotly.subplots.make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.1,
        subplot_titles=(
            "Primary Entropy vs True Target",
            "Entropy Distribution by Secondary Decision",
        ),
    )

    y_col = return_col if return_col else target_col

    if schema == LabelSchema.BINARY:
        label_colours = {1: PALETTE["tp"], 0: PALETTE["sl"]}
        label_names = {1: "Positive (1)", 0: "Negative (0)"}
    elif schema == LabelSchema.SIGNED_TERNARY:
        label_colours = {
            1: PALETTE["tp"],
            -1: PALETTE["sl"],
            0: PALETTE["timeout"],
        }
        label_names = {1: "Long (+1)", -1: "Short (-1)", 0: "Neutral (0)"}
    else:
        label_colours = {
            2: PALETTE["tp"],
            0: PALETTE["sl"],
            1: PALETTE["timeout"],
        }
        label_names = {2: "TP (2)", 0: "SL (0)", 1: "Timeout (1)"}

    unique_labels = df[target_col].dropna().unique()

    for lbl in unique_labels:
        mask = df[target_col] == lbl
        colour = label_colours.get(lbl, PALETTE["accent_1"])
        name = label_names.get(lbl, f"Label {lbl}")

        fig.add_trace(
            go.Scatter(
                x=df.loc[mask, entropy_col],
                y=df.loc[mask, y_col],
                mode="markers",
                marker={"color": colour, "size": 6, "opacity": 0.8},
                name=name,
                legendgroup="labels",
            ),
            row=1,
            col=1,
        )

    valid_decision_mask = df[decision_col].notna()
    passed_mask = valid_decision_mask & df[decision_col].isin(actionable_set)
    filtered_mask = valid_decision_mask & (~df[decision_col].isin(actionable_set))

    median_entropy_passed = float(df.loc[passed_mask, entropy_col].median())
    if not np.isnan(median_entropy_passed):
        fig.add_vline(
            x=median_entropy_passed,
            row=1,
            col=1,
            line_dash="dash",
            line_color=PALETTE["accent_1"],
            annotation_text=f"Median H (passed)={median_entropy_passed:.3f}",
            annotation_position="top right",
        )

    fig.add_trace(
        go.Histogram(
            x=df.loc[passed_mask, entropy_col],
            name="Passed",
            marker_color=PALETTE["tp"],
            opacity=0.65,
            legendgroup="decisions",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Histogram(
            x=df.loc[filtered_mask, entropy_col],
            name="Filtered",
            marker_color=PALETTE["sl"],
            opacity=0.65,
            legendgroup="decisions",
        ),
        row=2,
        col=1,
    )

    df_clean = df[[entropy_col, y_col]].dropna()
    if len(df_clean) > 2:
        entropy_return_spearman, _ = spearmanr(df_clean[entropy_col], df_clean[y_col])
    else:
        entropy_return_spearman = np.nan

    n_valid_decisions = int(valid_decision_mask.sum())
    meta_pass_rate = (
        float(passed_mask.sum() / n_valid_decisions) if n_valid_decisions > 0 else 0.0
    )
    meta_filter_rate = float(1.0 - meta_pass_rate) if n_valid_decisions > 0 else 0.0
    median_entropy_filtered = float(df.loc[filtered_mask, entropy_col].median())

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        barmode="overlay",
        xaxis_title="Primary Entropy (H)",
        xaxis2_title="Primary Entropy (H)",
        yaxis_title=y_col,
        yaxis2_title="Count",
    )

    metadata = {
        "entropy_return_spearman": float(entropy_return_spearman),
        "meta_pass_rate": meta_pass_rate,
        "meta_filter_rate": meta_filter_rate,
        "median_entropy_passed": median_entropy_passed,
        "median_entropy_filtered": median_entropy_filtered,
    }

    return DiagnosticResult(figure=fig, metadata=metadata)


def plot_meta_label_precision_recall(
    y_true: pd.Series,
    primary_preds: pd.Series,
    meta_preds: pd.Series,
    meta_probas: pd.Series,
) -> DiagnosticResult:
    """
    Plots Precision-Recall curves comparing primary and meta-filtered models.

    Parameters
    ----------
    y_true : pd.Series
        Binary true labels (1 for success, 0 for failure). Caller must binarise.
    primary_preds : pd.Series
        Primary model continuous predictions/scores.
    meta_preds : pd.Series
        Secondary model discrete predictions (unused for curve, kept for API matching).
    meta_probas : pd.Series
        Secondary model continuous probabilities.

    Returns
    -------
    DiagnosticResult
        Figure with PR curves and AUC-PR metadata.
    """
    fig = FigureFactory.create()

    p_prec, p_rec, _ = precision_recall_curve(y_true, primary_preds)
    p_auc = auc(p_rec, p_prec)

    fig.add_trace(
        go.Scatter(
            x=p_rec,
            y=p_prec,
            mode="lines",
            name=f"Primary (AUC={p_auc:.3f})",
            line={"color": PALETTE["accent_1"], "width": 2},
        )
    )

    m_prec, m_rec, _ = precision_recall_curve(y_true, meta_probas)
    m_auc = auc(m_rec, m_prec)

    fig.add_trace(
        go.Scatter(
            x=m_rec,
            y=m_prec,
            mode="lines",
            name=f"Meta-Filtered (AUC={m_auc:.3f})",
            line={"color": PALETTE["accent_2"], "width": 2},
        )
    )

    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, DM Mono, monospace", "size": 13},
        paper_bgcolor="#0F0F13",
        plot_bgcolor="#0F0F13",
        title="Precision-Recall Comparison",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis={"range": [0, 1.05]},
        yaxis={"range": [0, 1.05]},
    )

    metadata = {
        "primary_auc_pr": float(p_auc),
        "meta_auc_pr": float(m_auc),
    }

    return DiagnosticResult(figure=fig, metadata=metadata)
