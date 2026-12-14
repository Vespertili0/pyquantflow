"""
Diagnostics Package Initialisation

This package provides pure diagnostic functions for Financial Machine Learning (FinML) workflows,
including CUSUM event overlays, sample concurrency and uniqueness profiling, Triple Barrier
trajectory auditing, cross-validation leakage auditing, and multi-trial PBO analysis.
"""

from ._renderer import DiagnosticResult, DiagnosticWarning, FigureFactory
from .barriers import plot_barrier_trajectories
from .clustering import plot_feature_clusters
from .cv import plot_cv_splits, plot_fold_feature_drift
from .events import plot_cusum_events, plot_multi_asset_events
from .features import plot_downsampling_shift, plot_stationarity_profile
from .metalabel import plot_meta_label_entropy, plot_meta_label_precision_recall
from .pbo import compute_pbo, plot_cpcv_paths
from .regimes import plot_sadf_regimes
from .uniqueness import plot_sample_concurrency

__all__ = [
    "DiagnosticResult",
    "DiagnosticWarning",
    "FigureFactory",
    "compute_pbo",
    "plot_barrier_trajectories",
    "plot_cpcv_paths",
    "plot_cusum_events",
    "plot_cv_splits",
    "plot_downsampling_shift",
    "plot_feature_clusters",
    "plot_fold_feature_drift",
    "plot_meta_label_entropy",
    "plot_meta_label_precision_recall",
    "plot_multi_asset_events",
    "plot_sadf_regimes",
    "plot_sample_concurrency",
    "plot_stationarity_profile",
]
