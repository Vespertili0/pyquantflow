# Module Directory

Every module page in `pyquantflow` combines a concise architectural overview, a self-contained offline working example (using synthetic data or `:memory:` SQLite), and the auto-generated `mkdocstrings` API reference.

| Module Page | Python Package(s) | Summary |
| --- | --- | --- |
| [Core Contracts & Panel Primitives](core.md) | `pyquantflow.core` | Immutable `QuantDataset`, `TrainTestSplit`, `LabelSchema`, UTC panel helpers, and canonical defaults. |
| [Market Data & Collections](database.md) | `pyquantflow.data.database`, `pyquantflow.data.quarterly_pull`, `pyquantflow.collection.asx` | SQLite OHLCV persistence, corporate-action split reconciliation, quarterly retrieval, and ASX ticker universes. |
| [Features & Microstructure](features.md) | `pyquantflow.data.features`, `pyquantflow.data.utils`, `pyquantflow.data.sk_transformers` | `FRACTIONAL_DIFF`, `SADF_JAX`, `CORWIN_SCHULTZ`, `ROLL_MEASURE`, `ICHIMOKU`, `ROGERSATCHELL`, `EMA_RIBBON`, `DualGatePipelineFactory`, `pipe_indicator`, and scikit-learn transformers. |
| [Labelling, CUSUM & Sample Weights](labels.md) | `pyquantflow.data.labels` | Intrabar Triple-Barrier labelling, JAX Trend Scanning, Symmetric CUSUM sampling/calibration, and half-open `(t0, t1]` sample weights. |
| [Asset Organiser](assetorganiser.md) | `pyquantflow.data.assetorganiser`, `pyquantflow.data.pipelinedataorganiser` | Multi-asset panel lifecycle (`PipelineStage`), purged `t1 < cutoff_date` slicing, purged OOF bridging, and deprecated compatibility wrapper. |
| [Feature Evaluation (Dual-Gate)](feature_evaluation.md) | `pyquantflow.model.feature_evaluation` | Two-gate stationarity screening, hierarchical feature clustering, and out-of-sample Clustered MDA / SFI importance. |
| [Purged Cross-Validation](cross_validation.md) | `pyquantflow.model.cross_validation` | `PurgedKFoldCV` and `CombinatorialPurgedKFold` with temporal-block slicing, horizon purging, embargo, and per-call `t1` routing. |
| [Training, Manager & Classifiers](training.md) | `pyquantflow.model.training`, `pyquantflow.model.manager`, `pyquantflow.model.classifier` | Optuna optimisation, `ClassifierEngine` with MLflow/`skops` registration, `derive_meta_labels`, and inference-only `PrimarySecondaryClassifier`. |
| [FinML Diagnostics](diagnostics.md) | `pyquantflow.diagnostics` | Pure-function Plotly and statistical diagnostics returning `DiagnosticResult`, including CSCV `compute_pbo` and CPCV paths. |
| [Strategies & Batch Backtesting](backtesting.md) | `pyquantflow.strategies`, `pyquantflow.backtesting` | Causal continuous-bar `SignalStrategy`, `project_signals_to_bars`, `SmaCross`, pooled `BatchBacktester`, and `BacktestDatabaseManager`. |

!!! note "Deferred Module: `StrategyLab`"
    `pyquantflow.portfolio.strategylab` (`StrategyLab`) remains deferred outside the `v0.5.0` hardening pass and is tracked as a future roadmap item for dedicated portfolio cross-validation alignment with `pyquantflow.core` contracts.
