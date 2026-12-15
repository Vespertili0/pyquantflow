# AGENTS.md - pyquantflow Context & Reminders

## Project Goal
A local-first stock analysis and backtesting framework designed for data persistence and strategy validation. It bridges the gap between simple technical analysis and Financial Machine Learning, acting as a *workbench* for strategy development and testing.

## Key Constraints & Environment
- **OS**: Linux (`Python >= 3.11`, CI matrix `3.11`–`3.14`, managed with `pyproject.toml` and `uv.lock`).
- **Core Libraries**:
  - `yfinance`: For fetching market data.
  - `backtesting`: For event-driven backtesting execution.
  - `pandas` & `numpy`: For data manipulation and numerical operations.
  - `scikit-learn` & `skfolio`: For machine learning modelling and portfolio cross-validation (Walk-Forward, CPCV).
  - `mlflow` & `optuna`: For MLOps tracking and hyperparameter optimisation.
  - `jax` & `tsfeatures`: For accelerated numerical kernels (SADF, CUSUM grid search, Trend Scanning) and time-series meta-feature profiling.
  - `plotly`: For pure-function FinML diagnostics rendering.
- **Primary Mechanism**: Local-first data architecture relying on SQLite-backed persistence (`stocks.db` for market data, `backtest_results.db` for strategy results), with strict UTC normalisation (`datetime64[ns, UTC]`) and offline-isolated test fixtures (`:memory:` SQLite and analytical/synthetic oracles).

## Architecture
- **`pyquantflow/`**: Main source code containing the core modules.
  - **`core/`**: Pure, side-effect-free contracts and primitives: `QuantDataset`, `TrainTestSplit`, `LabelSchema` (`dataset.py`), multi-asset panel helpers (`normalise_utc_index`, `apply_by_ticker`, `slice_purged_train`, `align_t1_to_X` in `panel.py`), and canonical constants (`defaults.py`).
  - **`data/`**:
    - `database.py` & `quarterly_pull.py`: SQLite market-data manager (`DatabaseManager`) with canonical UTC ISO-8601 serialisation, strict OHLCV sanitisation, and atomic SAVEPOINT corporate-action split seam reconciliation.
    - `labels/`: Intrabar-aware Triple-Barrier labelling with geometric SL/TP barriers (`triple_barrier.py`), half-open `(t0, t1]` concurrency sample weights (`sample_weights.py`), CPU/JAX-x64 Symmetric CUSUM filter and alpha calibrator (`cusum.py`), Trend Scanning (`trend_scanning.py`), and factory contracts (`factory.py`).
    - `features/`: Stationarity-preserving `FRACTIONAL_DIFF` (`fractional_differentiation.py`), JAX-accelerated `SADF_JAX` (`sadf.py`), `CORWIN_SCHULTZ` (`microstructure.py`), `ICHIMOKU` / `ROGERSATCHELL` / `EMA_RIBBON` (`indicator.py`), and the Two-Track `DualGatePipelineFactory` (`dualgatepipeline.py`).
    - `assetorganiser.py`: Multi-asset panel orchestrator (`AssetOrganiser`) enforcing explicit `PipelineStage` lifecycle, purged `t1 < cutoff_date` slicing, purged OOF primary prediction bridging (`add_model_predictions`), and typed `TrainTestSplit` payload construction (`get_classifierengine_payload`).
    - `sk_transformers.py` & `utils.py`: Scikit-learn feature transformers and `pipe_indicator` / panel alignment utilities.
  - **`model/`**:
    - `feature_evaluation/`: Decomposed Dual-Gate evaluation package containing `StationaryTransformer` (`stationarity.py`), `FeatureClusterer` (`clustering.py`), `ImportanceEvaluator` (`importance.py`), and `FeatureEvaluator` (`evaluator.py`).
    - `cross_validation.py`: `PurgedKFoldCV` and `CombinatorialPurgedKFold` with temporal-block slicing, horizon purging, post-test embargo anchoring, and per-call `t1` metadata routing.
    - `training.py` & `manager.py`: `HyperparameterOptimiser` (`optuna`) and `ClassifierEngine` (`PipelineResult`, `mlflow` registration with safe `skops` serialisation), consuming `QuantDataset` and `TrainTestSplit`.
    - `classifier.py`: Two-stage meta-labelling helpers (`derive_meta_labels`), inference-only `PrimarySecondaryClassifier` combiner, and `IchimokuBaselineClassifier`.
  - **`strategies/`**: `SmaCross` (`example_strategy.py`) and causal continuous-bar execution adapter `SignalStrategy` + `project_signals_to_bars` (`signal_strategy.py`).
  - **`backtesting/`**: `BatchBacktester` (`batchbacktest.py` with pooled currency-PnL Profit Factor, win rate, equity-curve aggregation, and irregular-cadence guard) and `BacktestDatabaseManager` (`backtest_database.py`).
  - **`diagnostics/`**: Pure-function FinML visual and statistical diagnostics (`compute_pbo`, `plot_cpcv_paths`, `plot_cusum_events`, `plot_sample_concurrency`, `plot_barrier_trajectories`, `plot_cv_splits`, `plot_fold_feature_drift`, `plot_downsampling_shift`, `plot_stationarity_profile`, `plot_feature_clusters`, `plot_meta_label_entropy`, `plot_meta_label_precision_recall`, `plot_sadf_regimes`) returning `DiagnosticResult` without monkey-patching core classes.
  - **`portfolio/`**: `StrategyLab` (`strategylab.py`) using `skfolio` (Walk-Forward, CPCV, MRCV) — explicitly deferred outside the `v0.5.0` hardening pass.
  - **`collection/`**: Definitions of major ticker groupings (e.g., ASX 20/50/100/200 in `asx.py`).
- **`dashboard/`**: Streamlit application (`dashboard.py`) for visual exploration of price data and backtest results with workspace-confined SQLite path validation.
- **`tests/`**: Offline-enforced `pytest` + `hypothesis` test suite (`conftest.py` `@pytest.mark.offline` guard, deterministic analytical Oracles A–F in `oracles.py`, Hypothesis generators in `strategies.py`, domain invariant suites, and `test_e2e_pipeline.py`). Zero binary `.db` files or network calls are permitted in tests.

### Database Schema
The market data SQLite database (`stocks.db`) has two main tables:
1. `tickers`: Stores ticker symbols and metadata (`id`, `ticker`, `interval`, `first_added`, `last_updated`).
2. `price_data`: Stores historical OHLCV price data (`id`, `ticker_id`, `datetime`, `open`, `high`, `low`, `close`, `volume`) with canonical UTC ISO-8601 timestamps.

The Backtest Results database (`backtest_results.db`) has one main table:
1. `backtest_results`: Stores results of backtest runs (`id`, `ticker`, `batch_run_name`, `metrics`, `metadata`) with `UNIQUE(batch_run_name, ticker)`.

### CI/CD Workflows
GitHub Actions workflows live under `.github/workflows/`:
- `feature-dev.yml`: Runs on pull requests to `dev`; executes `pre-commit` (`ruff`, `ruff-format`, trailing whitespace/EOF, `blacken-docs`) and `pytest` across Python `3.11`–`3.14` (with `pytest --cov=pyquantflow --cov-branch --cov-report=xml` and Codecov upload on Python `3.12`).
- `pr-review.yml`: Runs on pushes and pull requests to `main`; executes `pre-commit` linting and the `3.11`–`3.14` `pytest` + branch-coverage matrix.
- `release.yml`: Builds wheel and source distributions on version tags (`v*`) or manual dispatch, creates GitHub Releases, and publishes multi-arch (`linux/amd64`, `linux/arm64`) `quant-engine` and `quant-orchestrator` Docker images to GHCR.

## Current Status
- Hardened core contracts (`QuantDataset`, `TrainTestSplit`, `LabelSchema`, UTC panel primitives) and import-hygiene isolation (zero global `jax_enable_x64` mutation, zero monkey-patched accessors) are complete.
- Market data ingestion supports atomic corporate-action split reconciliation, and labelling/CUSUM/sample-weight pipelines enforce intrabar barrier realism and half-open `(t0, t1]` uniqueness.
- Decomposed `FeatureEvaluator` Dual-Gate screening, purged OOF bridging (`AssetOrganiser.add_model_predictions`), `derive_meta_labels`, inference-only `PrimarySecondaryClassifier`, continuous-bar `SignalStrategy` / `project_signals_to_bars`, pooled `BatchBacktester`, and pure-function `diagnostics` (`compute_pbo`) are integrated and verified end-to-end offline.
- `StrategyLab` (`pyquantflow/portfolio/strategylab.py`) remains deferred for a dedicated portfolio-layer hardening pass.

## Reminders
- [ ] Run tests via `pytest --cov=pyquantflow --cov-branch` (or `uv run pytest --cov=pyquantflow --cov-branch`) and linting via `ruff check .` / `ruff format --check .` with `pyproject.toml` (`uv.lock`) dependencies installed.
- [ ] Keep all tests strictly offline (`@pytest.mark.offline`, `:memory:` SQLite, synthetic/analytical oracles) — never commit binary `.db` files to `tests/`.
- [ ] Monitor runtime SQLite database sizes (`stocks.db` and `backtest_results.db`) and query efficiency for large batch backtests.
- [ ] Apply British spelling rules throughout documentation and code (e.g., `optimiser` instead of `optimizer`, `labelling` instead of `labeling`, `visualise` instead of `visualize`, `normalise` instead of `normalize`, `behaviour` instead of `behavior`).
- [ ] Ensure CI/CD GitHub Actions workflows (`feature-dev.yml`, `pr-review.yml`) pass on `dev` and `main`.

## Next Steps
1. **Harden `StrategyLab` (`pyquantflow/portfolio/strategylab.py`)**: Align portfolio cross-validation, return-panel normalisation, and `skfolio` integration with the hardened `pyquantflow/core/` contracts.
2. **Develop Statistical-Backtesting integration**: Follow up on the "in development" section in `README.md` to implement statistical backtesting methodologies alongside `compute_pbo`.
3. **Enhance the Dashboard**: Add dedicated analytical pages to the Streamlit dashboard for visualising pure-function `pyquantflow.diagnostics` charts and `StrategyLab` cross-validation metrics.
