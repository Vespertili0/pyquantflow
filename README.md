<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img alt="pyquantflow — Strategise. Backtest. Decide." src="docs/assets/logo.png" width="540">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/pre-commit/pre-commit"><img src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white" alt="pre-commit"></a> <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a> <a href="https://github.com/Vespertili0/pyquantflow/releases"><img src="https://img.shields.io/github/v/release/Vespertili0/pyquantflow?color=orange" alt="Latest Release"></a> <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue" alt="Python Version"></a> <a href="https://github.com/Vespertili0/pyquantflow/actions/workflows/pr-review.yml"><img src="https://github.com/Vespertili0/pyquantflow/actions/workflows/pr-review.yml/badge.svg?branch=main" alt="Tests"></a> <a href="https://codecov.io/gh/Vespertili0/pyquantflow"><img src="https://codecov.io/gh/Vespertili0/pyquantflow/branch/main/graph/badge.svg" alt="Codecov"></a> <a href="https://sqlite.org/"><img src="https://img.shields.io/badge/SQLite-003B57?style=flat&logo=sqlite&logoColor=white" alt="SQLite"></a> <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"></a> <a href="https://mlflow.org/"><img src="https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white" alt="MLflow"></a> <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white" alt="Docker"></a>
</p>

# pyquantflow

A local-first stock analysis and backtesting framework designed for data persistence and strategy validation. Built on top of `yfinance`, `scikit-learn`, `jax`, and `backtesting.py`, it gives you full control over your data and your strategies while bridging the gap between technical analysis and Financial Machine Learning.

## Key Features
| Feature | Description |
|---|---|
| Local-First | SQLite-backed OHLCV and backtest persistence with UTC normalisation and corporate-action split reconciliation. |
| Typed Contracts | Immutable `QuantDataset`, `TrainTestSplit`, and `LabelSchema` boundaries preventing temporal and metadata leakage. |
| Adv. Fin. ML | Intrabar Triple-Barrier labelling, Trend Scanning, CUSUM event sampling, Dual-Gate FFD screening, and Purged/Combinatorial CV. |
| Meta-Labelling | Two-stage purged out-of-fold primary/secondary pipeline with `derive_meta_labels` and inference-only `PrimarySecondaryClassifier`. |
| MLOps & Diagnostics | Hyperparameter optimisation via Optuna, tracking via MLflow, causal bar-level `SignalStrategy` execution, and pure-function FinML diagnostics (`compute_pbo`). |

## Installation

### Python Package (`Python >= 3.11`)

```bash
pip install git+https://github.com/Vespertili0/pyquantflow.git
```

### Docker Containers

Pre-built, multi-architecture (`linux/amd64` and `linux/arm64`) OCI container images are published to the GitHub Container Registry (GHCR):

| Image Target | Description | Registry URI |
|---|---|---|
| **`quant-engine`** | Lean, headless runtime for compute jobs and backtesting (runs under unprivileged `appuser:appgroup`, UID/GID 1001). | `ghcr.io/vespertili0/quant-engine:latest` |
| **`quant-orchestrator`** | Extended container packaging [Prefect](https://www.prefect.io/) for distributed edge workflow orchestration. | `ghcr.io/vespertili0/quant-orchestrator:latest-prefect` |

#### Pull and Run with GHCR

```bash
# Pull the lean compute engine
docker pull ghcr.io/vespertili0/quant-engine:latest

# Run an ad-hoc Python command or script mounting local workspace for data persistence
docker run --rm -v "$(pwd):/app/data" ghcr.io/vespertili0/quant-engine:latest \
    python -c "import pyquantflow; print('pyquantflow version:', pyquantflow.__version__)"
```

#### Build Locally with Buildx

You can compile the multi-stage targets locally using Docker Buildx:

```bash
# Build the headless compute engine target
docker buildx build --target engine -t quant-engine:local .

# Build the Prefect orchestrator target
docker buildx build --target orchestrator -t quant-orchestrator:local .
```

## Quick Start

### 1. Setup Stock Database

Initialise your local SQLite database and fetch historical data for your chosen tickers using [`yfinance`](https://github.com/ranaroussi/yfinance).

```python
from pyquantflow.data.database import DatabaseManager

with DatabaseManager("example_stocks.db") as db:
    db.add_ticker("AAPL", start_year=2023, interval="1d")
    data = db.get_data("AAPL")
```

### 2. Add Indicators via `pipe_indicator`

Compute built-in indicators (such as Ichimoku Cloud and Rogers-Satchell volatility) or any TA-Lib-compatible function directly on a ticker's OHLCV `DataFrame` using `pipe_indicator`.

```python
from pyquantflow.data.features.indicator import ICHIMOKU, ROGERSATCHELL
from pyquantflow.data.utils import pipe_indicator

data_indicator = data.pipe(
    pipe_indicator,
    indicator=ICHIMOKU,
    input_map={"high": "High", "low": "Low", "close": "Close"},
    output_names=[
        "Tenkan",
        "Kijun",
        "SpanA_Projected",
        "SpanB_Projected",
        "SpanA_Live",
        "SpanB_Live",
        None,
    ],
).pipe(
    pipe_indicator,
    indicator=ROGERSATCHELL,
    input_map={"high": "High", "low": "Low", "open": "Open", "close": "Close"},
    output_names="RS_Vol_30",
    timeperiod=30,
)
```

#### Orthogonal Alpha Indicators

Inject memory-preserving stationarity and bubble-regime signals directly into the indicator pipeline using `FRACTIONAL_DIFF` and `SADF_JAX`.

`FRACTIONAL_DIFF` operates in two modes:
- **Screening mode** (`d=None`, default): automatically searches for the minimum fractional differencing order *d\** that achieves stationarity (ADF *p* ≤ 0.05), preserving as much price memory as possible.
- **Explicit mode** (`d=0.4`): applies a fixed differencing order directly, bypassing the ADF grid search.

`SADF_JAX` computes the JAX-accelerated Supremum Augmented Dickey-Fuller statistic in a local float64 context, producing a real-time explosive regime vector for bubble detection.

```python
from pyquantflow.data.features.indicator import FRACTIONAL_DIFF, SADF_JAX

data_alpha = data.pipe(
    pipe_indicator,
    indicator=FRACTIONAL_DIFF,
    input_map=["Close"],
    output_names="X_CLOSE_FFD",  # ADF-screened stationary memory anchor
).pipe(
    pipe_indicator,
    indicator=SADF_JAX,
    input_map=["Close"],
    output_names="X_CLOSE_SADF",  # Bubble-phase explosive regime detector
)
```

Both indicators follow TA-Lib conventions: they accept NumPy arrays or pandas Series (including `MultiIndex` panels isolated per ticker), return outputs aligned to the input length, and pad cold-start windows with `np.nan`.

### 3. Integrate Financial ML & Two-Stage Meta-Labelling

Train ML models following Marcos López de Prado's *Advances in Financial Machine Learning* (2018), using continuous labelling (`TripleBarrierLabelFactory`, `TrendScanningLabelFactory`), causal CUSUM event sampling, half-open `(t0, t1]` uniqueness sample weights, purged out-of-fold bridging, [`optuna`](https://github.com/optuna/optuna) hyperparameter optimisation, and [`mlflow`](https://github.com/mlflow/mlflow) registration.

```python
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from pyquantflow.core import LabelSchema
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels.factory import TripleBarrierLabelFactory
from pyquantflow.model.classifier import (
    PrimarySecondaryClassifier,
    derive_meta_labels,
)
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.manager import ClassifierEngine
from pyquantflow.model.training import HyperparameterOptimiser

# 1. Define the Labelling Strategy
label_factory = TripleBarrierLabelFactory(pt_mult=2.0, sl_mult=2.0, horizon=10)

# 2. Initialise the Asset Organiser (with data_map: dict[str, pd.DataFrame])
organiser = AssetOrganiser(
    data_map=data_map,
    cutoff_date="2023-07-01",
    target_features=["label"],
    label_factory=label_factory,
)

# 3. Build the Learning Pipeline
# Orchestrates: continuous labelling -> purged CUSUM down-sampling -> sample weighting
organiser.prepare_multi_asset_frame()
calibrated_alphas = organiser.build_learning_pipeline(
    target_events_train=1000,
    filter_col="Close",
    price_col="Close",
    objective="budget",
)

# 4. Extract Validated TrainTestSplit Payload & Run Stage 1 Primary Model
payload = organiser.get_classifierengine_payload(
    features=["Close", "Volume"],
)
cv = PurgedKFoldCV(n_splits=5, embargo_pct=0.01)
engine = ClassifierEngine(optimiser=HyperparameterOptimiser(study_name="primary"))
primary_result = engine.run_pipeline(
    payload,
    model_factory=lambda trial: HistGradientBoostingClassifier(
        max_depth=trial.suggest_int("max_depth", 2, 5),
        random_state=42,
    ),
    cv=cv,
    metric=log_loss,
    needs_proba=True,
    n_trials=10,
)

# 5. Purged OOF Bridge & Secondary Meta-Labelling (pass an unfitted clone)
organiser.add_model_predictions(
    model=clone(primary_result.best_estimator),
    features=["Close", "Volume"],
    prefix="primary",
    cv=cv,
)
meta_y_train = derive_meta_labels(
    oof_preds=organiser.multi_asset_train["primary_pred"],
    y_primary=organiser.multi_asset_train["label"],
    label_schema=LabelSchema.ORDINAL_TERNARY,
)

# Combine fitted Stage 1 & Stage 2 estimators for causal inference
meta_clf = PrimarySecondaryClassifier(
    primary_model=primary_result.best_estimator,
    secondary_model=fitted_secondary_model,
    primary_features=["Close", "Volume"],
    secondary_features=["Volume"],
    label_schema=LabelSchema.ORDINAL_TERNARY,
)
```

#### Multi-mode Market Regimes & Baselines

You can explicitly label Ichimoku Cloud market regimes and evaluate a stateless baseline classifier:
- **`standard`**: Price is above the cloud.
- **`confirmed`**: Standard + bullish forward cloud + positive short-term momentum.
- **`strict`**: Confirmed + Chikou Span breakout (configurable via `displacement`).

```python
from pyquantflow.model.classifier import IchimokuBaselineClassifier

# Inject 'ichimoku_regime' into the multi-asset panel per ticker
organiser.apply_ichimoku_regime(mode="strict", displacement=26)
baseline_model = IchimokuBaselineClassifier(regime_col="ichimoku_regime")
```

### 4. Evaluate Financial Features (Dual-Gate Protocol)

Before hyperparameter optimisation, evaluate feature predictive power using `FeatureEvaluator` (or `DualGatePipelineFactory` for end-to-end continuous-to-event synchronisation). `FeatureEvaluator` fits fractional differentiation strictly before `cutoff_date`, prunes low-memory/constant features in Gate 1, neutralises multicollinearity via hierarchical clustering, and measures out-of-sample Clustered MDA and SFI importance in Gate 2 using purged cross-validation.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from pyquantflow.model import FeatureEvaluator
from pyquantflow.model.cross_validation import PurgedKFoldCV

# 1. Initialise the Evaluator
evaluator = FeatureEvaluator(
    features=["Close", "RS_Vol_30"],
    target_col="label",
    weight_col="weight",
    t1_col="t1",
    cv=PurgedKFoldCV(n_splits=5, t1="t1", embargo_pct=0.01),
    freq=252,
    memory_threshold=0.10,
)

# 2. Gate 1: Transform to Stationary & Memory-Preserving Features (fit pre-cutoff)
transformed_df = evaluator.fit_transform_features(
    multi_asset_df, cutoff_date="2023-07-01"
)

# 3. Gate 2: Evaluate Out-Of-Sample Importance (Clustered MDA / SFI)
importance_results = evaluator.evaluate_importance(
    df=transformed_df,
    estimator=HistGradientBoostingClassifier(random_state=42),
    metric=log_loss,
    needs_proba=True,
    greater_is_better=False,
)

first_regime = next(iter(importance_results))
print(f"Regime {first_regime} MDA:\n", importance_results[first_regime]["MDA"])
```

### 5. Diagnostics & Statistical Validation

`pyquantflow.diagnostics` provides pure functions returning `DiagnosticResult(figure, metadata)` for auditing CUSUM event density, sample concurrency (`c_t`, Kish's `N_eff`), Triple-Barrier trajectories, CV split horizon isolation, feature stationarity/drift, meta-label entropy gating, and multi-trial Probability of Backtest Overfitting (`compute_pbo` / `plot_cpcv_paths`).

```python
from pyquantflow.diagnostics import compute_pbo, plot_cpcv_paths

# Multi-trial CSCV PBO on an aligned (T, N) candidate strategy return matrix
pbo, rank_dist, pbo_matrix, logits = compute_pbo(strategy_returns_matrix, n_splits=8)
diag = plot_cpcv_paths(strategy_returns_df, benchmark_sharpe=0.5)
print(f"PBO: {diag.metadata['pbo_estimate']:.2%}")
```

*(Portfolio-level statistical backtesting integration via `StrategyLab` remains in development.)*

### 6. Run Event-Backtesting

#### 6.1 Run Single Backtest

Test trading strategies using `BatchBacktester` wrapping [`backtesting.py`](https://github.com/kernc/backtesting.py).

```python
from pyquantflow.backtesting.batchbacktest import BatchBacktester
from pyquantflow.data.database import DatabaseManager
from pyquantflow.strategies.example_strategy import SmaCross

with DatabaseManager("example_stocks.db") as db:
    data = db.get_data("AAPL")

with BatchBacktester(":memory:") as backtester:
    if not data.empty:
        results = backtester.run_single_backtest(
            df=data,
            strategy_class=SmaCross,
            cash=10_000.0,
            commission=0.002,
            trade_on_close=False,
            finalize_trades=True,
        )
        print(f"Return: {results['Return [%]']:.2f}%")
```

#### 6.2 Causal ML Signal Backtesting & Batch Persistence

Project sparse event-level decisions from `PrimarySecondaryClassifier.transform()` onto continuous OHLCV bars with `project_signals_to_bars()`, execute causally via `SignalStrategy`, and persist pooled batch results with `BatchBacktester`.

```python
from pyquantflow.backtesting.batchbacktest import BatchBacktester
from pyquantflow.core import LabelSchema
from pyquantflow.strategies.signal_strategy import (
    SignalStrategy,
    project_signals_to_bars,
)

# Project sparse event signals onto continuous OHLCV bars per ticker (no lookahead)
projected_map = {
    ticker: project_signals_to_bars(
        ohlcv_df,
        event_signals_df,
        label_schema=LabelSchema.ORDINAL_TERNARY,
    )
    for ticker, (ohlcv_df, event_signals_df) in ticker_frames.items()
}

with BatchBacktester(results_db_path="backtest_results.db") as backtester:
    pooled_metrics = backtester.run_batch_backtest(
        strategy_class=SignalStrategy,
        data=projected_map,
        cash=10_000.0,
        commission=0.002,
        label_schema=LabelSchema.ORDINAL_TERNARY.value,
    )
    run_name = backtester.save_batch_results()
    print(f"Saved run '{run_name}' | Pooled Metrics:", pooled_metrics)
```
