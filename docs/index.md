# pyquantflow

![pyquantflow — Strategise. Backtest. Decide.](assets/logo-light.svg#only-light){ width="540" }
![pyquantflow — Strategise. Backtest. Decide.](assets/logo-dark.svg#only-dark){ width="540" }

**pyquantflow** is a local-first stock analysis, Financial Machine Learning (FinML), and event-driven backtesting framework. Built on `yfinance`, `scikit-learn`, `jax`, `optuna`, `mlflow`, and `backtesting.py`, it persists OHLCV data and backtest runs in SQLite while enforcing strict UTC normalisation, horizon purging, and typed dataset boundaries across the entire research lifecycle.

## Key Features

| Feature | Description |
| --- | --- |
| Local-First | SQLite-backed OHLCV and backtest persistence with UTC normalisation and atomic corporate-action split reconciliation. |
| Typed Contracts | Immutable `QuantDataset`, `TrainTestSplit`, and `LabelSchema` boundaries preventing temporal and metadata leakage. |
| Adv. Fin. ML | Intrabar Triple-Barrier labelling, Trend Scanning, CUSUM event sampling, Dual-Gate FFD screening, and Purged/Combinatorial CV. |
| Meta-Labelling | Two-stage purged out-of-fold primary/secondary pipeline with `derive_meta_labels` and inference-only `PrimarySecondaryClassifier`. |
| MLOps & Diagnostics | Hyperparameter optimisation via Optuna, tracking via MLflow (`skops`), causal `SignalStrategy` execution, and pure-function diagnostics (`compute_pbo`). |

## Installation

### Python Package (`Python >= 3.11`)

=== "uv"

    ```bash
    # Add pyquantflow directly to a uv project
    uv add git+https://github.com/Vespertili0/pyquantflow.git

    # Or clone and install all extras and development/docs tools from uv.lock
    uv sync --locked --all-extras --dev

    # Install documentation dependencies only
    uv sync --locked --extra docs
    ```

=== "pip"

    ```bash
    # Core framework
    pip install git+https://github.com/Vespertili0/pyquantflow.git

    # Optional extras: orchestrator, dashboard, docs
    pip install "pyquantflow[docs] @ git+https://github.com/Vespertili0/pyquantflow.git"
    ```

### Docker Containers

Pre-built, multi-architecture (`linux/amd64` and `linux/arm64`) OCI images are published to GitHub Container Registry (GHCR):

| Image Target | Description | Registry URI |
| --- | --- | --- |
| **`quant-engine`** | Lean, headless runtime for compute jobs and backtesting (unprivileged `appuser:appgroup`, UID/GID 1001). | `ghcr.io/vespertili0/quant-engine:latest` |
| **`quant-orchestrator`** | Extended container packaging Prefect for distributed edge workflow orchestration. | `ghcr.io/vespertili0/quant-orchestrator:latest-prefect` |

```bash
# Pull and run the headless compute engine
docker pull ghcr.io/vespertili0/quant-engine:latest
docker run --rm -v "$(pwd):/app/data" ghcr.io/vespertili0/quant-engine:latest \
    python -c "import pyquantflow; print('pyquantflow version:', pyquantflow.__version__)"

# Build multi-stage targets locally with Buildx
docker buildx build --target engine -t quant-engine:local .
docker buildx build --target orchestrator -t quant-orchestrator:local .
```

## Architecture

Every stage communicates through explicit UTC-normalised panels and immutable typed contracts (`QuantDataset`, `TrainTestSplit`, `LabelSchema`) without ambient metadata leakage or import-time side effects.

```mermaid
flowchart LR
    A["DatabaseManager (SQLite UTC)"] --> B["Features & Indicators (FFD, SADF, Microstructure)"]
    B --> C["AssetOrganiser (Labels, CUSUM, Weights)"]
    C --> D["Dual-Gate FeatureEvaluator (Gate 1 & Gate 2)"]
    D --> E["Purged CV & ClassifierEngine (Optuna + MLflow)"]
    E --> F["Meta-Labelling (OOF Bridge + PrimarySecondaryClassifier)"]
    F --> G["SignalStrategy & BatchBacktester"]
    G --> H["Diagnostics (PBO, Concurrency, Drift)"]
```

## Quick Start (Offline)

The example below runs the full local-first workflow completely offline using synthetic OHLCV bars, an `:memory:` SQLite database, and a temporary MLflow tracking directory. For live market ingestion, call `db.add_ticker("AAPL", start_year=2023, interval="1d")` inside the `DatabaseManager` context.

```python
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.backtesting import BatchBacktester
from pyquantflow.core import LabelSchema
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.database import DatabaseManager
from pyquantflow.data.features import FRACTIONAL_DIFF
from pyquantflow.data.labels import TripleBarrierLabelFactory
from pyquantflow.data.utils import pipe_indicator
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.manager import ClassifierEngine
from pyquantflow.model.training import HyperparameterOptimiser
from pyquantflow.strategies import SmaCross

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 1. Generate deterministic synthetic OHLCV data
rng = np.random.default_rng(42)
dates = pd.date_range("2023-01-01", periods=160, freq="1D", tz="UTC")
raw_map: dict[str, pd.DataFrame] = {}
for idx, ticker in enumerate(("SYN_A", "SYN_B")):
    rets = (
        0.0005 + 0.01 * np.sin(np.arange(160) / 10.0 + idx) + rng.normal(0, 0.01, 160)
    )
    close = (100.0 + 20.0 * idx) * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    raw_map[ticker] = pd.DataFrame(
        {
            "Open": open_p,
            "High": np.maximum(open_p, close) * 1.01,
            "Low": np.minimum(open_p, close) * 0.99,
            "Close": close,
            "Volume": rng.uniform(5_000, 20_000, 160),
        },
        index=dates,
    )

# 2. Persist and reload via :memory: SQLite DatabaseManager
data_map: dict[str, pd.DataFrame] = {}
with DatabaseManager(":memory:") as db:
    cur = db.conn.cursor()
    for ticker, df in raw_map.items():
        cur.execute(db._SQL_INSERT_TICKER, (ticker, "1d", datetime.now(UTC)))
        db._insert_price_data(cur.lastrowid, df)
    db.conn.commit()
    for ticker in raw_map:
        data_map[ticker] = db.get_data(ticker).pipe(
            pipe_indicator,
            indicator=FRACTIONAL_DIFF,
            input_map=["Close"],
            output_names="X_CLOSE_FFD",
            d=0.4,
            thres=1e-2,
        )

# 3. Build labelled, CUSUM-sampled, weighted panel and extract TrainTestSplit
cutoff = dates[110]
organiser = AssetOrganiser(
    data_map=data_map,
    cutoff_date=cutoff,
    target_features=["label"],
    label_factory=TripleBarrierLabelFactory(
        pt_mult=1.5, sl_mult=1.5, horizon=5, vol_span=10
    ),
)
organiser.prepare_multi_asset_frame()
organiser.build_learning_pipeline(target_events_train=40, filter_col="Close", span=15)
split = organiser.get_classifierengine_payload(
    features=["X_CLOSE_FFD", "Volume"],
    label_schema=LabelSchema.ORDINAL_TERNARY,
)

# 4. Tune and validate with PurgedKFoldCV and ClassifierEngine
with tempfile.TemporaryDirectory() as tmpdir:
    prev_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{Path(tmpdir) / 'mlflow.db'}")
    try:
        engine = ClassifierEngine(
            optimiser=HyperparameterOptimiser(
                study_name="quickstart",
                direction="minimize",
            )
        )
        result = engine.run_pipeline(
            split,
            model_factory=lambda trial: DecisionTreeClassifier(
                max_depth=trial.suggest_int("max_depth", 2, 4),
                random_state=42,
            ),
            cv=PurgedKFoldCV(n_splits=3, embargo_pct=0.01),
            metric=log_loss,
            metric_kwargs={"labels": [0, 1, 2]},
            needs_proba=True,
            n_trials=3,
        )
    finally:
        mlflow.set_tracking_uri(prev_uri)

print("Validation log_loss:", round(result.validation_metrics["log_loss"], 4))

# 5. Execute baseline batch backtest on continuous bars
with BatchBacktester(":memory:") as backtester:
    pooled = backtester.run_batch_backtest(
        strategy_class=SmaCross,
        data=raw_map,
        cash=10_000.0,
        commission=0.001,
    )
print("Pooled trades:", pooled.get("# Trades", 0))
```

Explore the combined overview, offline examples, and API reference for every hardened subsystem in the [Module Directory](modules/index.md).
