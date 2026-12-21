# Strategies & Batch Backtesting (`pyquantflow.strategies`, `pyquantflow.backtesting`)

`pyquantflow.strategies` provides the causal ML execution adapter (`project_signals_to_bars` + `SignalStrategy`) alongside the baseline `SmaCross` moving-average crossover strategy. Sparse event-indexed decisions are projected causally onto the earliest continuous bar `t_b >= t_e` so backtests never suffer from lookahead bias or irregular-cadence distortion.

`pyquantflow.backtesting` wraps `backtesting.py` inside `BatchBacktester`, enforcing cadence guards, aggregating mathematically sound pooled currency-PnL Profit Factor, win rate, and capital-weighted equity-curve metrics (`aggregate_batch_statistics`, `NON_ADDITIVE_METRICS`), and persisting batch runs and execution metadata atomically via `BacktestDatabaseManager`.

## Working Example

```python
import numpy as np
import pandas as pd

from pyquantflow.backtesting import BatchBacktester
from pyquantflow.core import LabelSchema
from pyquantflow.strategies import SignalStrategy, SmaCross, project_signals_to_bars

rng = np.random.default_rng(11)
dates = pd.date_range("2023-01-01", periods=100, freq="1D", tz="UTC")
projected_map: dict[str, pd.DataFrame] = {}
raw_map: dict[str, pd.DataFrame] = {}

for idx, ticker in enumerate(("SYN_A", "SYN_B")):
    rets = (
        0.001 + 0.012 * np.sin(np.arange(100) / 8.0 + idx) + rng.normal(0, 0.008, 100)
    )
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    ohlcv = pd.DataFrame(
        {
            "Open": open_p,
            "High": np.maximum(open_p, close) * 1.01,
            "Low": np.minimum(open_p, close) * 0.99,
            "Close": close,
            "Volume": np.full(100, 10_000.0),
        },
        index=dates,
    )
    event_dates = dates[10:85:15]
    event_signals = pd.DataFrame(
        {
            "final_decision": [2, 0, 2, 1, 2],
            "secondary_proba": [0.75, 0.65, 0.80, 0.40, 0.70],
            "t1": event_dates + pd.Timedelta(days=5),
        },
        index=event_dates,
    )
    raw_map[ticker] = ohlcv
    projected_map[ticker] = project_signals_to_bars(
        ohlcv,
        event_signals,
        label_schema=LabelSchema.ORDINAL_TERNARY,
    )

with BatchBacktester(":memory:") as backtester:
    ml_metrics = backtester.run_batch_backtest(
        strategy_class=SignalStrategy,
        data=projected_map,
        cash=10_000.0,
        commission=0.001,
        label_schema=LabelSchema.ORDINAL_TERNARY.value,
        long_only=False,
        max_holding_bars=5,
    )
    run_name = backtester.save_batch_results()
    loaded = backtester.results_db.load_results(run_name)

    sma_metrics = backtester.run_batch_backtest(
        strategy_class=SmaCross,
        data=raw_map,
        cash=10_000.0,
        commission=0.001,
    )

print(f"Saved SignalStrategy run '{run_name}' ({len(loaded)} tickers)")
print("SignalStrategy pooled Return [%]:", round(ml_metrics.get("Return [%]", 0.0), 2))
print("SmaCross pooled # Trades:", sma_metrics.get("# Trades", 0))
```

## API Reference

::: pyquantflow.strategies.signal_strategy
    options:
      members:
        - project_signals_to_bars
        - SignalStrategy

::: pyquantflow.strategies.example_strategy
    options:
      members:
        - SmaCross

::: pyquantflow.backtesting.batchbacktest
    options:
      members:
        - BatchBacktester
        - aggregate_batch_statistics
        - NON_ADDITIVE_METRICS

::: pyquantflow.backtesting.backtest_database
    options:
      members:
        - BacktestDatabaseManager
