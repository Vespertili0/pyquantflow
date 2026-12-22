# Market Data & Collections (`pyquantflow.data.database`, `quarterly_pull`, `collection.asx`)

`DatabaseManager` provides local-first SQLite persistence for OHLCV bars (`price_data`) and ticker metadata (`tickers`), storing timestamps as canonical UTC ISO-8601 strings and reconciling corporate-action split seams atomically inside SQLite savepoints.

`fetch_quarterly_data` chunks long intraday `yfinance` downloads into UTC-normalised quarters while recording any transient failures in `attrs["failed_chunks"]`. `pyquantflow.collection.asx` exposes point-in-time ASX 20/50/100/200 constituent lists paired with `VINTAGE_DATE` and `SOURCE_URL` metadata to make survivorship-bias assumptions explicit.

## Working Example

```python
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from pyquantflow.collection.asx import SOURCE_URL, VINTAGE_DATE, asx20
from pyquantflow.data.database import DatabaseManager

# Generate synthetic OHLCV bars (use db.add_ticker("AAPL", ...) for live yfinance pulls)
dates = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
close = np.linspace(100.0, 109.0, len(dates))
ohlcv = pd.DataFrame(
    {
        "Open": close - 0.5,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": np.full(len(dates), 10_000.0),
    },
    index=dates,
)

with DatabaseManager(":memory:") as db:
    cur = db.conn.cursor()
    cur.execute(db._SQL_INSERT_TICKER, ("SYN.AX", "1d", datetime.now(UTC)))
    db._insert_price_data(cur.lastrowid, ohlcv)
    db.conn.commit()
    reloaded = db.get_data("SYN.AX")

print(f"Loaded {len(reloaded)} rows (tz={reloaded.index.tz})")
print(f"ASX20 vintage: {VINTAGE_DATE} ({len(asx20)} constituents from {SOURCE_URL})")
```

## API Reference

::: pyquantflow.data.database

::: pyquantflow.data.quarterly_pull

::: pyquantflow.collection.asx
