"""Event-driven batch backtesting engine and pooled statistical aggregation."""

import logging
import warnings
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Self

import numpy as np
import pandas as pd
from backtesting import Backtest

from ..core.panel import normalise_utc_index
from ..data.assetorganiser import AssetOrganiser, PipelineStage
from .backtest_database import BacktestDatabaseManager

logger = logging.getLogger(__name__)

# Ratios and percentages that are mathematically non-additive across assets and
# must never be summarised via unweighted arithmetic means.
NON_ADDITIVE_METRICS: frozenset[str] = frozenset(
    {
        "Sharpe Ratio",
        "Sortino Ratio",
        "Calmar Ratio",
        "CAGR [%]",
        "Max. Drawdown [%]",
        "Avg. Drawdown [%]",
        "Expectancy [%]",
        "Kelly Criterion",
        "Return [%]",
        "Avg. Trade [%]",
        "Return (Ann.) [%]",
        "Volatility (Ann.) [%]",
        "Alpha [%]",
        "Beta",
        "SQN",
    }
)

_ADDITIVE_MEAN_METRICS: tuple[str, ...] = (
    "Duration",
    "Exposure Time [%]",
    "Equity Final [$]",
    "Equity Peak [$]",
    "Buy & Hold Return [%]",
    "Avg. Trade Duration",
    "Avg. Drawdown Duration",
)

_MAX_METRICS: tuple[str, ...] = (
    "Best Trade [%]",
    "Max. Trade Duration",
    "Max. Drawdown Duration",
)

_MIN_METRICS: tuple[str, ...] = ("Worst Trade [%]",)


def _has_irregular_bar_cadence(df: pd.DataFrame) -> bool:
    """Detect CUSUM-like irregular bar spacing while allowing normal weekend/holiday gaps."""
    if len(df) < 4:
        return False
    try:
        idx = normalise_utc_index(df.index)
    except (TypeError, ValueError):
        return False
    if not isinstance(idx, pd.DatetimeIndex):
        return False

    diffs = idx.to_series().diff().dropna().dt.total_seconds()
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) < 3:
        return False

    median_gap = float(positive_diffs.median())
    mean_gap = float(positive_diffs.mean())
    if median_gap <= 0 or mean_gap <= 0:
        return False

    max_to_median = float(positive_diffs.max()) / median_gap
    cv = float(positive_diffs.std(ddof=0)) / mean_gap
    # Regular weekday calendars have max/median <= 4.0 (holidays) and CV ~ 0.55–0.65.
    return max_to_median > 5.0 or cv > 1.0


def _normalise_equity_curve(curve: pd.Series) -> pd.Series:
    """Normalise datetime-like equity curve indices to unique sorted UTC ns."""
    s = curve.copy()
    if isinstance(s.index, pd.DatetimeIndex):
        s = normalise_utc_index(s)
    elif not pd.api.types.is_numeric_dtype(s.index.dtype):
        try:
            s = normalise_utc_index(s)
        except (TypeError, ValueError):
            pass

    if isinstance(s.index, pd.DatetimeIndex):
        s.index = s.index.as_unit("ns")
    if s.index.isna().any():
        s = s[s.index.notna()]
    if s.index.has_duplicates:
        s = s[~s.index.duplicated(keep="last")]
    return s.sort_index()


def _compute_pooled_equity_metrics(
    equity_curves: list[pd.Series],
    periods_per_year: float | None = None,
) -> dict[str, float]:
    """
    Compute genuine pooled portfolio metrics from aligned per-asset equity curves.

    Uses forward-fill only within each asset's active lifespan (never backfilling
    pre-inception dates and masking post-termination timestamps back to ``NaN``)
    and computes capital-weighted active-asset step returns across overlapping
    timestamps.

    Parameters
    ----------
    equity_curves : list[pd.Series]
        Per-asset equity curve series.
    periods_per_year : float or None, default None
        Optional explicit annualisation factor for Sharpe and Sortino ratios.
        When ``None``, inferred empirically as ``len(returns) / years`` over
        the active NAV timestamp span (falling back to ``252.0`` for non-datetime
        or zero-span indices). Note that empirical inference can over-annualise very
        short intraday or intra-week windows (for example, a 1-day ``1h`` slice or a
        5-day Mon-Fri slice); pass ``periods_per_year`` explicitly in those cases.

    Returns
    -------
    dict[str, float]
        Pooled ``Return [%]``, ``Max. Drawdown [%]``, and (when definable)
        ``Sharpe Ratio``, ``Sortino Ratio``, ``CAGR [%]``, and ``Calmar Ratio``.

    Raises
    ------
    ValueError
        If ``periods_per_year`` is non-finite or non-positive.
    """
    if periods_per_year is not None and (
        not np.isfinite(periods_per_year) or periods_per_year <= 0.0
    ):
        raise ValueError(
            f"periods_per_year must be finite and strictly positive, got {periods_per_year!r}."
        )
    if not equity_curves:
        return {}

    normalised_curves = [_normalise_equity_curve(c) for c in equity_curves]
    last_valid_indices = [c.last_valid_index() for c in normalised_curves]
    raw_aligned = pd.concat(
        [c.rename(idx) for idx, c in enumerate(normalised_curves)],
        axis=1,
    ).sort_index()
    if len(raw_aligned) < 2:
        return {}

    aligned = raw_aligned.ffill()
    for col_idx, last_idx in enumerate(last_valid_indices):
        if last_idx is None:
            aligned.iloc[:, col_idx] = np.nan
        else:
            aligned.loc[aligned.index > last_idx, col_idx] = np.nan

    prev_eq = aligned.shift(1)
    active = aligned.notna() & prev_eq.notna() & (prev_eq > 0.0)
    step_pnl = (aligned - prev_eq).where(active, 0.0).sum(axis=1)
    step_cap = prev_eq.where(active, 0.0).sum(axis=1)
    valid_step = (
        active.any(axis=1)
        & (step_cap > 0.0)
        & np.isfinite(step_cap)
        & np.isfinite(step_pnl)
    )
    valid_positions = np.flatnonzero(valid_step.to_numpy())
    if len(valid_positions) == 0:
        return {}

    returns_arr = step_pnl.iloc[valid_positions].to_numpy(dtype=float) / step_cap.iloc[
        valid_positions
    ].to_numpy(dtype=float)
    finite_mask = np.isfinite(returns_arr)
    valid_positions = valid_positions[finite_mask]
    returns_arr = returns_arr[finite_mask]
    if len(returns_arr) == 0:
        return {}

    nav_vals = np.concatenate([[1.0], np.cumprod(1.0 + returns_arr)])
    end_nav = float(nav_vals[-1])
    total_return_pct = (end_nav - 1.0) * 100.0

    running_max = np.maximum.accumulate(nav_vals)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(running_max > 0.0, (nav_vals / running_max) - 1.0, 0.0)
    max_drawdown_pct = float(np.min(drawdowns)) * 100.0

    result: dict[str, float] = {
        "Return [%]": total_return_pct,
        "Max. Drawdown [%]": max_drawdown_pct,
    }

    years = 0.0
    is_dt_index = isinstance(aligned.index, pd.DatetimeIndex)
    if is_dt_index:
        nav_start_ts = aligned.index[max(0, int(valid_positions[0]) - 1)]
        nav_end_ts = aligned.index[int(valid_positions[-1])]
        total_seconds = (nav_end_ts - nav_start_ts).total_seconds()
        years = total_seconds / (365.25 * 86_400.0)

    if periods_per_year is not None:
        ann_factor = float(periods_per_year)
    elif is_dt_index and years > 0.0:
        ann_factor = len(returns_arr) / years
    else:
        ann_factor = 252.0

    if len(returns_arr) >= 2:
        std_ret = float(np.std(returns_arr, ddof=1))
        mean_ret = float(np.mean(returns_arr))
        if std_ret > 0.0 and np.isfinite(std_ret):
            result["Sharpe Ratio"] = (mean_ret / std_ret) * np.sqrt(ann_factor)

        downside_diff = np.minimum(returns_arr, 0.0)
        downside_rms = float(np.sqrt(np.mean(downside_diff**2)))
        if downside_rms > 0.0 and np.isfinite(downside_rms):
            result["Sortino Ratio"] = (mean_ret / downside_rms) * np.sqrt(ann_factor)

    if is_dt_index and years > 0.0 and end_nav > 0.0:
        log_growth = float(np.log(end_nav) / years)
        if np.isfinite(log_growth) and log_growth < 700.0:
            cagr = float(np.expm1(log_growth) * 100.0)
            if np.isfinite(cagr):
                result["CAGR [%]"] = cagr
                if max_drawdown_pct < 0.0:
                    calmar = float(cagr / abs(max_drawdown_pct))
                    if np.isfinite(calmar):
                        result["Calmar Ratio"] = calmar

    return result


def aggregate_batch_statistics(
    individual_results: dict[str, dict[str, Any]],
    periods_per_year: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-asset backtest results using mathematically sound pooled statistics.

    Key statistical guarantees:
    1. **Pooled Profit Factor** is computed strictly from currency ``"PnL"`` in
       ``_trades`` (never dimensionless ``"ReturnPct"`` across heterogeneous notionals),
       falling back to explicit currency ``"Gross Profit"`` / ``"Gross Loss"`` or
       strictly finite trade-weighted fallback ratios (excluding ``np.inf``).
    2. **Pooled Win Rate** uses consistent floating-point trade counts
       (``sum(wins) / sum(trades)``) without ``int(n_trades)`` truncation bias.
    3. **Non-additive ratios** (``Sharpe Ratio``, ``Sortino Ratio``, ``Calmar Ratio``,
       ``CAGR [%]``, ``Max. Drawdown [%]``, ``Return [%]``, ``Avg. Trade [%]``,
       ``Expectancy [%]``, ``Kelly Criterion``, etc.) are never summarised via
       unweighted arithmetic means. Pooled equity-curve metrics are computed only when
       valid ``_equity_curve`` series are available for every valid asset; otherwise
       non-additive fields are omitted.

    Parameters
    ----------
    individual_results : dict[str, dict[str, Any]]
        Mapping from ticker symbol to per-asset stats dictionary.
    periods_per_year : float or None, default None
        Optional explicit annualisation factor forwarded to pooled Sharpe and
        Sortino calculations. When ``None``, inferred empirically from the
        active NAV timestamp span (note that very short intraday or intra-week
        windows may over-annualise; pass an explicit value when needed).

    Returns
    -------
    dict[str, Any]
        Dictionary of pooled and valid aggregate batch statistics, or ``{}``
        when no valid asset results exist.
    """
    valid_stats = [
        stats
        for stats in individual_results.values()
        if isinstance(stats, dict) and "Error" not in stats
    ]
    if not valid_stats:
        return {}

    mean_buckets: dict[str, list[float]] = {m: [] for m in _ADDITIVE_MEAN_METRICS}
    max_buckets: dict[str, list[float]] = {m: [] for m in _MAX_METRICS}
    min_buckets: dict[str, list[float]] = {m: [] for m in _MIN_METRICS}

    total_trades = 0.0
    has_trade_count = False
    total_wins = 0.0
    total_win_trades = 0.0

    total_gross_profit = 0.0
    total_gross_loss = 0.0
    has_currency_pnl = False

    finite_pfs: list[float] = []
    finite_pf_weights: list[float] = []

    equity_curves: list[pd.Series] = []
    all_have_equity_curve = True

    for stats in valid_stats:
        n_trades_raw = stats.get("# Trades")
        if n_trades_raw is None:
            n_trades_raw = stats.get("Trades")
        has_trades = (
            n_trades_raw is not None
            and not pd.isna(n_trades_raw)
            and float(n_trades_raw) > 0.0
        )
        n_trades_float = float(n_trades_raw) if has_trades else 0.0
        if n_trades_raw is not None and not pd.isna(n_trades_raw):
            total_trades += float(n_trades_raw)
            has_trade_count = True

        # Pooled Win Rate: prefer exact currency PnL trade ledger if present
        trades_df = stats.get("_trades")
        has_pnl_ledger = (
            isinstance(trades_df, pd.DataFrame)
            and len(trades_df) > 0
            and "PnL" in trades_df.columns
        )
        if has_pnl_ledger:
            pnl_series = pd.to_numeric(trades_df["PnL"], errors="coerce").dropna()
            if len(pnl_series) > 0:
                total_wins += float((pnl_series > 0).sum())
                total_win_trades += float(len(pnl_series))
                total_gross_profit += float(pnl_series[pnl_series > 0].sum())
                total_gross_loss += float(abs(pnl_series[pnl_series < 0].sum()))
                has_currency_pnl = True
        else:
            if (
                has_trades
                and "Win Rate [%]" in stats
                and not pd.isna(stats["Win Rate [%]"])
                and np.isfinite(float(stats["Win Rate [%]"]))
            ):
                total_wins += n_trades_float * (float(stats["Win Rate [%]"]) / 100.0)
                total_win_trades += n_trades_float

            gp = stats.get("Gross Profit")
            gl = stats.get("Gross Loss")
            if (
                gp is not None
                and gl is not None
                and not pd.isna(gp)
                and not pd.isna(gl)
                and np.isfinite(float(gp))
                and np.isfinite(float(gl))
            ):
                total_gross_profit += float(gp)
                total_gross_loss += abs(float(gl))
                has_currency_pnl = True
            elif (
                has_trades
                and "Profit Factor" in stats
                and not pd.isna(stats["Profit Factor"])
                and np.isfinite(float(stats["Profit Factor"]))
            ):
                finite_pfs.append(float(stats["Profit Factor"]))
                finite_pf_weights.append(n_trades_float)

        eq_curve = stats.get("_equity_curve")
        if (
            isinstance(eq_curve, pd.DataFrame)
            and "Equity" in eq_curve.columns
            and len(eq_curve) >= 2
        ):
            equity_curves.append(eq_curve["Equity"].astype(float))
        else:
            all_have_equity_curve = False

        for metric in _ADDITIVE_MEAN_METRICS:
            if metric in stats:
                val = stats[metric]
                if isinstance(val, pd.Timedelta):
                    val = val.total_seconds()
                if not pd.isna(val) and np.isfinite(float(val)):
                    mean_buckets[metric].append(float(val))

        for metric in _MAX_METRICS:
            if metric in stats:
                val = stats[metric]
                if isinstance(val, pd.Timedelta):
                    val = val.total_seconds()
                if not pd.isna(val) and np.isfinite(float(val)):
                    max_buckets[metric].append(float(val))

        for metric in _MIN_METRICS:
            if metric in stats:
                val = stats[metric]
                if isinstance(val, pd.Timedelta):
                    val = val.total_seconds()
                if not pd.isna(val) and np.isfinite(float(val)):
                    min_buckets[metric].append(float(val))

    summary: dict[str, Any] = {}

    for metric, values in mean_buckets.items():
        if values:
            avg_val = float(np.mean(values))
            summary[metric] = (
                pd.Timedelta(seconds=avg_val) if "Duration" in metric else avg_val
            )

    for metric, values in max_buckets.items():
        if values:
            max_val = float(np.max(values))
            summary[metric] = (
                pd.Timedelta(seconds=max_val) if "Duration" in metric else max_val
            )

    for metric, values in min_buckets.items():
        if values:
            min_val = float(np.min(values))
            summary[metric] = (
                pd.Timedelta(seconds=min_val) if "Duration" in metric else min_val
            )

    if has_trade_count:
        summary["# Trades"] = (
            int(total_trades) if total_trades.is_integer() else total_trades
        )

    if total_win_trades > 0.0:
        summary["Win Rate [%]"] = (total_wins / total_win_trades) * 100.0

    if has_currency_pnl:
        if total_gross_loss > 0.0:
            summary["Profit Factor"] = total_gross_profit / total_gross_loss
        elif total_gross_profit > 0.0:
            summary["Profit Factor"] = np.inf
        else:
            summary["Profit Factor"] = np.nan
    elif finite_pfs and sum(finite_pf_weights) > 0.0:
        summary["Profit Factor"] = float(
            np.average(finite_pfs, weights=finite_pf_weights)
        )

    if all_have_equity_curve and equity_curves:
        pooled_eq_metrics = _compute_pooled_equity_metrics(
            equity_curves, periods_per_year=periods_per_year
        )
        summary.update(pooled_eq_metrics)

    return summary


class BatchBacktester:
    """
    Manage and execute event-driven backtests across a batch of assets.

    Integrates with ``AssetOrganiser``, raw pandas DataFrames, or
    ticker-to-DataFrame dictionaries, and persists results and execution
    metadata via ``BacktestDatabaseManager``.

    Parameters
    ----------
    results_db_path : str, default "backtest_results.db"
        File path (or ``":memory:"``) for the SQLite results database.
    """

    def __init__(self, results_db_path: str = "backtest_results.db") -> None:
        self.results_db = BacktestDatabaseManager(results_db_path)
        self.results: dict[str, Any] | None = None
        self.strategy_class: type | None = None
        self._last_execution_metadata: dict[str, Any] | None = None

    def close(self) -> None:
        """Close the underlying results database connection."""
        if self.results_db is not None:
            self.results_db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Data must contain columns: {required_cols}")
        return df

    def _check_cadence_guard(
        self,
        strategy_class: type,
        data_map: dict[str, pd.DataFrame],
        asset_organiser: AssetOrganiser | None,
        strict_cadence: bool,
    ) -> None:
        """Warn or raise when irregular/CUSUM-downsampled bars are passed to bar-count strategies."""
        if getattr(strategy_class, "supports_irregular_cadence", False):
            return

        organiser_downsampled = False
        if asset_organiser is not None:
            organiser_downsampled = bool(
                getattr(asset_organiser, "_is_downsampled", False)
                or getattr(asset_organiser, "stage", None) == PipelineStage.DOWNSAMPLED
            )

        irregular_symbols = [
            sym for sym, df in data_map.items() if _has_irregular_bar_cadence(df)
        ]

        if organiser_downsampled or irregular_symbols:
            reasons: list[str] = []
            if organiser_downsampled:
                reasons.append("AssetOrganiser is CUSUM/event-downsampled")
            if irregular_symbols:
                reasons.append(
                    f"irregular timestamp gaps detected in {irregular_symbols}"
                )
            message = (
                f"Bar-count strategy '{strategy_class.__name__}' received non-uniform "
                f"cadence data ({'; '.join(reasons)}). Project sparse event signals onto "
                f"continuous OHLCV bars using project_signals_to_bars() + SignalStrategy "
                f"instead of backtesting directly on downsampled bars."
            )
            if strict_cadence:
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=3)

    def run_single_backtest(
        self,
        df: pd.DataFrame,
        strategy_class: type,
        cash: float = 10_000.0,
        commission: float | tuple[float, float] = 0.0,
        spread: float = 0.0,
        trade_on_close: bool = False,
        finalize_trades: bool = True,
        **strategy_params: Any,
    ) -> dict[str, Any]:
        """
        Run a single-asset backtest without mutating the caller's DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame containing ``Open``, ``High``, ``Low``, ``Close``,
            and ``Volume`` columns.
        strategy_class : type
            Uninstantiated ``backtesting.Strategy`` subclass.
        cash : float, default 10_000.0
            Initial portfolio cash.
        commission : float or tuple[float, float], default 0.0
            Commission rate (fraction or fixed-plus-relative tuple).
        spread : float, default 0.0
            Relative bid-ask spread applied to fills.
        trade_on_close : bool, default False
            Fill orders at the signal bar close rather than next bar open.
        finalize_trades : bool, default True
            Close open positions at the final bar.
        **strategy_params : Any
            Optional ``margin`` argument (default ``1.0``) and strategy
            parameters forwarded to ``Backtest.run()``.

        Returns
        -------
        dict[str, Any]
            ``backtesting.py`` results converted via ``stats.to_dict()``.

        Raises
        ------
        ValueError
            If required OHLCV columns are missing.
        """
        self._validate_data(df)
        # Copy first so the caller's DataFrame and index remain strictly immutable
        working_df = normalise_utc_index(df.copy())

        margin = strategy_params.pop("margin", 1.0)

        bt = Backtest(
            working_df,
            strategy_class,
            cash=cash,
            commission=commission,
            spread=spread,
            margin=margin,
            trade_on_close=trade_on_close,
            finalize_trades=finalize_trades,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*Broker canceled the relative-sized order due to insufficient margin.*",
            )
            stats = bt.run(**strategy_params)

        return stats.to_dict()

    def run_batch_backtest(
        self,
        strategy_class: type,
        data: pd.DataFrame | dict[str, pd.DataFrame] | None = None,
        asset_organiser: AssetOrganiser | None = None,
        symbols: str | list[str] | None = "all",
        cash: float = 10_000.0,
        commission: float | tuple[float, float] = 0.0,
        spread: float = 0.0,
        trade_on_close: bool = False,
        finalize_trades: bool = True,
        strict_cadence: bool = False,
        periods_per_year: float | None = None,
        **strategy_params: Any,
    ) -> dict[str, Any]:
        """
        Run backtests across a collection of tickers and compute pooled statistics.

        Parameters
        ----------
        strategy_class : type
            Uninstantiated ``backtesting.Strategy`` subclass.
        data : pd.DataFrame or dict[str, pd.DataFrame] or None, default None
            Raw DataFrame or mapping of ticker symbols to DataFrames.
        asset_organiser : AssetOrganiser or None, default None
            ``AssetOrganiser`` instance containing ``multi_asset_test``.
        symbols : str or list[str] or None, default "all"
            ``"all"`` to evaluate every available ticker, or a ticker / list of
            tickers to filter.
        cash : float, default 10_000.0
            Initial capital allocated per asset.
        commission : float or tuple[float, float], default 0.0
            Explicit commission rate (float fraction or fixed+relative tuple).
        spread : float, default 0.0
            Relative bid-ask spread applied to executions.
        trade_on_close : bool, default False
            Fill orders at current bar close rather than next bar open.
        finalize_trades : bool, default True
            Close open positions at the final bar.
        strict_cadence : bool, default False
            If ``True``, raise ``ValueError`` instead of warning when
            CUSUM/irregular bar cadence is detected for bar-count strategies.
        periods_per_year : float or None, default None
            Optional explicit annualisation factor forwarded to pooled Sharpe
            and Sortino calculations. When ``None``, inferred empirically from
            the active NAV timestamp span.
        **strategy_params : Any
            Keyword arguments forwarded to the strategy.

        Returns
        -------
        dict[str, Any]
            Flat dictionary of pooled/aggregate metrics (always consistent
            across empty and non-empty runs). Full per-asset and aggregate
            results are also stored in ``self.results``.

        Raises
        ------
        ValueError
            If both ``data`` and ``asset_organiser`` are supplied, ``data`` has
            an unsupported type, or ``strict_cadence=True`` encounters irregular
            bar spacing.
        """
        self.strategy_class = strategy_class
        self._last_execution_metadata = {
            "cash": cash,
            "commission": commission,
            "spread": spread,
            "trade_on_close": trade_on_close,
            "finalize_trades": finalize_trades,
            "strategy_params": dict(strategy_params),
        }

        individual_results: dict[str, dict[str, Any]] = {}
        data_map: dict[str, pd.DataFrame] = {}

        if asset_organiser is not None:
            if data is not None:
                raise ValueError(
                    "Cannot provide both 'data' and 'asset_organiser'. Choose one."
                )

            multiasset_test_data = asset_organiser.multi_asset_test
            if multiasset_test_data is None:
                logger.warning(
                    "AssetOrganiser has no test data. Call prepare_multi_asset_frame() first."
                )
                self.results = {"individual_results": {}, "average_metrics": {}}
                return self.results["average_metrics"]

            try:
                available_symbols = list(
                    multiasset_test_data.index.get_level_values("ticker").unique()
                )
            except (KeyError, AttributeError):
                available_symbols = []

            if symbols == "all" or symbols is None:
                target_symbols = available_symbols
            elif isinstance(symbols, list):
                target_symbols = symbols
            else:
                target_symbols = [symbols]

            for sym in target_symbols:
                if sym in available_symbols:
                    data_map[sym] = multiasset_test_data.xs(sym, level="ticker")
                else:
                    logger.info(
                        "Symbol '%s' not found in AssetOrganiser test data.", sym
                    )

        elif data is not None:
            if isinstance(data, pd.DataFrame):
                if isinstance(symbols, str) and symbols != "all":
                    symbol = symbols
                elif (
                    isinstance(symbols, list)
                    and len(symbols) > 0
                    and isinstance(symbols[0], str)
                ):
                    symbol = symbols[0]
                else:
                    symbol = "asset"
                data_map[symbol] = data
            elif isinstance(data, dict):
                if symbols == "all" or symbols is None:
                    data_map = dict(data)
                else:
                    target_symbols = symbols if isinstance(symbols, list) else [symbols]
                    for sym in target_symbols:
                        if sym in data:
                            data_map[sym] = data[sym]
                        else:
                            logger.info("Symbol '%s' not found in data dict.", sym)
            else:
                raise ValueError(
                    "Data must be a pandas DataFrame or a dictionary of DataFrames."
                )
        else:
            self.results = {"individual_results": {}, "average_metrics": {}}
            return self.results["average_metrics"]

        self._check_cadence_guard(
            strategy_class=strategy_class,
            data_map=data_map,
            asset_organiser=asset_organiser,
            strict_cadence=strict_cadence,
        )

        for sym, df in data_map.items():
            logger.info("Running backtest for %s...", sym)
            try:
                stats_dict = self.run_single_backtest(
                    df=df,
                    strategy_class=strategy_class,
                    cash=cash,
                    commission=commission,
                    spread=spread,
                    trade_on_close=trade_on_close,
                    finalize_trades=finalize_trades,
                    **strategy_params,
                )
                individual_results[sym] = stats_dict
                logger.info(
                    "Finished %s: Return %.2f%%", sym, stats_dict.get("Return [%]", 0.0)
                )
            except Exception as exc:
                logger.exception(
                    "Error running backtest for %s: %s",
                    sym,
                    type(exc).__name__,
                )
                individual_results[sym] = {"Error": f"{type(exc).__name__}: {exc}"}

        average_metrics = self._calculate_averages(
            individual_results, periods_per_year=periods_per_year
        )

        self.results = {
            "individual_results": individual_results,
            "average_metrics": average_metrics,
        }
        return self.results["average_metrics"]

    def save_batch_results(self, batch_run_name: str | None = None) -> str | None:
        """
        Persist valid batch backtest results and execution metadata atomically to SQLite.

        Error entries are excluded from database persistence. If any
        serialisation or database error occurs mid-batch, the entire
        ``batch_run_name`` transaction is rolled back.

        Parameters
        ----------
        batch_run_name : str or None, default None
            Optional explicit unique run name. When omitted, a UTC
            microsecond-timestamped identifier is generated automatically.

        Returns
        -------
        str or None
            The persisted ``batch_run_name``, or ``None`` if no results are
            available.
        """
        if not self.results_db or not self.results or not self.strategy_class:
            logger.info("No results to save.")
            return None

        individual_results = self.results.get("individual_results", {})
        if batch_run_name is None:
            ts = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S_%fZ")
            batch_run_name = f"{ts}_{self.strategy_class.__name__}"

        with self.results_db.conn:
            for ticker, result in individual_results.items():
                if not isinstance(result, dict) or "Error" in result:
                    logger.warning(
                        "Skipping persistence of failed backtest result for '%s'.",
                        ticker,
                    )
                    continue
                self.results_db.save_result(
                    ticker,
                    result,
                    batch_run_name,
                    metadata=self._last_execution_metadata,
                    commit=False,
                )

        return batch_run_name

    def _calculate_averages(
        self,
        results: dict[str, dict[str, Any]],
        periods_per_year: float | None = None,
    ) -> dict[str, Any]:
        """Delegate batch statistical aggregation to ``aggregate_batch_statistics``."""
        return aggregate_batch_statistics(results, periods_per_year=periods_per_year)
