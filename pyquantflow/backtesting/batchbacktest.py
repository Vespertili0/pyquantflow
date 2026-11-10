import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from backtesting import Backtest

from ..data.assetorganiser import AssetOrganiser
from .backtest_database import BacktestDatabaseManager

logger = logging.getLogger(__name__)


class BatchBacktester:
    """
    Utility class to manage and execute backtests over a batch of assets.

    It integrates seamlessly with the `AssetOrganiser` and directly handles pandas
    DataFrames or dictionaries of DataFrames. Support is included to export results
    to a SQLite database using `BacktestDatabaseManager`.
    """

    def __init__(self, results_db_path: str = "backtest_results.db") -> None:
        """
        Initializes the BatchBacktester.

        Args:
            results_db_path (str): The file path to the SQLite database where
                                   batch results will be stored.
        """
        self.results_db = BacktestDatabaseManager(results_db_path)
        self.results: dict[str, Any] | None = None
        self.strategy_class: type | None = None

    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Data must contain columns: {required_cols}")
        return df

    def run_single_backtest(
        self,
        df: pd.DataFrame,
        strategy_class: type,
        cash: float,
        commission: float | tuple[float, float],
        trade_on_close: bool,
        finalize_trades: bool,
        **strategy_params,
    ) -> dict[str, Any]:
        self._validate_data(df)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df = df.copy()

        # Adding margin to backtest instantiation allows size scaling and reduces margin errors natively if applicable
        # The margin argument requires a float in backtesting.py
        margin = strategy_params.pop("margin", 1.0)

        bt = Backtest(
            df,
            strategy_class,
            cash=cash,
            commission=commission,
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
        cash: float = 10000,
        commission: float | tuple[float, float] = (3.0, 0.0),
        trade_on_close: bool = False,
        finalize_trades: bool = True,
        **strategy_params: Any,
    ) -> dict[str, Any]:
        """
        Runs backtests for a list of tickers and aggregates the results.

        This method handles three input paradigms natively:
        1. Using an `AssetOrganiser` to parse multi-asset environments into separate streams.
        2. Passing a raw `pd.DataFrame` directly.
        3. Passing a dictionary mapping of ticker strings to `pd.DataFrame` objects.

        Args:
            strategy_class (type): The uninstantiated quantitative strategy class to backtest.
            data (Optional[Union[pd.DataFrame, Dict[str, pd.DataFrame]]]): Raw data to backtest.
                If it is a DataFrame, it maps to an "asset" symbol unless a single-element list
                is provided in `symbols`. If it is a dict, keys are interpreted as symbols.
            asset_organiser (Optional[AssetOrganiser]): AssetOrganiser instance containing
                the fully transformed test data to easily extract multiple symbol DataFrames.
            symbols (Optional[Union[str, List[str]]]): "all" to run on all available symbols,
                or a specific list of ticker symbols to isolate the backtest.
            cash (float): The initial cash balance allocated to the portfolio.
            commission (Union[float, Tuple[float, float]]): Execution commission rate.
                Can be a float percentage or a mixed tuple setup.
            trade_on_close (bool): Whether to calculate execution fills against the close price
                of the given period instead of the next open price.
            finalize_trades (bool): Whether to forcibly close all open positions at the end
                of the series.
            **strategy_params (Any): Additional dynamic arguments directly forwarded
                to populate strategy configuration attributes.

        Returns:
            Dict[str, Any]: A dictionary containing dynamically averaged metrics across all assets.
        """
        self.strategy_class = strategy_class
        individual_results = {}
        data_map: dict[str, pd.DataFrame] = {}

        if asset_organiser is not None:
            if data is not None:
                raise ValueError(
                    "Cannot provide both 'data' and 'asset_organiser'. Choose one."
                )

            # Use AssetOrganiser
            multiasset_test_data = asset_organiser.multi_asset_test
            if multiasset_test_data is None:
                logger.warning(
                    "AssetOrganiser has no test data. Call prepare_multi_asset_frame() first."
                )
                self.results = {"individual_results": {}, "average_metrics": {}}
                return self.results
            try:
                available_symbols = list(
                    multiasset_test_data.index.get_level_values("ticker").unique()
                )
            except (KeyError, AttributeError):
                available_symbols = []

            if symbols == "all":
                target_symbols = available_symbols
            elif isinstance(symbols, list):
                target_symbols = symbols
            else:
                target_symbols = [symbols]  # Handle single string case

            for sym in target_symbols:
                if sym in available_symbols:
                    data_map[sym] = multiasset_test_data.xs(sym, level="ticker")
                else:
                    logger.info(
                        f"Warning: Symbol '{sym}' not found in AssetOrganiser test data."
                    )

        elif data is not None:
            # Direct data handling
            if isinstance(data, pd.DataFrame):
                if isinstance(symbols, str) and symbols != "all":
                    symbol: str = symbols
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
                data_map = data
            else:
                raise ValueError(
                    "Data must be a pandas DataFrame or a dictionary of DataFrames."
                )
        else:
            self.results = {"individual_results": {}, "average_metrics": {}}
            return self.results

        for sym, df in data_map.items():
            logger.info(f"Running backtest for {sym}...")
            try:
                stats_dict = self.run_single_backtest(
                    df=df,
                    strategy_class=strategy_class,
                    cash=cash,
                    commission=commission,
                    trade_on_close=trade_on_close,
                    finalize_trades=finalize_trades,
                    **strategy_params,
                )
                individual_results[sym] = stats_dict
                logger.info(f"Finished {sym}: Return {stats_dict['Return [%]']:.2f}%")
            except Exception as e:
                logger.error(f"Error running backtest for {sym}: {type(e).__name__}")
                individual_results[sym] = {"Error": type(e).__name__}

        # Calculate averages
        average_metrics = self._calculate_averages(individual_results)

        self.results = {
            "individual_results": individual_results,
            "average_metrics": average_metrics,
        }
        return self.results["average_metrics"]

    def save_batch_results(self):
        """
        Saves the batch backtest results to the database with a unique batch run name.
        Uses the results and strategy_class stored in self from the last run.

        Returns:
            str: The generated batch run name, or None if no results available.
        """
        from datetime import datetime

        if not self.results or not self.strategy_class:
            logger.info("No results to save.")
            return None

        individual_results = self.results.get("individual_results", {})
        batch_run_name = (
            f"{datetime.now().strftime('%Y-%m-%d')}_{self.strategy_class.__name__}"
        )

        for ticker, result in individual_results.items():
            self.results_db.save_result(ticker, result, batch_run_name)

        return batch_run_name

    def _calculate_averages(self, results):
        """
        Calculates average metrics from a dictionary of results.
        """
        metrics_to_average = [
            "Duration",
            "Exposure Time [%]",
            "Equity Final [$]",
            "Equity Peak [$]",
            "Return [%]",
            "Buy & Hold Return [%]",
            "Return (Ann.) [%]",
            "Volatility (Ann.) [%]",
            "CAGR [%]",
            "Sharpe Ratio",
            "Sortino Ratio",
            "Calmar Ratio",
            "Alpha [%]",
            "Beta",
            "Max. Drawdown [%]",
            "Avg. Drawdown [%]",
            "Max. Drawdown Duration",
            "Avg. Drawdown Duration",
            "# Trades",
            "Win Rate [%]",
            "Best Trade [%]",
            "Worst Trade [%]",
            "Avg. Trade [%]",
            "Max. Trade Duration",
            "Avg. Trade Duration",
            "Profit Factor",
            "Expectancy [%]",
            "SQN",
            "Kelly Criterion",
        ]

        aggregated_values = {metric: [] for metric in metrics_to_average}
        total_wins = 0.0
        total_win_trades = 0
        total_gross_profit = 0.0
        total_gross_loss = 0.0
        has_gross_profit_loss = False
        trade_count_pfs: list[float] = []
        trade_count_weights: list[int] = []

        for stats in results.values():
            if "Error" in stats:
                continue

            # Track trade counts for pooled non-additive metrics
            n_trades = stats.get("# Trades")
            if n_trades is None:
                n_trades = stats.get("Trades")
            has_trades = (
                n_trades is not None and not pd.isna(n_trades) and n_trades > 0
            )

            # Win Rate pooling: sum(Wins) / sum(Trades) to prevent Simpson's paradox
            if (
                has_trades
                and "Win Rate [%]" in stats
                and not pd.isna(stats["Win Rate [%]"])
            ):
                wins = float(n_trades) * (float(stats["Win Rate [%]"]) / 100.0)
                total_wins += wins
                total_win_trades += int(n_trades)

            # Profit Factor pooling: sum(Gross Profit) / sum(|Gross Loss|)
            gp = stats.get("Gross Profit")
            gl = stats.get("Gross Loss")
            if (
                gp is not None
                and gl is not None
                and not pd.isna(gp)
                and not pd.isna(gl)
            ):
                total_gross_profit += float(gp)
                total_gross_loss += abs(float(gl))
                has_gross_profit_loss = True
            elif (
                "_trades" in stats
                and isinstance(stats["_trades"], pd.DataFrame)
                and len(stats["_trades"]) > 0
            ):
                ret_col = (
                    "ReturnPct"
                    if "ReturnPct" in stats["_trades"].columns
                    else "PnL"
                )
                if ret_col in stats["_trades"].columns:
                    rets = stats["_trades"][ret_col]
                    g_prof = float(rets[rets > 0].sum())
                    g_loss = float(abs(rets[rets < 0].sum()))
                    total_gross_profit += g_prof
                    total_gross_loss += g_loss
                    has_gross_profit_loss = True
            elif (
                has_trades
                and "Profit Factor" in stats
                and not pd.isna(stats["Profit Factor"])
            ):
                trade_count_pfs.append(float(stats["Profit Factor"]))
                trade_count_weights.append(int(n_trades))

            for metric in metrics_to_average:
                if metric in stats:
                    val = stats[metric]
                    # Handle Timedelta and other non-numeric types if necessary
                    # backtesting.py returns Timedeltas for durations.
                    # We can convert them to days or seconds for averaging.
                    if isinstance(val, pd.Timedelta):
                        val = val.total_seconds()

                    # Handle NaN or infinite
                    if pd.isna(val) or np.isinf(val):
                        continue

                    aggregated_values[metric].append(val)

        averages = {}
        for metric, values in aggregated_values.items():
            if values:
                avg = np.mean(values)
                # Convert back to Timedelta if it was a duration
                if "Duration" in metric:
                    averages[metric] = pd.Timedelta(seconds=avg)
                else:
                    averages[metric] = avg
            else:
                averages[metric] = np.nan

        # Replace non-additive metrics with pooled calculations:
        # 1. Pooled Win Rate = sum(Wins) / sum(Trades)
        if total_win_trades > 0:
            averages["Win Rate [%]"] = (total_wins / total_win_trades) * 100.0

        # 2. Pooled Profit Factor = sum(Gross Profit) / sum(|Gross Loss|)
        if has_gross_profit_loss:
            if total_gross_loss > 0:
                averages["Profit Factor"] = total_gross_profit / total_gross_loss
            elif total_gross_profit > 0:
                averages["Profit Factor"] = np.inf
            else:
                averages["Profit Factor"] = np.nan
        elif trade_count_pfs and sum(trade_count_weights) > 0:
            averages["Profit Factor"] = float(
                np.average(trade_count_pfs, weights=trade_count_weights)
            )

        return averages
