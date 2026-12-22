import logging
import sqlite3
import warnings
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyquantflow.backtesting.batchbacktest import (
    BatchBacktester,
    aggregate_batch_statistics,
)
from pyquantflow.data.assetorganiser import AssetOrganiser, PipelineStage
from pyquantflow.strategies.example_strategy import SmaCross
from tests.strategies import ohlcv_series


@pytest.fixture
def sample_data():
    """Provides a valid sample DataFrame for backtesting."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2023-01-01", periods=60, freq="D", tz="UTC")
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=60))
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.5,
            "Low": close - 1.5,
            "Close": close,
            "Volume": rng.integers(100, 1000, size=60),
        },
        index=dates,
    )
    return df


@pytest.fixture
def backtester():
    """Initialises a BatchBacktester with an in-memory database."""
    with BatchBacktester(":memory:") as bt:
        yield bt


@pytest.mark.offline
def test_validate_data_valid(backtester, sample_data):
    """Test that a valid DataFrame passes validation unaltered."""
    validated = backtester._validate_data(sample_data)
    pd.testing.assert_frame_equal(validated, sample_data)


@pytest.mark.offline
def test_validate_data_missing_columns(backtester, sample_data):
    """Test that missing mandatory columns raise a ValueError."""
    df_missing = sample_data.drop(columns=["Close"])
    with pytest.raises(ValueError, match="Data must contain columns:"):
        backtester._validate_data(df_missing)


@pytest.mark.offline
def test_batch_backtester_context_manager_closes_db():
    """Verify BatchBacktester closes its SQLite connection on context exit."""
    with BatchBacktester(":memory:") as bt:
        bt.results_db.conn.execute("SELECT 1")

    with pytest.raises(sqlite3.ProgrammingError):
        bt.results_db.conn.execute("SELECT 1")


@pytest.mark.offline
def test_run_single_backtest_does_not_mutate_caller_dataframe(backtester, sample_data):
    """Caller DataFrame and its index must remain byte-for-byte untouched."""
    # 1. String index
    df_str = sample_data.copy()
    df_str.index = df_str.index.strftime("%Y-%m-%d")
    df_str_before = df_str.copy(deep=True)

    backtester.run_single_backtest(
        df=df_str,
        strategy_class=SmaCross,
        cash=10_000.0,
        commission=0.0,
        spread=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    pd.testing.assert_frame_equal(df_str, df_str_before, check_exact=True)
    assert not isinstance(df_str.index, pd.DatetimeIndex)

    # 2. Timezone-naive DatetimeIndex
    df_naive = sample_data.copy()
    df_naive.index = df_naive.index.tz_localize(None)
    df_naive_before = df_naive.copy(deep=True)

    backtester.run_single_backtest(
        df=df_naive,
        strategy_class=SmaCross,
        cash=10_000.0,
        commission=0.0,
        spread=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    pd.testing.assert_frame_equal(df_naive, df_naive_before, check_exact=True)
    assert df_naive.index.tz is None

    # 3. Non-UTC timezone-aware DatetimeIndex
    df_syd = sample_data.copy()
    df_syd.index = df_syd.index.tz_convert("Australia/Sydney")
    df_syd_before = df_syd.copy(deep=True)

    backtester.run_single_backtest(
        df=df_syd,
        strategy_class=SmaCross,
        cash=10_000.0,
        commission=0.0,
        spread=0.0,
        trade_on_close=False,
        finalize_trades=True,
    )
    pd.testing.assert_frame_equal(df_syd, df_syd_before, check_exact=True)
    assert str(df_syd.index.tz) == "Australia/Sydney"


@pytest.mark.offline
@patch("pyquantflow.backtesting.batchbacktest.Backtest")
def test_run_single_backtest_forwards_spread_and_commission(
    mock_backtest, backtester, sample_data
):
    """Verify spread, commission, margin, and strategy params are forwarded cleanly."""
    mock_bt_instance = mock_backtest.return_value
    mock_stats = MagicMock()
    mock_stats.to_dict.return_value = {"Return [%]": 10.0}
    mock_bt_instance.run.return_value = mock_stats

    stats = backtester.run_single_backtest(
        df=sample_data,
        strategy_class=SmaCross,
        cash=25_000.0,
        commission=0.001,
        spread=0.0005,
        trade_on_close=True,
        finalize_trades=True,
        margin=0.5,
        n1=5,
    )

    mock_backtest.assert_called_once()
    kwargs = mock_backtest.call_args[1]
    assert kwargs["cash"] == 25_000.0
    assert kwargs["commission"] == 0.001
    assert kwargs["spread"] == 0.0005
    assert kwargs["margin"] == 0.5
    assert kwargs["trade_on_close"] is True
    mock_bt_instance.run.assert_called_once_with(n1=5)
    assert stats == {"Return [%]": 10.0}


@pytest.mark.offline
def test_run_batch_backtest_default_commission_is_zero(sample_data):
    """Default commission must be explicit 0.0 (not arbitrary (3.0, 0.0))."""
    with (
        BatchBacktester(":memory:") as bt,
        patch.object(
            bt, "run_single_backtest", return_value={"Return [%]": 1.0}
        ) as mock_run,
    ):
        bt.run_batch_backtest(SmaCross, data=sample_data)
        kwargs = mock_run.call_args.kwargs
        assert kwargs["commission"] == 0.0
        assert kwargs["spread"] == 0.0


@pytest.mark.offline
def test_run_batch_backtest_conflict(backtester, sample_data):
    """Test that providing both data and asset_organiser raises an error."""
    organiser = MagicMock(spec=AssetOrganiser)
    with pytest.raises(
        ValueError, match="Cannot provide both 'data' and 'asset_organiser'"
    ):
        backtester.run_batch_backtest(
            SmaCross, data=sample_data, asset_organiser=organiser
        )


@pytest.mark.offline
def test_run_batch_backtest_empty_return_schema_consistent(backtester):
    """Empty and missing-test-data runs must return flat average_metrics dict `{}`."""
    res_no_data = backtester.run_batch_backtest(SmaCross)
    assert res_no_data == {}
    assert backtester.results == {"individual_results": {}, "average_metrics": {}}

    organiser = MagicMock(spec=AssetOrganiser)
    organiser.multi_asset_test = None
    organiser._is_downsampled = False
    organiser.stage = PipelineStage.UNPREPARED
    organiser.cusum_events_map = None
    res_no_test = backtester.run_batch_backtest(SmaCross, asset_organiser=organiser)
    assert res_no_test == {}
    assert backtester.results == {"individual_results": {}, "average_metrics": {}}


@pytest.mark.offline
def test_run_batch_backtest_invalid_data(backtester):
    """Test behaviour when data is not a DataFrame or dictionary."""
    with pytest.raises(
        ValueError, match="Data must be a pandas DataFrame or a dictionary"
    ):
        backtester.run_batch_backtest(SmaCross, data=[1, 2, 3])


@pytest.mark.offline
def test_run_batch_backtest_dict_respects_symbols_filter(backtester, sample_data):
    """Dict input must respect the symbols filter and never alias caller's dict."""
    data_map = {"SYM1": sample_data, "SYM2": sample_data, "SYM3": sample_data}
    backtester.run_batch_backtest(SmaCross, data=data_map, symbols=["SYM1", "SYM3"])
    ind_res = backtester.results["individual_results"]
    assert set(ind_res.keys()) == {"SYM1", "SYM3"}
    assert "SYM2" not in ind_res


@pytest.mark.offline
def test_run_batch_backtest_logs_traceback_and_skips_error_db_persistence(
    backtester, sample_data, caplog
):
    """Exceptions must log full tracebacks and must NOT be persisted to SQLite."""
    bad_df = sample_data.drop(columns=["Close"])
    data_map = {"BAD": bad_df, "GOOD": sample_data}

    with caplog.at_level(logging.ERROR):
        backtester.run_batch_backtest(SmaCross, data=data_map)

    assert "Error" in backtester.results["individual_results"]["BAD"]
    assert "Return [%]" in backtester.results["individual_results"]["GOOD"]
    # Traceback must be captured on the error log record
    error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(r.exc_info is not None for r in error_records)

    batch_name = backtester.save_batch_results()
    assert batch_name is not None
    rows = backtester.results_db.load_results(batch_run_name=batch_name)
    saved_tickers = [r["ticker"] for r in rows]
    assert saved_tickers == ["GOOD"]
    assert "BAD" not in saved_tickers


@pytest.mark.offline
def test_save_batch_results_unique_run_names_and_metadata(backtester, sample_data):
    """Back-to-back saves must generate distinct batch_run_names and persist execution metadata."""
    backtester.run_batch_backtest(
        SmaCross,
        data={"SYM1": sample_data},
        cash=15_000.0,
        commission=0.002,
        spread=0.0005,
        trade_on_close=True,
    )
    name_1 = backtester.save_batch_results()
    name_2 = backtester.save_batch_results()
    assert name_1 is not None and name_2 is not None
    assert name_1 != name_2

    rows = backtester.results_db.load_results(batch_run_name=name_1)
    assert len(rows) == 1
    meta = rows[0]["metadata"]
    assert meta["cash"] == 15_000.0
    assert meta["commission"] == 0.002
    assert meta["spread"] == 0.0005
    assert meta["trade_on_close"] is True


# ---------------------------------------------------------------------------
# Oracle E & Statistical Aggregation Tests (aggregate_batch_statistics)
# ---------------------------------------------------------------------------


@pytest.mark.offline
def test_oracle_e_simpsons_paradox_profit_factor(oracle_e_simpsons_pf):
    """Oracle E: pooled PF must equal 110/901 and pooled WR must equal (11/102)*100."""
    agg = aggregate_batch_statistics(oracle_e_simpsons_pf.individual_stats)

    assert np.isclose(
        agg["Profit Factor"],
        oracle_e_simpsons_pf.expected_pooled_profit_factor,
        rtol=1e-9,
    )
    assert np.isclose(
        agg["Win Rate [%]"],
        oracle_e_simpsons_pf.expected_pooled_win_rate_pct,
        rtol=1e-9,
    )
    # Must NOT match naive unweighted averages
    assert not np.isclose(
        agg["Profit Factor"], oracle_e_simpsons_pf.naive_mean_profit_factor, rtol=1e-2
    )
    assert not np.isclose(
        agg["Win Rate [%]"], oracle_e_simpsons_pf.naive_mean_win_rate_pct, rtol=1e-2
    )


@pytest.mark.offline
def test_aggregate_pools_currency_pnl_never_return_pct():
    """Profit Factor must pool strictly from currency PnL, never ReturnPct."""
    individual = {
        "SMALL_NOTIONAL": {
            "# Trades": 2,
            "Win Rate [%]": 50.0,
            "_trades": pd.DataFrame(
                {
                    "PnL": [10.0, -5.0],
                    "ReturnPct": [0.50, -0.25],  # +50% / -25% on $20 notional
                }
            ),
        },
        "LARGE_NOTIONAL": {
            "# Trades": 2,
            "Win Rate [%]": 50.0,
            "_trades": pd.DataFrame(
                {
                    "PnL": [100.0, -200.0],
                    "ReturnPct": [0.01, -0.02],  # +1% / -2% on $10,000 notional
                }
            ),
        },
    }
    agg = aggregate_batch_statistics(individual)
    expected_pf = (10.0 + 100.0) / (5.0 + 200.0)
    assert np.isclose(agg["Profit Factor"], expected_pf, rtol=1e-9)


@pytest.mark.offline
def test_aggregate_excludes_inf_profit_factor_in_fallback():
    """A single zero-loss asset with Profit Factor = np.inf must not poison fallback PF."""
    individual = {
        "ZERO_LOSS": {
            "# Trades": 2,
            "Win Rate [%]": 100.0,
            "Profit Factor": np.inf,
        },
        "NORMAL": {
            "# Trades": 10,
            "Win Rate [%]": 60.0,
            "Profit Factor": 1.5,
        },
    }
    agg = aggregate_batch_statistics(individual)
    assert np.isfinite(agg["Profit Factor"])
    assert np.isclose(agg["Profit Factor"], 1.5, rtol=1e-9)


@pytest.mark.offline
def test_aggregate_omits_unweighted_non_additive_ratios_without_equity_curve():
    """Non-additive ratios must NOT be computed as unweighted arithmetic means."""
    individual = {
        "A": {
            "# Trades": 5,
            "Win Rate [%]": 60.0,
            "Return [%]": 10.0,
            "Sharpe Ratio": 2.0,
            "Sortino Ratio": 3.0,
            "Calmar Ratio": 1.5,
            "CAGR [%]": 12.0,
            "Max. Drawdown [%]": -5.0,
            "Expectancy [%]": 2.0,
            "Kelly Criterion": 0.4,
        },
        "B": {
            "# Trades": 50,
            "Win Rate [%]": 40.0,
            "Return [%]": -20.0,
            "Sharpe Ratio": -1.0,
            "Sortino Ratio": -1.5,
            "Calmar Ratio": -0.5,
            "CAGR [%]": -18.0,
            "Max. Drawdown [%]": -30.0,
            "Expectancy [%]": -0.4,
            "Kelly Criterion": -0.2,
        },
    }
    agg = aggregate_batch_statistics(individual)
    for forbidden in (
        "Sharpe Ratio",
        "Sortino Ratio",
        "Calmar Ratio",
        "CAGR [%]",
        "Max. Drawdown [%]",
        "Return [%]",
        "Avg. Trade [%]",
        "Expectancy [%]",
        "Kelly Criterion",
    ):
        assert forbidden not in agg, (
            f"Non-additive metric '{forbidden}' must not be arithmetically averaged."
        )


@pytest.mark.offline
def test_aggregate_omits_avg_trade_pct_even_with_equity_curves():
    """Avg. Trade [%] must never be arithmetically averaged across unequal trade counts."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")
    individual = {
        "A": {
            "# Trades": 2,
            "Win Rate [%]": 50.0,
            "Avg. Trade [%]": 10.0,
            "_equity_curve": pd.DataFrame(
                {"Equity": [100.0, 105.0, 110.0, 110.0, 120.0]}, index=dates
            ),
        },
        "B": {
            "# Trades": 50,
            "Win Rate [%]": 50.0,
            "Avg. Trade [%]": -1.0,
            "_equity_curve": pd.DataFrame(
                {"Equity": [100.0, 99.0, 98.0, 97.0, 96.0]}, index=dates
            ),
        },
    }
    agg = aggregate_batch_statistics(individual)
    assert "Avg. Trade [%]" not in agg
    assert "Return [%]" in agg


@pytest.mark.offline
def test_pooled_equity_metrics_intraday_annualisation_and_override():
    """1h equity curves infer intraday annualisation unless periods_per_year is overridden."""
    dates = pd.date_range("2023-01-01", periods=100, freq="1h", tz="UTC")
    rets = np.where(np.arange(99) % 2 == 0, 0.01, -0.005)
    equity = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    individual = {
        "H1": {
            "# Trades": 10,
            "Win Rate [%]": 50.0,
            "_equity_curve": pd.DataFrame({"Equity": equity}, index=dates),
        }
    }
    agg_inferred = aggregate_batch_statistics(individual)
    agg_daily_override = aggregate_batch_statistics(individual, periods_per_year=252.0)

    years = (dates[-1] - dates[0]).total_seconds() / (365.25 * 86_400.0)
    expected_inferred_factor = 99 / years
    expected_ratio = np.sqrt(expected_inferred_factor / 252.0)

    assert np.isclose(
        agg_inferred["Sharpe Ratio"] / agg_daily_override["Sharpe Ratio"],
        expected_ratio,
        rtol=1e-9,
    )
    assert np.isclose(
        agg_inferred["Sortino Ratio"] / agg_daily_override["Sortino Ratio"],
        expected_ratio,
        rtol=1e-9,
    )


@pytest.mark.offline
def test_pooled_sortino_rms_downside_constant_and_single_negative():
    """Sortino uses RMS downside semi-deviation from zero so constant or single losses stay defined."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")
    # Constant negative returns (-0.01 twice, +0.02 twice) -> downside.std() == 0.0
    rets_const = np.array([0.02, -0.01, 0.02, -0.01])
    eq_const = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets_const)])
    agg_const = aggregate_batch_statistics(
        {
            "CONST": {
                "# Trades": 4,
                "Win Rate [%]": 50.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_const}, index=dates),
            }
        },
        periods_per_year=252.0,
    )
    expected_rms_const = np.sqrt(np.mean(np.minimum(rets_const, 0.0) ** 2))
    expected_sortino_const = (np.mean(rets_const) / expected_rms_const) * np.sqrt(252.0)
    assert "Sortino Ratio" in agg_const
    assert np.isclose(agg_const["Sortino Ratio"], expected_sortino_const, rtol=1e-9)

    # Single negative return bar -> still defined under RMS semi-deviation
    rets_single = np.array([0.02, 0.03, -0.01, 0.01])
    eq_single = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets_single)])
    agg_single = aggregate_batch_statistics(
        {
            "SINGLE": {
                "# Trades": 4,
                "Win Rate [%]": 75.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_single}, index=dates),
            }
        },
        periods_per_year=252.0,
    )
    expected_rms_single = np.sqrt(np.mean(np.minimum(rets_single, 0.0) ** 2))
    expected_sortino_single = (np.mean(rets_single) / expected_rms_single) * np.sqrt(
        252.0
    )
    assert np.isclose(agg_single["Sortino Ratio"], expected_sortino_single, rtol=1e-9)


@pytest.mark.offline
def test_pooled_equity_metrics_staggered_starts_no_bfill_and_wipeout_guard():
    """Late-starting assets must not backfill onto pre-inception bars; wipeout steps stay finite."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")
    eq_a = pd.Series([100.0, 110.0, 110.0, 121.0, 121.0], index=dates)
    eq_b = pd.Series([100.0, 110.0, 110.0], index=dates[2:])

    agg = aggregate_batch_statistics(
        {
            "A": {
                "# Trades": 2,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_a}),
            },
            "B": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_b}),
            },
        }
    )
    # Day 0->1: +10%, Day 1->2: 0%, Day 2->3: (11+10)/(110+100)=+10%, Day 3->4: 0% => 21%
    assert np.isclose(agg["Return [%]"], 21.0, rtol=1e-9)

    # Full-equity wipeout followed by flat zero equity must not inject NaN/Inf
    eq_wipeout = pd.Series([100.0, 0.0, 0.0, 0.0, 0.0], index=dates)
    agg_wipe = aggregate_batch_statistics(
        {
            "WIPE": {
                "# Trades": 1,
                "Win Rate [%]": 0.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_wipeout}),
            }
        }
    )
    assert np.isfinite(agg_wipe["Return [%]"])
    assert np.isclose(agg_wipe["Return [%]"], -100.0, rtol=1e-9)


@pytest.mark.offline
def test_pooled_equity_metrics_masks_post_termination_without_dropping_internal_gaps():
    """Terminated assets must not dilute later returns; intra-lifespan gaps stay forward-filled."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")
    # Asset A ends on day 2; Asset B runs through day 4.
    # Day 0->1: A +10%, B 0% => +5%; Day 1->2: 0%; Day 2->3: B +10% only; Day 3->4: B +10% only.
    eq_a = pd.Series([100.0, 110.0, 110.0], index=dates[:3])
    eq_b = pd.Series([100.0, 100.0, 100.0, 110.0, 121.0], index=dates)
    agg = aggregate_batch_statistics(
        {
            "A": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_a}),
            },
            "B": {
                "# Trades": 2,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_b}),
            },
        }
    )
    expected_ret = ((1.05 * 1.0 * 1.10 * 1.10) - 1.0) * 100.0
    assert np.isclose(agg["Return [%]"], expected_ret, rtol=1e-9)

    # Intra-lifespan gap on day 1 for Asset A remains forward-filled (value 100.0) across day 1.
    # Day 0->1: A ffilled (100->100, 0%), B (100->110, +10%) => +5%.
    # Day 1->2: A (100->120, +20%), B (110->110, 0%) => (20 + 0) / (100 + 110) = +20/210.
    # Day 2->3: A (120->120, 0%), B (110->110, 0%) => 0%.
    eq_a_gap = pd.Series([100.0, 120.0, 120.0], index=dates[[0, 2, 3]])
    eq_b_full = pd.Series([100.0, 110.0, 110.0, 110.0], index=dates[:4])
    agg_gap = aggregate_batch_statistics(
        {
            "A": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_a_gap}),
            },
            "B": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_b_full}),
            },
        }
    )
    expected_gap_ret = ((1.05 * (1.0 + 20.0 / 210.0)) - 1.0) * 100.0
    assert np.isclose(agg_gap["Return [%]"], expected_gap_ret, rtol=1e-9)


@pytest.mark.offline
def test_pooled_equity_metrics_normalises_mixed_timezones_and_duplicates():
    """Mixed tz-naive, non-UTC, and duplicate UTC timestamps must align cleanly without errors."""
    dates_utc = pd.date_range("2023-01-01", periods=4, freq="D", tz="UTC")
    eq_naive = pd.Series(
        [100.0, 110.0, 110.0, 110.0], index=dates_utc.tz_localize(None)
    )
    eq_syd = pd.Series(
        [100.0, 100.0, 110.0, 110.0], index=dates_utc.tz_convert("Australia/Sydney")
    )
    dup_index = pd.DatetimeIndex(
        [dates_utc[0], dates_utc[1], dates_utc[1], dates_utc[2], dates_utc[3]]
    )
    # Keep last duplicate at day 1 -> 100.0
    eq_dup = pd.Series([100.0, 999.0, 100.0, 100.0, 100.0], index=dup_index)

    agg = aggregate_batch_statistics(
        {
            "NAIVE": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_naive}),
            },
            "SYD": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_syd}),
            },
            "DUP": {
                "# Trades": 1,
                "Win Rate [%]": 0.0,
                "_equity_curve": pd.DataFrame({"Equity": eq_dup}),
            },
        }
    )
    # Day 0->1: (10+0+0)/(300); Day 1->2: (0+10+0)/(310); Day 2->3: 0
    expected = (((1.0 + 10.0 / 300.0) * (1.0 + 10.0 / 310.0)) - 1.0) * 100.0
    assert np.isclose(agg["Return [%]"], expected, rtol=1e-9)


@pytest.mark.offline
def test_pooled_equity_metrics_supports_integer_range_index():
    """Integer/RangeIndex equity curves must remain supported with 252.0 default annualisation."""
    rets = np.array([0.02, -0.01, 0.03, -0.005])
    eq = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    agg = aggregate_batch_statistics(
        {
            "INT": {
                "# Trades": 2,
                "Win Rate [%]": 50.0,
                "_equity_curve": pd.DataFrame({"Equity": eq}),
            }
        }
    )
    expected_sharpe = (np.mean(rets) / np.std(rets, ddof=1)) * np.sqrt(252.0)
    assert np.isclose(agg["Sharpe Ratio"], expected_sharpe, rtol=1e-9)


@pytest.mark.offline
def test_aggregate_empty_and_errors_only():
    """Empty or all-error results return empty dict."""
    assert aggregate_batch_statistics({}) == {}
    assert aggregate_batch_statistics({"A": {"Error": "ValueError"}}) == {}


@pytest.mark.offline
def test_calculate_averages_delegates_to_aggregate_batch_statistics(
    backtester, oracle_e_simpsons_pf
):
    """BatchBacktester._calculate_averages must delegate to aggregate_batch_statistics."""
    direct = aggregate_batch_statistics(oracle_e_simpsons_pf.individual_stats)
    via_method = backtester._calculate_averages(oracle_e_simpsons_pf.individual_stats)
    assert direct == via_method


# ---------------------------------------------------------------------------
# CUSUM Cadence Guard Tests
# ---------------------------------------------------------------------------


@pytest.mark.offline
def test_cusum_cadence_guard_warns_on_downsampled_organiser(backtester, sample_data):
    """Detect both PipelineStage.DOWNSAMPLED and post-CUSUM PipelineStage.WEIGHTED."""
    multi_idx = pd.MultiIndex.from_product(
        [sample_data.index, ["SYM1"]], names=["datetime", "ticker"]
    )
    panel = pd.DataFrame(
        sample_data.values, index=multi_idx, columns=sample_data.columns
    )

    for stage in (PipelineStage.DOWNSAMPLED, PipelineStage.WEIGHTED):
        organiser = MagicMock(spec=AssetOrganiser)
        organiser.multi_asset_test = panel
        organiser.stage = stage
        organiser._is_downsampled = True
        organiser.cusum_events_map = {"SYM1": sample_data.index[::5]}

        with pytest.warns(UserWarning, match="(?i)cusum|downsampled|irregular"):
            backtester.run_batch_backtest(SmaCross, asset_organiser=organiser)


@pytest.mark.offline
def test_cusum_cadence_guard_strict_mode_raises(backtester, sample_data):
    """strict_cadence=True must raise ValueError on downsampled AssetOrganiser."""
    multi_idx = pd.MultiIndex.from_product(
        [sample_data.index, ["SYM1"]], names=["datetime", "ticker"]
    )
    panel = pd.DataFrame(
        sample_data.values, index=multi_idx, columns=sample_data.columns
    )

    organiser = MagicMock(spec=AssetOrganiser)
    organiser.multi_asset_test = panel
    organiser.stage = PipelineStage.WEIGHTED
    organiser._is_downsampled = True
    organiser.cusum_events_map = {"SYM1": sample_data.index[::5]}

    with pytest.raises(ValueError, match="(?i)cusum|downsampled|irregular"):
        backtester.run_batch_backtest(
            SmaCross, asset_organiser=organiser, strict_cadence=True
        )


@pytest.mark.offline
def test_cusum_cadence_guard_warns_on_irregular_timestamp_gaps(backtester, sample_data):
    """Direct DataFrame with highly irregular CUSUM-like timestamp gaps must emit warning."""
    # Construct irregular gaps: 1d, 1d, 15d, 1d, 22d, 1d, ...
    offsets = np.cumsum([0, 1, 1, 15, 1, 22, 1, 1, 18, 1] * 6)[: len(sample_data)]
    irregular_dates = pd.Timestamp("2023-01-01", tz="UTC") + pd.to_timedelta(
        offsets, unit="D"
    )
    irregular_df = sample_data.copy()
    irregular_df.index = irregular_dates

    with pytest.warns(UserWarning, match="(?i)irregular|cadence"):
        backtester.run_batch_backtest(SmaCross, data={"IRREG": irregular_df})


@pytest.mark.offline
def test_cusum_cadence_guard_ignores_stale_cusum_events_map_when_prepared(
    backtester, sample_data
):
    """Prepared continuous AssetOrganiser with stale cusum_events_map must not emit cadence warning."""
    multi_idx = pd.MultiIndex.from_product(
        [sample_data.index, ["SYM1"]], names=["datetime", "ticker"]
    )
    panel = pd.DataFrame(
        sample_data.values, index=multi_idx, columns=sample_data.columns
    )

    organiser = MagicMock(spec=AssetOrganiser)
    organiser.multi_asset_test = panel
    organiser.stage = PipelineStage.PREPARED
    organiser._is_downsampled = False
    organiser.cusum_events_map = {"SYM1": sample_data.index[::5]}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backtester.run_batch_backtest(SmaCross, asset_organiser=organiser)

    cadence_warnings = [
        w for w in caught if "non-uniform cadence" in str(w.message).lower()
    ]
    assert cadence_warnings == []


@pytest.mark.offline
def test_pooled_cagr_short_intraday_slice_no_overflow_and_forwards_periods_per_year(
    sample_data,
):
    """Short 1-minute equity slice must not raise OverflowError; run_batch_backtest forwards periods_per_year."""
    dates = pd.date_range("2023-01-01 09:30", periods=5, freq="1min", tz="UTC")
    eq = pd.Series([100.0, 100.5, 101.0, 101.5, 102.0], index=dates)
    agg = aggregate_batch_statistics(
        {
            "FAST": {
                "# Trades": 1,
                "Win Rate [%]": 100.0,
                "_equity_curve": pd.DataFrame({"Equity": eq}),
            }
        }
    )
    assert np.isclose(agg["Return [%]"], 2.0, rtol=1e-9)
    assert "CAGR [%]" not in agg
    assert "Calmar Ratio" not in agg

    with (
        BatchBacktester(":memory:") as bt,
        patch.object(
            bt,
            "run_single_backtest",
            return_value={
                "# Trades": 5,
                "Win Rate [%]": 60.0,
                "_equity_curve": pd.DataFrame(
                    {"Equity": np.linspace(100.0, 110.0, len(sample_data))},
                    index=sample_data.index,
                ),
            },
        ),
    ):
        res_252 = bt.run_batch_backtest(
            SmaCross, data={"SYM1": sample_data}, periods_per_year=252.0
        )
        res_12 = bt.run_batch_backtest(
            SmaCross, data={"SYM1": sample_data}, periods_per_year=12.0
        )
        assert np.isclose(
            res_252["Sharpe Ratio"] / res_12["Sharpe Ratio"],
            np.sqrt(252.0 / 12.0),
            rtol=1e-9,
        )


# ---------------------------------------------------------------------------
# Hypothesis Property Tests
# ---------------------------------------------------------------------------


@pytest.mark.offline
@settings(max_examples=25, deadline=None)
@given(
    ledgers=st.lists(
        st.lists(
            st.floats(
                min_value=-1_000.0,
                max_value=1_000.0,
                allow_nan=False,
                allow_infinity=False,
            ).filter(lambda x: abs(x) > 1e-6),
            min_size=1,
            max_size=20,
        ),
        min_size=1,
        max_size=6,
    )
)
def test_property_pooled_profit_factor_conservation(ledgers):
    """Pooled Profit Factor must equal sum(GrossProfit_i) / |sum(GrossLoss_i)|."""
    individual = {}
    total_gp = 0.0
    total_gl = 0.0
    for idx, pnls in enumerate(ledgers):
        arr = np.asarray(pnls, dtype=float)
        gp = float(arr[arr > 0].sum())
        gl = float(abs(arr[arr < 0].sum()))
        total_gp += gp
        total_gl += gl
        wins = int((arr > 0).sum())
        individual[f"ASSET_{idx}"] = {
            "# Trades": len(pnls),
            "Win Rate [%]": (wins / len(pnls)) * 100.0,
            "_trades": pd.DataFrame({"PnL": arr}),
        }

    agg = aggregate_batch_statistics(individual)
    if total_gl > 0:
        expected = total_gp / total_gl
        assert np.isclose(agg["Profit Factor"], expected, rtol=1e-9, atol=1e-12)
    elif total_gp > 0:
        assert np.isinf(agg["Profit Factor"])
    else:
        assert np.isnan(agg["Profit Factor"])


@pytest.mark.offline
@settings(max_examples=15, deadline=None)
@given(df=ohlcv_series(min_bars=35, max_bars=60))
def test_property_run_single_backtest_caller_immutability(df):
    """Caller DataFrame must never be mutated across arbitrary OHLCV series."""
    df_naive = df.copy()
    df_naive.index = df_naive.index.tz_localize(None)
    snapshot = df_naive.copy(deep=True)

    with BatchBacktester(":memory:") as bt:
        bt.run_single_backtest(
            df=df_naive,
            strategy_class=SmaCross,
            cash=10_000.0,
            commission=0.0,
            spread=0.0,
            trade_on_close=False,
            finalize_trades=True,
        )

    pd.testing.assert_frame_equal(df_naive, snapshot, check_exact=True)


@pytest.mark.offline
def test_save_batch_results_rolls_back_all_on_serialisation_error_and_allows_retry():
    """
    A mid-loop serialisation error in save_batch_results must roll back earlier
    tickers in the same batch_run_name so retrying with the same name succeeds
    without UNIQUE(batch_run_name, ticker) failures.
    """
    import json

    with BatchBacktester(":memory:") as bt:
        bt.strategy_class = SmaCross
        bt._last_execution_metadata = {"cash": 10_000.0}
        bt.results = {
            "individual_results": {
                "AAPL": {"Return [%]": 12.0},
                "BAD_SER": {"Return [%]": 8.0},
            },
            "average_metrics": {},
        }

        real_dumps = json.dumps
        dump_calls = 0

        def flaky_dumps(*args, **kwargs):
            nonlocal dump_calls
            dump_calls += 1
            # AAPL consumes 2 json.dumps calls (metrics + metadata); fail on BAD_SER
            if dump_calls >= 3:
                raise TypeError("simulated serialisation failure")
            return real_dumps(*args, **kwargs)

        with (
            patch(
                "pyquantflow.backtesting.backtest_database.json.dumps",
                side_effect=flaky_dumps,
            ),
            pytest.raises(TypeError, match="simulated serialisation failure"),
        ):
            bt.save_batch_results(batch_run_name="atomic_retry_run")

        assert bt.results_db.load_results(batch_run_name="atomic_retry_run") == []

        saved_name = bt.save_batch_results(batch_run_name="atomic_retry_run")
        assert saved_name == "atomic_retry_run"
        rows = bt.results_db.load_results(batch_run_name="atomic_retry_run")
        assert [r["ticker"] for r in rows] == ["AAPL", "BAD_SER"]


@pytest.mark.offline
def test_save_batch_results_rolls_back_all_on_db_error_and_allows_retry():
    """
    A mid-loop sqlite3.OperationalError in save_batch_results must roll back
    earlier inserts in the transaction so a subsequent retry succeeds cleanly.
    """
    with BatchBacktester(":memory:") as bt:
        bt.strategy_class = SmaCross
        bt._last_execution_metadata = {"cash": 10_000.0}
        bt.results = {
            "individual_results": {
                "SYM_A": {"Return [%]": 5.0},
                "SYM_B": {"Return [%]": 7.0},
            },
            "average_metrics": {},
        }

        real_save_result = bt.results_db.save_result
        save_calls = 0

        def flaky_save_result(*args, **kwargs):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 2:
                raise sqlite3.OperationalError("simulated mid-batch DB error")
            return real_save_result(*args, **kwargs)

        with (
            patch.object(bt.results_db, "save_result", side_effect=flaky_save_result),
            pytest.raises(
                sqlite3.OperationalError, match="simulated mid-batch DB error"
            ),
        ):
            bt.save_batch_results(batch_run_name="db_err_retry_run")

        assert bt.results_db.load_results(batch_run_name="db_err_retry_run") == []

        saved_name = bt.save_batch_results(batch_run_name="db_err_retry_run")
        assert saved_name == "db_err_retry_run"
        rows = bt.results_db.load_results(batch_run_name="db_err_retry_run")
        assert [r["ticker"] for r in rows] == ["SYM_A", "SYM_B"]
