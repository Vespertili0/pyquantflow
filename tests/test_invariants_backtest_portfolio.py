"""
Domain Invariant Tests: Backtesting Execution Semantics & Portfolio Validation.

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import numpy as np
import pandas as pd
import pytest
from backtesting import Backtest
from hypothesis import given, settings
from hypothesis import strategies as st
from skfolio import RatioMeasure
from skfolio.metrics import make_scorer
from skfolio.model_selection import WalkForward
from skfolio.optimization import MeanRisk

from pyquantflow.backtesting.batchbacktest import BatchBacktester
from pyquantflow.portfolio.strategylab import StrategyLab
from pyquantflow.strategies.example_strategy import SmaCross

pytestmark = pytest.mark.offline


class TestPillar4BacktestingAndPortfolioInvariants:
    """
    Mathematical and operational invariants for pooled portfolio statistics,
    walk-forward parameter isolation, and clean position-closing semantics.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        t1=st.integers(min_value=1, max_value=3),
        t2=st.integers(min_value=50, max_value=100),
    )
    def test_invariant_batch_backtester_pooled_win_rate_simpsons_paradox(self, t1, t2):
        """
        Portfolio Non-Additivity Invariant: Pooled Win Rate across multi-asset batch runs
        must equal sum(Wins) / sum(Trades) to prevent Simpson's paradox.
        Unweighted arithmetic means of per-asset win rates severely distort portfolio metrics.
        """
        bb = BatchBacktester(":memory:")
        individual = {
            "SYM1": {"# Trades": t1, "Win Rate [%]": 100.0, "Return [%]": 5.0},
            "SYM2": {"# Trades": t2, "Win Rate [%]": 0.0, "Return [%]": -5.0},
        }
        averages = bb._calculate_averages(individual)
        true_pooled_win_rate = (t1 * 100.0 + t2 * 0.0) / (t1 + t2)

        assert abs(averages["Win Rate [%]"] - true_pooled_win_rate) < 1e-3, (
            f"Simpson's paradox: BatchBacktester computed unweighted arithmetic mean {averages['Win Rate [%]']}%, "
            f"expected pooled {true_pooled_win_rate:.2f}%"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_bars=st.sampled_from([70, 90]),
    )
    def test_phase2_invariant_walk_forward_hyperparameter_isolation(self, n_bars):
        """
        Walk-Forward Hyperparameter Isolation Invariant:
        Portfolio hyperparameter searches (StrategyLab) must not pass an estimator
        refitted on the entire dataset (refit=True over all t in [0, T]) into
        out-of-sample walk-forward or combinatorial evaluation routines. Estimators
        stored in best_estimators must not contain full-sample learned parameters.
        """
        dates = pd.date_range("2020-01-01", periods=n_bars, freq="B")
        rng = np.random.default_rng(42)
        returns = pd.DataFrame(
            {
                "A": rng.normal(0.001, 0.01, size=n_bars),
                "B": rng.normal(0.0005, 0.01, size=n_bars),
            },
            index=dates,
        )

        lab = StrategyLab(
            returns=returns,
            strategy_dict={
                "MR": {
                    "estimator": MeanRisk(),
                    "grid": {"risk_aversion": [1.0, 2.0]},
                }
            },
            cv=WalkForward(train_size=40, test_size=10),
        )
        lab.search_strategy_hyperparameters(
            scoring=make_scorer(RatioMeasure.ANNUALIZED_SHARPE_RATIO)
        )
        best_est = lab.best_estimators["MR"]

        assert not hasattr(best_est, "weights_"), (
            "Lookahead leak: StrategyLab refitted the best estimator on the entire dataset "
            "(refit=True across [0, T]), embedding full-sample learned parameters into best_estimators."
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_up=st.integers(min_value=30, max_value=45),
        n_down=st.integers(min_value=30, max_value=45),
    )
    def test_phase2_invariant_sma_cross_position_closing_semantics(self, n_up, n_down):
        """
        Position Closing vs. Order Reversal Semantics Invariant:
        Backtesting strategies (SmaCross) must distinguish between closing an existing
        long position (self.position.close()) and issuing an unhedged short order (self.sell()).
        Upon a bearish crossover, exposure must cleanly flatten rather than issuing an order
        that fails margin checks and traps open positions until backtest completion.
        """
        prices = (
            list(np.linspace(150.0, 100.0, 25))
            + list(np.linspace(100.0, 180.0, n_up))
            + list(np.linspace(180.0, 90.0, n_down))
        )
        total_bars = len(prices)
        dates = pd.date_range("2023-01-01", periods=total_bars, freq="1D")
        df = pd.DataFrame(
            {
                "Open": prices,
                "High": [p + 1.0 for p in prices],
                "Low": [p - 1.0 for p in prices],
                "Close": prices,
                "Volume": 1000,
            },
            index=dates,
        )

        bt = Backtest(df, SmaCross, cash=10000, finalize_trades=True)
        stats = bt.run()
        trades = stats._trades

        assert len(trades) > 0, "No trades were generated."
        first_exit = trades.iloc[0]["ExitBar"]
        assert first_exit < total_bars - 1, (
            f"Execution semantics flaw: SmaCross called self.sell() instead of self.position.close(), "
            f"causing order rejection due to insufficient margin and leaving the position open until "
            f"the final bar ({first_exit} == {total_bars - 1})."
        )
