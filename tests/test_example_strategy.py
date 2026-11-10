import unittest
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
from backtesting import Backtest
from hypothesis import given, settings

from pyquantflow.strategies.example_strategy import SmaCross
from tests.strategies import ohlcv_series


class TestSmaCross(unittest.TestCase):
    @patch("pyquantflow.strategies.example_strategy.crossover")
    @patch(
        "pyquantflow.strategies.example_strategy.SmaCross.position",
        new_callable=PropertyMock,
    )
    def test_next_buy_no_position(self, mock_position, mock_crossover):
        strategy = SmaCross.__new__(SmaCross)
        strategy.sma1 = MagicMock()
        strategy.sma2 = MagicMock()
        mock_position.return_value = False
        strategy.buy = MagicMock()
        strategy.sell = MagicMock()

        def side_effect(s1, s2):
            return s1 is strategy.sma1 and s2 is strategy.sma2

        mock_crossover.side_effect = side_effect

        strategy.next()

        strategy.buy.assert_called_once()
        strategy.sell.assert_not_called()

    @patch("pyquantflow.strategies.example_strategy.crossover")
    @patch(
        "pyquantflow.strategies.example_strategy.SmaCross.position",
        new_callable=PropertyMock,
    )
    def test_next_buy_with_position(self, mock_position, mock_crossover):
        strategy = SmaCross.__new__(SmaCross)
        strategy.sma1 = MagicMock()
        strategy.sma2 = MagicMock()
        mock_position.return_value = True
        strategy.buy = MagicMock()
        strategy.sell = MagicMock()

        def side_effect(s1, s2):
            return s1 is strategy.sma1 and s2 is strategy.sma2

        mock_crossover.side_effect = side_effect

        strategy.next()

        strategy.buy.assert_not_called()
        strategy.sell.assert_not_called()

    @patch("pyquantflow.strategies.example_strategy.crossover")
    @patch(
        "pyquantflow.strategies.example_strategy.SmaCross.position",
        new_callable=PropertyMock,
    )
    def test_next_sell_with_position(self, mock_position, mock_crossover):
        """
        Verify that on bearish crossover with an open position, SmaCross cleanly
        closes/flattens the position via self.position.close() rather than calling
        self.sell() (which issues an unhedged short order rejected on margin).
        """
        strategy = SmaCross.__new__(SmaCross)
        strategy.sma1 = MagicMock()
        strategy.sma2 = MagicMock()
        mock_pos = MagicMock()
        mock_position.return_value = mock_pos
        strategy.buy = MagicMock()
        strategy.sell = MagicMock()

        def side_effect(s1, s2):
            return s1 is strategy.sma2 and s2 is strategy.sma1

        mock_crossover.side_effect = side_effect

        strategy.next()

        mock_pos.close.assert_called_once()
        strategy.sell.assert_not_called()
        strategy.buy.assert_not_called()

    @patch("pyquantflow.strategies.example_strategy.crossover")
    @patch(
        "pyquantflow.strategies.example_strategy.SmaCross.position",
        new_callable=PropertyMock,
    )
    def test_next_sell_no_position(self, mock_position, mock_crossover):
        strategy = SmaCross.__new__(SmaCross)
        strategy.sma1 = MagicMock()
        strategy.sma2 = MagicMock()
        mock_position.return_value = False
        strategy.buy = MagicMock()
        strategy.sell = MagicMock()

        def side_effect(s1, s2):
            return s1 is strategy.sma2 and s2 is strategy.sma1

        mock_crossover.side_effect = side_effect

        strategy.next()

        strategy.sell.assert_not_called()
        strategy.buy.assert_not_called()

    @patch("pyquantflow.strategies.example_strategy.crossover")
    @patch(
        "pyquantflow.strategies.example_strategy.SmaCross.position",
        new_callable=PropertyMock,
    )
    def test_next_no_crossover(self, mock_position, mock_crossover):
        strategy = SmaCross.__new__(SmaCross)
        strategy.sma1 = MagicMock()
        strategy.sma2 = MagicMock()
        mock_position.return_value = False
        strategy.buy = MagicMock()
        strategy.sell = MagicMock()

        mock_crossover.return_value = False

        strategy.next()

        strategy.buy.assert_not_called()
        strategy.sell.assert_not_called()


class TestSmaCrossProperties(unittest.TestCase):
    """Property-based tests verifying SmaCross execution semantics across synthetic regimes."""

    @settings(max_examples=15, deadline=None)
    @given(df=ohlcv_series(min_bars=45, max_bars=90))
    def test_property_sma_cross_long_only_clean_execution(self, df):
        """
        Verify that SmaCross on arbitrary synthetic price series:
        1. Executes cleanly without unhandled margin errors or exceptions.
        2. Strictly maintains long-only trades (all trade sizes > 0).
        3. All generated trades respect temporal causality (ExitBar >= EntryBar).
        """
        bt = Backtest(df, SmaCross, cash=10000, finalize_trades=True)
        stats = bt.run()
        self.assertIsNotNone(stats)
        trades = stats._trades
        if len(trades) > 0:
            self.assertTrue(
                (trades["Size"] > 0).all(),
                "Execution semantics invariant: SmaCross opened short positions instead of flattening.",
            )
            self.assertTrue(
                (trades["ExitBar"] >= trades["EntryBar"]).all(),
                "Causal violation: ExitBar precedes EntryBar.",
            )
            self.assertTrue(np.isfinite(stats["Return [%]"]))


if __name__ == "__main__":
    unittest.main()
