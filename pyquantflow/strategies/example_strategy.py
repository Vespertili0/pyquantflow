"""Example simple moving-average crossover strategy for ``backtesting.py``."""

from backtesting import Strategy
from backtesting.lib import crossover
from backtesting.test import SMA


class SmaCross(Strategy):
    """
    Simple moving-average crossover strategy.

    Enters a long position when the fast SMA crosses above the slow SMA and
    closes the position when the slow SMA crosses back above the fast SMA.

    Attributes
    ----------
    n1 : int, default 10
        Window length for the fast simple moving average.
    n2 : int, default 20
        Window length for the slow simple moving average.
    """

    n1 = 10
    n2 = 20

    def init(self):
        """Register fast and slow SMA indicator series."""
        close = self.data.Close
        self.sma1 = self.I(SMA, close, self.n1)
        self.sma2 = self.I(SMA, close, self.n2)

    def next(self):
        """Evaluate crossover signals and execute entry or exit orders."""
        if crossover(self.sma1, self.sma2):
            if not self.position:
                self.buy()
        elif crossover(self.sma2, self.sma1) and self.position:
            self.position.close()
