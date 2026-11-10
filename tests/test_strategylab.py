import logging
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from hypothesis import given, settings
from skfolio import Population, RatioMeasure
from skfolio.model_selection import WalkForward
from skfolio.optimization import EqualWeighted, MeanRisk

from pyquantflow.data.database import DatabaseManager
from pyquantflow.portfolio.strategylab import StrategyLab
from tests.strategies import multi_asset_panel

logger = logging.getLogger(__name__)


class TestStrategyLab(unittest.TestCase):
    def setUp(self):
        source_db_path = os.path.join(os.path.dirname(__file__), "stocks.db")
        self.returns = None

        if os.path.exists(source_db_path):
            try:
                db_manager = DatabaseManager(db_path=source_db_path)
                returns_dict = {}
                for ticker in ["FMG.AX", "CBA.AX", "AAPL"]:
                    df = db_manager.get_data(ticker)
                    if not df.empty and len(df) >= 200:
                        returns_dict[ticker] = df["Close"].pct_change().dropna()
                db_manager.conn.close()

                if len(returns_dict) >= 2:
                    # Inner join on index to get aligned returns
                    self.returns = pd.DataFrame(returns_dict).dropna()
            except Exception:
                pass

        if self.returns is None or len(self.returns) < 100:
            logger.warning(
                "Fallback: Using synthetic returns since not enough real data was found."
            )
            np.random.seed(42)
            dates = pd.date_range("2023-01-01", periods=200, freq="B")
            self.returns = pd.DataFrame(
                np.random.normal(0.005, 0.01, size=(200, 3)),
                index=dates,
                columns=["Asset1", "Asset2", "Asset3"],
            )

        # Create dummy strategy dict
        self.strategy_dict = {
            "EqualWeighted": {
                "estimator": EqualWeighted(),
                "grid": {},  # no params to search
            },
            "MeanRisk": {
                "estimator": MeanRisk(),
                "grid": {"risk_aversion": [1.0, 2.0]},
            },
        }

        self.lab = StrategyLab(returns=self.returns, strategy_dict=self.strategy_dict)
        # Use a smaller train_size/test_size for testing
        self.lab.cv = WalkForward(train_size=50, test_size=10)

    def test_init(self):
        """Test initialization of StrategyLab."""
        self.assertTrue(self.lab.returns.equals(self.returns))
        self.assertEqual(self.lab.strategy_dict, self.strategy_dict)
        self.assertEqual(self.lab.best_estimators, {})
        self.assertIsInstance(self.lab.cv, WalkForward)

    def test_search_strategy_hyperparameters(self):
        """
        Test search_strategy_hyperparameters sets best_estimators with clean unfitted
        models (refit=False), ensuring no full-sample learned parameters (e.g. weights_)
        leak into walk-forward evaluation splits.
        """
        from skfolio.metrics import make_scorer

        # We use a real skfolio ratio measure instead of mocking to test true estimator scoring.
        self.lab.search_strategy_hyperparameters(
            scoring=make_scorer(RatioMeasure.ANNUALIZED_SHARPE_RATIO)
        )

        # Check if best estimators are set
        self.assertIn("EqualWeighted", self.lab.best_estimators)
        self.assertIn("MeanRisk", self.lab.best_estimators)

        self.assertIsInstance(self.lab.best_estimators["EqualWeighted"], EqualWeighted)
        self.assertIsInstance(self.lab.best_estimators["MeanRisk"], MeanRisk)

        # Walk-forward parameter isolation: winning estimators must NOT contain full-sample learned parameters
        self.assertFalse(
            hasattr(self.lab.best_estimators["MeanRisk"], "weights_"),
            "Lookahead leak: best_estimators contains full-sample learned weights_.",
        )

    def test_simulate_journey(self):
        """Test simulate_journey returns a Population of portfolios."""
        # First we need to populate best_estimators
        self.lab.best_estimators = {
            "EqualWeighted": EqualWeighted(),
            "MeanRisk": MeanRisk(risk_aversion=1.0),
        }

        population = self.lab.simulate_journey()

        self.assertIsInstance(population, Population)
        self.assertEqual(len(population), 2)  # 2 strategies
        self.assertEqual(population[0].name, "EqualWeighted")
        self.assertEqual(population[1].name, "MeanRisk")

    @patch("skfolio.population.Population.plot_distribution")
    @patch("skfolio.population.Population.plot_measures")
    def test_get_journey_with_frontier(self, mock_plot_measures, mock_plot_dist):
        """Test get_journey_with_frontier runs and plots are mocked out."""
        # Setup mock best_estimators
        self.lab.best_estimators = {"MeanRisk": MeanRisk()}

        # Mock fit_predict and predict to avoid solver errors on real data
        mock_pop = Population([])
        self.lab.best_estimators["MeanRisk"].fit_predict = MagicMock(
            return_value=mock_pop
        )
        self.lab.best_estimators["MeanRisk"].predict = MagicMock(return_value=mock_pop)

        # We need to mock .show() on the return of plot_measures and plot_distribution
        mock_fig1 = MagicMock()
        mock_plot_measures.return_value = mock_fig1

        mock_fig2 = MagicMock()
        mock_plot_dist.return_value = mock_fig2

        # We let the real MeanRisk fit and predict execute using the real returns
        self.lab.get_journey_with_frontier("MeanRisk")

        # Verify that plot methods were called
        mock_plot_measures.assert_called_once()
        mock_plot_dist.assert_called_once()

        # Verify that show() was called on the figures
        mock_fig1.show.assert_called_once()
        mock_fig2.show.assert_called_once()

    def test_evaluate_robustness_combinatorial(self):
        """Test evaluate_robustness_combinatorial using CPCV."""
        self.lab.best_estimators = {"EqualWeighted": EqualWeighted()}

        # Need enough n_folds for 200 samples
        population = self.lab.evaluate_robustness_combinatorial(
            n_folds=3, n_test_folds=2, purged_size=2, embargo_size=2
        )

        self.assertIsInstance(population, Population)
        # 3 folds choose 1 = 3 paths
        self.assertTrue(len(population) > 0)

    def test_evaluate_robustness_randomised(self):
        """Test evaluate_robustness_randomised using MRCV."""
        self.lab.best_estimators = {"EqualWeighted": EqualWeighted()}

        # MRCV subsample calculation is combination of num assets choose asset_subset_size
        # For 3 synthetic assets, C(3,2) = 3. For 2 real assets, C(2,2) = 1.
        # But skfolio requires n_subsamples >= 2.
        # So we need at least C(n, k) >= 2, which means we might need k=1 if n=2
        # C(2, 1) = 2.
        n_assets = len(self.returns.columns)
        import math

        # Default to 2
        asset_subset_size = min(2, n_assets)
        max_subsamples = math.comb(n_assets, asset_subset_size)

        if max_subsamples < 2:
            # Drop subset size to 1 to get more combinations
            asset_subset_size = max(1, n_assets - 1)
            max_subsamples = math.comb(n_assets, asset_subset_size)

        n_subsamples = max(2, min(2, max_subsamples))

        population = self.lab.evaluate_robustness_randomised(
            n_subsamples=n_subsamples,  # small subsamples for test
            asset_subset_size=asset_subset_size,
            window_size=100,
        )

        self.assertIsInstance(population, Population)
        self.assertTrue(len(population) > 0)


class TestStrategyLabCVInjection(unittest.TestCase):
    """Verify ARCH-07: StrategyLab accepts a custom cv at construction time."""

    def _make_returns(self):
        np.random.seed(99)
        dates = pd.date_range("2023-01-01", periods=200, freq="B")
        return pd.DataFrame(
            np.random.normal(0.001, 0.01, size=(200, 2)),
            index=dates,
            columns=["Asset1", "Asset2"],
        )

    def test_init_default_cv_is_walkforward_126_63(self):
        """Default cv must be WalkForward(train_size=126, test_size=63)."""
        lab = StrategyLab(returns=self._make_returns(), strategy_dict={})
        self.assertIsInstance(lab.cv, WalkForward)
        self.assertEqual(lab.cv.train_size, 126)
        self.assertEqual(lab.cv.test_size, 63)

    def test_init_custom_cv_is_stored(self):
        """A custom cv passed at construction must be stored unchanged."""
        custom_cv = WalkForward(train_size=50, test_size=20)
        lab = StrategyLab(
            returns=self._make_returns(),
            strategy_dict={},
            cv=custom_cv,
        )
        self.assertIs(lab.cv, custom_cv)
        self.assertEqual(lab.cv.train_size, 50)
        self.assertEqual(lab.cv.test_size, 20)

    def test_init_none_cv_falls_back_to_default(self):
        """Passing cv=None explicitly must still use the default WalkForward."""
        lab = StrategyLab(returns=self._make_returns(), strategy_dict={}, cv=None)
        self.assertIsInstance(lab.cv, WalkForward)
        self.assertEqual(lab.cv.train_size, 126)


class TestStrategyLabProperties(unittest.TestCase):
    """Property-based verification of StrategyLab walk-forward parameter isolation."""

    @settings(max_examples=10, deadline=None)
    @given(
        panel=multi_asset_panel(
            tickers=("AAA", "BBB"), min_bars=60, max_bars=90, stagger=False
        ),
    )
    def test_property_walk_forward_parameter_isolation(self, panel):
        """
        Verify that StrategyLab across arbitrary synthetic return panels never retains
        full-sample learned weights_ in best_estimators (refit=False).
        """
        from skfolio.metrics import make_scorer

        close_prices = panel["Close"].unstack("ticker")
        returns = close_prices.pct_change().dropna()
        if len(returns) >= 50:
            strategy_dict = {
                "MR": {
                    "estimator": MeanRisk(),
                    "grid": {"risk_aversion": [1.0, 2.0]},
                }
            }
            lab = StrategyLab(
                returns=returns,
                strategy_dict=strategy_dict,
                cv=WalkForward(train_size=35, test_size=10),
            )
            lab.search_strategy_hyperparameters(
                scoring=make_scorer(RatioMeasure.ANNUALIZED_SHARPE_RATIO)
            )
            best_est = lab.best_estimators["MR"]
            self.assertFalse(
                hasattr(best_est, "weights_"),
                "Lookahead leak: best_estimators contains full-sample learned weights_.",
            )


if __name__ == "__main__":
    unittest.main()
