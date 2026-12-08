import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from pyquantflow.data.database import DatabaseManager
from pyquantflow.data.features.fractional_differentiation import frac_diff_ffd
from pyquantflow.data.features.indicator import ICHIMOKU
from pyquantflow.data.features.sadf import get_sadf_jax as gsadf_values
from pyquantflow.data.labels.trend_scanning import trend_scanning
from pyquantflow.data.labels.triple_barrier import (
    apply_triple_barrier as triple_barrier_labels,
)
from pyquantflow.data.quarterly_pull import fetch_quarterly_data
from pyquantflow.data.sk_transformers import (
    FractionalDiffTransformer,
    GSADFTransformer,
    TrendScanningTransformer,
    TripleBarrierLabeler,
)
from pyquantflow.data.utils import pipe_indicator


class TestDataAdditions(unittest.TestCase):
    def setUp(self):
        source_db_path = os.path.join(os.path.dirname(__file__), "stocks.db")
        self.ohlc_data = None

        if os.path.exists(source_db_path):
            try:
                db_manager = DatabaseManager(db_path=source_db_path)
                # Try FMG.AX first, then CBA.AX, else fallback
                for ticker in ["FMG.AX", "CBA.AX"]:
                    df = db_manager.get_data(ticker)
                    if not df.empty and len(df) >= 100:  # Need enough data for tests
                        self.ohlc_data = df
                        break
                db_manager.conn.close()
            except Exception:
                pass

        if self.ohlc_data is None:
            self.ohlc_data = self.generate_synthetic_ohlc()

    def generate_synthetic_ohlc(self, n=500, seed=42):
        """Generates synthetic OHLC data."""
        np.random.seed(seed)
        dates = pd.date_range(start="2023-01-01", periods=n, freq="D")

        # Random walk for Close prices
        returns = np.random.normal(0, 0.01, n)
        price_path = 100 * np.cumprod(1 + returns)

        # Synthesize OHLC based on Close
        high = price_path * (1 + np.abs(np.random.normal(0, 0.005, n)))
        low = price_path * (1 - np.abs(np.random.normal(0, 0.005, n)))
        open_ = (high + low) / 2 + np.random.normal(0, 0.002, n)

        # Ensure consistency
        high = np.maximum(high, np.maximum(open_, price_path))
        low = np.minimum(low, np.minimum(open_, price_path))

        volume = np.random.randint(1000, 100000, n)

        df = pd.DataFrame(
            {
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": price_path,
                "Volume": volume,
            },
            index=dates,
        )
        return df

    def test_frac_diff_ffd(self):
        """Test Fractional Differentiation."""
        series = self.ohlc_data["Close"]
        d = 0.4
        # Lower threshold or larger n to ensure we have valid values
        result = frac_diff_ffd(series, d=d, thres=1e-4)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(series))
        # Check that we have some NaNs at the beginning due to windowing
        self.assertTrue(result.iloc[0:5].isna().any())
        # Check that we have valid values later
        self.assertFalse(result.iloc[-10:].isna().all())

    def test_trend_scanning(self):
        """Test Trend Scanning."""
        series = self.ohlc_data["Close"]
        windows = [10, 20, 30]

        result = trend_scanning(series, windows=windows)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("t_value", result.columns)
        self.assertIn("t1", result.columns)
        self.assertEqual(len(result), len(series))

        # Actually checking middle values
        middle = len(series) // 2
        if not np.isnan(result["t_value"].iloc[middle]):
            self.assertIsInstance(result["t_value"].iloc[middle], float)

    def test_triple_barrier_labels(self):
        """Test Triple Barrier Method."""
        series = self.ohlc_data["Close"]
        volatility = series.rolling(20).std()

        sl_col = pd.Series(0.01, index=series.index)
        # Test with fixed barriers
        labels_fixed = triple_barrier_labels(
            series, sl_col=sl_col, tp_mult=1.0, horizon=10
        )
        self.assertIsInstance(labels_fixed, pd.DataFrame)
        self.assertIn("label", labels_fixed.columns)
        self.assertTrue(
            set(labels_fixed["label"].dropna().unique()).issubset({0, 1, 2})
        )

        # Test with dynamic barriers
        labels_dynamic = triple_barrier_labels(
            series, sl_col=volatility, tp_mult=1.0, horizon=10
        )
        self.assertIsInstance(labels_dynamic, pd.DataFrame)
        self.assertIn("label", labels_dynamic.columns)
        self.assertTrue(
            set(labels_dynamic["label"].dropna().unique()).issubset({0, 1, 2})
        )

    def test_gsadf_values(self):
        """Test GSADF."""
        # Use log prices as expected by GSADF
        series = np.log(self.ohlc_data["Close"])

        result = gsadf_values(series, model="linear", min_length=20, lags=1)

        self.assertIsInstance(result, pd.Series)
        # the result series starts at index min_length+lags+2 roughly, so len(result) < len(series)
        self.assertLessEqual(len(result), len(series))
        # In the JAX version, it filters starting from `min_length`. We shouldn't strictly assume iloc[0:15] are NaN if it's already filtered.
        # But we can assert the end is not NaN.
        # Later values should be valid
        self.assertFalse(np.isnan(result.iloc[-1]))

    def test_ichimoku(self):
        """Test Ichimoku Cloud function."""
        high = self.ohlc_data["High"]
        low = self.ohlc_data["Low"]
        close = self.ohlc_data["Close"]

        result = ICHIMOKU(high, low, close)

        self.assertEqual(len(result), 7)  # Returns tuple of 7 arrays
        tenkan, kijun, span_a, span_b, span_a_shift, span_b_shift, chikou = result

        self.assertEqual(len(tenkan), len(close))
        self.assertIsInstance(tenkan, np.ndarray)

    def test_pipe_indicator(self):
        """Test pipe_indicator wrapper."""
        df = self.ohlc_data.copy()

        # Test with Ichimoku
        # output_names needs to match the tuple return count of ICHIMOKU (7)
        output_names = [
            "tenkan",
            "kijun",
            "span_a",
            "span_b",
            "span_a_s",
            "span_b_s",
            "chikou",
        ]

        df_new = pipe_indicator(
            df,
            ICHIMOKU,
            input_map={"high": "High", "low": "Low", "close": "Close"},
            output_names=output_names,
        )

        for name in output_names:
            if name != "chikou":
                self.assertIn(name, df_new.columns)

    def test_sk_transformers(self):
        """Test sklearn transformers with exact length preservation and 2D DataFrame contracts."""
        series = self.ohlc_data["Close"]
        df = self.ohlc_data.copy()

        # Frac Diff: 1D Series preserves 1D, 2D DataFrame preserves 2D tabular dimensions
        transformer = FractionalDiffTransformer(d=0.4)
        res = transformer.fit_transform(series)
        self.assertIsInstance(res, pd.Series)
        self.assertEqual(len(res), len(series))

        res_df = transformer.fit_transform(df[["Close"]])  # single col DF
        self.assertIsInstance(res_df, pd.DataFrame)
        self.assertEqual(res_df.shape, df[["Close"]].shape)

        # Trend Scanning: preserves sample count len(out) == len(X)
        ts_trans = TrendScanningTransformer(windows=[10])
        res_ts = ts_trans.fit(series).transform(series)
        self.assertIsInstance(res_ts, pd.DataFrame)
        self.assertIn("t_value", res_ts.columns)
        self.assertEqual(len(res_ts), len(series))

        # Multi-column 2D contract
        res_ts_df = ts_trans.fit(df[["Open", "Close"]]).transform(df[["Open", "Close"]])
        self.assertIsInstance(res_ts_df, pd.DataFrame)
        self.assertEqual(len(res_ts_df), len(df))

        # GSADF: preserves sample count len(out) == len(X) via NaN padding
        gsadf_trans = GSADFTransformer(min_length=20)
        res_gsadf = gsadf_trans.fit_transform(np.log(series))
        self.assertIsInstance(res_gsadf, pd.Series)
        self.assertEqual(len(res_gsadf), len(series))

        # Triple Barrier
        tb_trans = TripleBarrierLabeler(price_col="Close", vertical_barrier_steps=5)
        res_tb = tb_trans.fit(df).transform(df)
        self.assertIsInstance(res_tb, pd.DataFrame)
        self.assertEqual(len(res_tb), len(df))

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data(self, mock_download):
        """Test fetch_quarterly_data with mocked yfinance."""
        # Setup mock return
        mock_df = self.generate_synthetic_ohlc(n=100)
        # yfinance download usually returns a DF with Timezone if auto_adjust=True, etc.
        # The code does data.index.tz_convert('UTC') so we need a timezone-aware index initially or handle it.
        # But wait, the code does `data.index = data.index.tz_convert(...)`.
        # If mock_df is tz-naive, tz_convert might fail if it thinks it's already naive, or work if it assumes UTC.
        # Actually in pandas, you usually need to localize first if it's naive, or convert if it's aware.
        # Let's make it tz-aware (UTC) to be safe, as yfinance usually returns UTC.
        mock_df.index = mock_df.index.tz_localize("UTC")

        mock_download.return_value = mock_df

        ticker = "AAPL"
        time_dict = {2023: [1]}

        result = fetch_quarterly_data(ticker, time_dict, period="quarterly")

        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(mock_download.called)
        # Check if tz conversion happened
        self.assertEqual(str(result.index.tz), "UTC")

    def test_fetch_quarterly_data_invalid_period(self):
        """Test fetch_quarterly_data raises ValueError on invalid period."""
        ticker = "AAPL"
        time_dict = {2023: [1]}
        with self.assertRaises(ValueError):
            fetch_quarterly_data(ticker, time_dict, period="monthly")

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_exception(self, mock_download):
        """Test fetch_quarterly_data handles yfinance exceptions correctly."""
        mock_download.side_effect = RuntimeError("Mocked download error")
        ticker = "AAPL"
        time_dict = {2023: [1]}
        # Should catch the exception, emit a RuntimeWarning, record failed_chunks, and return empty DataFrame
        with self.assertWarns(RuntimeWarning):
            result = fetch_quarterly_data(ticker, time_dict, period="quarterly")
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)
        self.assertEqual(result.attrs["failed_chunks"], [(2023, 1, "RuntimeError")])


if __name__ == "__main__":
    unittest.main()
