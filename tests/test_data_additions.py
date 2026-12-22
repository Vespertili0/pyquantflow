"""Offline unit tests for data additions, indicators, and transformers (zero DB)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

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

pytestmark = pytest.mark.offline


class TestDataAdditions(unittest.TestCase):
    def setUp(self):
        self.ohlc_data = self.generate_synthetic_ohlc()

    def generate_synthetic_ohlc(self, n: int = 500, seed: int = 42) -> pd.DataFrame:
        """Generates deterministic synthetic OHLCV data in memory."""
        rng = np.random.default_rng(seed)
        dates = pd.date_range(start="2023-01-01", periods=n, freq="D", tz="UTC")

        returns = rng.normal(0.0, 0.01, n)
        price_path = 100.0 * np.cumprod(1.0 + returns)

        high = price_path * (1.0 + np.abs(rng.normal(0.0, 0.005, n)))
        low = price_path * (1.0 - np.abs(rng.normal(0.0, 0.005, n)))
        open_ = (high + low) / 2.0 + rng.normal(0.0, 0.002, n)

        high = np.maximum(high, np.maximum(open_, price_path))
        low = np.minimum(low, np.minimum(open_, price_path))
        volume = rng.integers(1000, 100000, n).astype(float)

        return pd.DataFrame(
            {
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": price_path,
                "Volume": volume,
            },
            index=dates,
        )

    def test_frac_diff_ffd(self):
        series = self.ohlc_data["Close"]
        result = frac_diff_ffd(series, d=0.4, thres=1e-4)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(series))
        self.assertTrue(result.iloc[0:5].isna().any())
        self.assertFalse(result.iloc[-10:].isna().all())

    def test_trend_scanning(self):
        series = self.ohlc_data["Close"]
        result = trend_scanning(series, windows=[10, 20, 30])

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("t_value", result.columns)
        self.assertIn("t1", result.columns)
        self.assertEqual(len(result), len(series))

        middle = len(series) // 2
        if not np.isnan(result["t_value"].iloc[middle]):
            self.assertIsInstance(result["t_value"].iloc[middle], float)

    def test_triple_barrier_labels(self):
        series = self.ohlc_data["Close"]
        volatility = series.rolling(20).std()

        sl_col = series * 0.99
        labels_fixed = triple_barrier_labels(
            series, sl_col=sl_col, tp_mult=1.0, horizon=10
        )
        self.assertIsInstance(labels_fixed, pd.DataFrame)
        self.assertIn("label", labels_fixed.columns)
        self.assertTrue(
            set(labels_fixed["label"].dropna().unique()).issubset({0, 1, 2})
        )

        sl_dyn = series * np.exp(-volatility.fillna(0.01))
        labels_dynamic = triple_barrier_labels(
            series, sl_col=sl_dyn, tp_mult=1.0, horizon=10
        )
        self.assertIsInstance(labels_dynamic, pd.DataFrame)
        self.assertIn("label", labels_dynamic.columns)
        self.assertTrue(
            set(labels_dynamic["label"].dropna().unique()).issubset({0, 1, 2})
        )

    def test_gsadf_values(self):
        series = np.log(self.ohlc_data["Close"])
        result = gsadf_values(series, model="linear", min_length=20, lags=1)

        self.assertIsInstance(result, pd.Series)
        self.assertLessEqual(len(result), len(series))
        self.assertFalse(np.isnan(result.iloc[-1]))

    def test_ichimoku(self):
        high = self.ohlc_data["High"]
        low = self.ohlc_data["Low"]
        close = self.ohlc_data["Close"]

        result = ICHIMOKU(high, low, close)
        self.assertEqual(len(result), 7)
        tenkan = result[0]
        self.assertEqual(len(tenkan), len(close))
        self.assertIsInstance(tenkan, np.ndarray)

    def test_pipe_indicator(self):
        df = self.ohlc_data.copy()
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
        series = self.ohlc_data["Close"]
        df = self.ohlc_data.copy()

        transformer = FractionalDiffTransformer(d=0.4)
        res = transformer.fit_transform(series)
        self.assertIsInstance(res, pd.Series)
        self.assertEqual(len(res), len(series))

        res_df = transformer.fit_transform(df[["Close"]])
        self.assertIsInstance(res_df, pd.DataFrame)
        self.assertEqual(res_df.shape, df[["Close"]].shape)

        ts_trans = TrendScanningTransformer(windows=[10])
        res_ts = ts_trans.fit(series).transform(series)
        self.assertIsInstance(res_ts, pd.DataFrame)
        self.assertIn("t_value", res_ts.columns)
        self.assertEqual(len(res_ts), len(series))

        res_ts_df = ts_trans.fit(df[["Open", "Close"]]).transform(df[["Open", "Close"]])
        self.assertIsInstance(res_ts_df, pd.DataFrame)
        self.assertEqual(len(res_ts_df), len(df))

        gsadf_trans = GSADFTransformer(min_length=20)
        res_gsadf = gsadf_trans.fit_transform(np.log(series))
        self.assertIsInstance(res_gsadf, pd.Series)
        self.assertEqual(len(res_gsadf), len(series))

        tb_trans = TripleBarrierLabeler(price_col="Close", vertical_barrier_steps=5)
        res_tb = tb_trans.fit(df).transform(df)
        self.assertIsInstance(res_tb, pd.DataFrame)
        self.assertEqual(len(res_tb), len(df))

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data(self, mock_download):
        mock_df = self.generate_synthetic_ohlc(n=100)
        mock_download.return_value = mock_df

        result = fetch_quarterly_data("AAPL", {2023: [1]}, period="quarterly")
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(mock_download.called)
        self.assertEqual(str(result.index.tz), "UTC")

    def test_fetch_quarterly_data_invalid_period(self):
        with self.assertRaises(ValueError):
            fetch_quarterly_data("AAPL", {2023: [1]}, period="monthly")

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_exception(self, mock_download):
        mock_download.side_effect = RuntimeError("Mocked download error")
        with self.assertWarns(RuntimeWarning):
            result = fetch_quarterly_data("AAPL", {2023: [1]}, period="quarterly")
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)
        self.assertEqual(result.attrs["failed_chunks"], [(2023, 1, "RuntimeError")])


if __name__ == "__main__":
    unittest.main()
