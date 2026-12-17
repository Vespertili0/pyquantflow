"""
Unit tests for quarterly data fetching, mixed-offset UTC normalisation,
yfinance compatibility fallbacks, and partial chunk failure surfacing.
"""

from __future__ import annotations

import unittest
import warnings
from datetime import timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest

from pyquantflow.data.quarterly_pull import fetch_quarterly_data

pytestmark = pytest.mark.offline


class TestQuarterlyPull(unittest.TestCase):
    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_success(self, mock_download):
        """Test successful fetch and concatenation of quarterly data."""
        dates1 = pd.date_range("2023-01-01", periods=2, freq="D", tz="America/New_York")
        df1 = pd.DataFrame({"Close": [10, 11]}, index=dates1)

        dates2 = pd.date_range("2023-04-01", periods=2, freq="D", tz="America/New_York")
        df2 = pd.DataFrame({"Close": [12, 13]}, index=dates2)

        mock_download.side_effect = [df1, df2]

        time_dict = {"2023": [1, 2]}
        result = fetch_quarterly_data("AAPL", time_dict)

        self.assertEqual(len(result), 4)
        self.assertEqual(mock_download.call_count, 2)
        self.assertEqual(str(result.index.tz), "UTC")
        self.assertEqual(list(result["Close"].values), [10, 11, 12, 13])
        self.assertEqual(result.attrs.get("failed_chunks"), [])

    def test_fetch_quarterly_data_invalid_period(self):
        """Test fetch raises ValueError on invalid period."""
        time_dict = {"2023": [1]}
        with self.assertRaises(ValueError):
            fetch_quarterly_data("AAPL", time_dict, period="yearly")

    def test_fetch_quarterly_data_invalid_quarter_raises_value_error(self):
        """Test fetch raises ValueError when an invalid quarter number is supplied."""
        with self.assertRaises(ValueError):
            fetch_quarterly_data("AAPL", {2023: [5]})

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_handles_download_error_and_warns(self, mock_download):
        """Transient download errors are logged, warned, and recorded in attrs."""
        mock_download.side_effect = OSError("Network timeout")

        time_dict = {"2023": [1]}

        with (
            self.assertLogs("pyquantflow.data.quarterly_pull", level="ERROR") as cm,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = fetch_quarterly_data("AAPL", time_dict)

        self.assertTrue(result.empty)
        self.assertIn("Failed to fetch data for 2023 Q1: OSError", cm.output[0])
        self.assertTrue(
            any(issubclass(w.category, RuntimeWarning) for w in caught),
            "Expected a RuntimeWarning surfacing the failed chunk.",
        )
        self.assertEqual(result.attrs.get("failed_chunks"), [(2023, 1, "OSError")])

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_continues_after_transient_error_and_surfaces_failure(
        self, mock_download
    ):
        """
        When Q1 raises a transient download error, Q2 must still be fetched,
        the returned DataFrame must contain Q2 data, and partial failure must
        be surfaced via RuntimeWarning and result.attrs['failed_chunks'].
        """
        dates_q2 = pd.date_range(
            "2023-04-01", periods=2, freq="D", tz="America/New_York"
        )
        df_q2 = pd.DataFrame({"Close": [20.0, 21.0]}, index=dates_q2)

        mock_download.side_effect = [RuntimeError("transient error"), df_q2]

        time_dict = {"2023": [1, 2]}

        with (
            self.assertLogs("pyquantflow.data.quarterly_pull", level="ERROR") as cm,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = fetch_quarterly_data("AAPL", time_dict)

        self.assertFalse(result.empty)
        self.assertEqual(len(result), 2)
        self.assertEqual(list(result["Close"].values), [20.0, 21.0])
        self.assertEqual(str(result.index.tz), "UTC")
        self.assertIn("Failed to fetch data for 2023 Q1: RuntimeError", cm.output[0])
        self.assertEqual(mock_download.call_count, 2)
        self.assertTrue(
            any(issubclass(w.category, RuntimeWarning) for w in caught),
            "Expected a RuntimeWarning surfacing partial chunk failure.",
        )
        self.assertEqual(result.attrs.get("failed_chunks"), [(2023, 1, "RuntimeError")])

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_does_not_swallow_programming_errors(
        self, mock_download
    ):
        """Unexpected programming errors (e.g. AttributeError) must propagate."""
        mock_download.side_effect = AttributeError("unexpected bug")
        with self.assertRaises(AttributeError):
            fetch_quarterly_data("AAPL", {2023: [1]})

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_multi_level_index_typeerror_fallback(
        self, mock_download
    ):
        """
        If yf.download raises TypeError for unsupported multi_level_index=False,
        fetch_quarterly_data must retry without multi_level_index and succeed.
        """
        dates = pd.date_range("2023-01-02", periods=2, freq="1h", tz="UTC")
        df_ok = pd.DataFrame({"Close": [100.0, 101.0]}, index=dates)

        def side_effect(*args, **kwargs):
            if "multi_level_index" in kwargs:
                raise TypeError(
                    "download() got an unexpected keyword argument 'multi_level_index'"
                )
            return df_ok

        mock_download.side_effect = side_effect

        result = fetch_quarterly_data("AAPL", {2023: [1]})

        self.assertEqual(len(result), 2)
        self.assertEqual(mock_download.call_count, 2)
        self.assertEqual(str(result.index.tz), "UTC")
        self.assertEqual(result.attrs.get("failed_chunks"), [])

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_mixed_offset_chunks_normalised_before_concat(
        self, mock_download
    ):
        """
        Chunks with distinct fixed UTC offsets (simulating DST transitions across
        quarters) must be normalised to UTC before pd.concat so the combined index
        remains a UTC DatetimeIndex rather than degrading to object dtype.
        """
        tz_aedt = timezone(timedelta(hours=11))
        tz_aest = timezone(timedelta(hours=10))

        idx_q1 = pd.DatetimeIndex([pd.Timestamp("2023-03-31 10:00:00", tz=tz_aedt)])
        idx_q2 = pd.DatetimeIndex([pd.Timestamp("2023-04-03 10:00:00", tz=tz_aest)])
        df_q1 = pd.DataFrame({"Close": [50.0]}, index=idx_q1)
        df_q2 = pd.DataFrame({"Close": [51.0]}, index=idx_q2)

        mock_download.side_effect = [df_q1, df_q2]

        result = fetch_quarterly_data("BHP.AX", {2023: [1, 2]})

        self.assertIsInstance(result.index, pd.DatetimeIndex)
        self.assertEqual(str(result.index.tz), "UTC")
        self.assertEqual(len(result), 2)
        self.assertEqual(list(result["Close"].values), [50.0, 51.0])
        self.assertEqual(result.index[0], pd.Timestamp("2023-03-30 23:00:00+00:00"))
        self.assertEqual(result.index[1], pd.Timestamp("2023-04-03 00:00:00+00:00"))

    @patch("pyquantflow.data.quarterly_pull.yf.download")
    def test_fetch_quarterly_data_clamps_straddling_first_quarter_and_skips_prior(
        self, mock_download
    ):
        """
        When min_start is supplied, quarters ending on or before min_start must
        be skipped and a straddling first quarter's start must be clamped.
        """
        dates_q4 = pd.date_range("2024-12-18", periods=2, freq="1h", tz="UTC")
        dates_q1 = pd.date_range("2025-01-02", periods=2, freq="1h", tz="UTC")
        mock_download.side_effect = [
            pd.DataFrame({"Close": [10.0, 11.0]}, index=dates_q4),
            pd.DataFrame({"Close": [12.0, 13.0]}, index=dates_q1),
        ]

        result = fetch_quarterly_data(
            "BHP.AX",
            {2024: [3, 4], 2025: [1]},
            min_start="2024-12-18",
        )

        self.assertEqual(mock_download.call_count, 2)
        self.assertEqual(mock_download.call_args_list[0].kwargs["start"], "2024-12-18")
        self.assertEqual(mock_download.call_args_list[0].kwargs["end"], "2025-01-01")
        self.assertEqual(mock_download.call_args_list[1].kwargs["start"], "2025-01-01")
        self.assertEqual(mock_download.call_args_list[1].kwargs["end"], "2025-04-01")
        self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
