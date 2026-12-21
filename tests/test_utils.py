"""Offline unit and property tests for ``pyquantflow.data.utils``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from pyquantflow.data.utils import (
    align_and_ffill_multiasset,
    generate_ema_ribbon_names,
    pipe_indicator,
    restructure_map_2_multiasset_df,
    safe_stack,
)
from tests.oracles import oracle_e_mixed_tz_staggered_panel
from tests.strategies import mixed_tz_panel

pytestmark = pytest.mark.offline


class TestRestructureMapToMultiAsset:
    def test_restructure_map_empty(self):
        result = restructure_map_2_multiasset_df({})
        assert result.empty
        assert isinstance(result, pd.DataFrame)

    def test_restructure_map_basic_normalises_to_utc(self):
        dates = pd.date_range("2023-01-01", periods=2)
        df1 = pd.DataFrame({"price": [100.0, 105.0]}, index=dates)
        df1.index.name = "datetime"
        df2 = pd.DataFrame({"price": [200.0, 210.0]}, index=dates)
        df2.index.name = "datetime"

        result = restructure_map_2_multiasset_df({"AAPL": df1, "MSFT": df2})
        assert result.index.names == ["datetime", "ticker"]
        assert str(result.index.get_level_values("datetime").tz) == "UTC"
        assert len(result) == 4

        utc_dates = dates.tz_localize("UTC")
        assert result.loc[(utc_dates[0], "AAPL"), "price"] == pytest.approx(100.0)
        assert result.loc[(utc_dates[1], "MSFT"), "price"] == pytest.approx(210.0)

    def test_restructure_map_with_timezone_and_no_index_name(self):
        dates_utc = pd.date_range("2023-01-01", periods=2, tz="UTC")
        df1 = pd.DataFrame({"price": [100.0, 105.0]}, index=dates_utc)
        df1.index.name = None

        result = restructure_map_2_multiasset_df({"AAPL": df1})
        assert result.index.names == ["datetime", "ticker"]
        assert str(result.index.get_level_values("datetime").tz) == "UTC"

    def test_restructure_map_mixed_tz_oracle_e_normalises_canonically_to_utc(self):
        oracle = oracle_e_mixed_tz_staggered_panel()
        result = restructure_map_2_multiasset_df(oracle.data_map)

        assert result.index.names == ["datetime", "ticker"]
        dt_level = result.index.get_level_values("datetime")
        assert str(dt_level.tz) == "UTC"

        asx_expected = oracle.data_map["ASX_A"].index.tz_convert("UTC")
        nyse_expected = oracle.data_map["NYSE_B"].index.tz_convert("UTC")

        asx_actual = result.xs("ASX_A", level="ticker").index
        nyse_actual = result.xs("NYSE_B", level="ticker").index
        assert asx_actual.equals(asx_expected)
        assert nyse_actual.equals(nyse_expected)

    def test_restructure_map_custom_key_column_name(self):
        dates = pd.date_range("2023-01-01", periods=3, tz="UTC")
        df1 = pd.DataFrame({"Close": [10.0, 11.0, 12.0]}, index=dates)
        df2 = pd.DataFrame({"Close": [20.0, 21.0, 22.0]}, index=dates)

        result = restructure_map_2_multiasset_df(
            {"AAA": df1, "BBB": df2}, key_column_name="symbol"
        )
        assert result.index.names == ["datetime", "symbol"]
        assert len(result) == 6
        assert result.loc[(dates[1], "BBB"), "Close"] == pytest.approx(21.0)

    def test_restructure_map_preserves_warmup_and_interior_nans(self):
        dates = pd.date_range("2023-01-01", periods=4, tz="UTC")
        df1 = pd.DataFrame(
            {
                "Close": [100.0, 101.0, np.nan, 103.0],
                "ret": [np.nan, 0.01, np.nan, 0.02],
            },
            index=dates,
        )
        result = restructure_map_2_multiasset_df({"AAA": df1})
        assert len(result) == 4
        assert np.isnan(result.loc[(dates[0], "AAA"), "ret"])
        assert np.isnan(result.loc[(dates[2], "AAA"), "Close"])


class TestAlignAndFfillMultiAsset:
    def test_align_and_ffill_multiasset_basic(self):
        dates = pd.date_range("2023-01-01", periods=3)
        data = {
            "datetime": [dates[0], dates[0], dates[1], dates[2]],
            "ticker": ["AAPL", "MSFT", "MSFT", "AAPL"],
            "price": [150.0, 250.0, 255.0, 155.0],
        }
        df = pd.DataFrame(data).set_index(["datetime", "ticker"])

        aligned_df = align_and_ffill_multiasset(df)
        assert len(aligned_df) == 6
        assert aligned_df.loc[(dates[1], "AAPL"), "price"] == pytest.approx(150.0)
        assert aligned_df.loc[(dates[2], "MSFT"), "price"] == pytest.approx(255.0)

    def test_align_and_ffill_multiasset_drop_leading_nan(self):
        dates = pd.date_range("2023-01-01", periods=3)
        data = {
            "datetime": [dates[0], dates[1], dates[1], dates[2], dates[2]],
            "ticker": ["AAPL", "AAPL", "MSFT", "AAPL", "MSFT"],
            "price": [150.0, 152.0, 250.0, 155.0, 255.0],
        }
        df = pd.DataFrame(data).set_index(["datetime", "ticker"])

        aligned_df = align_and_ffill_multiasset(df)
        assert len(aligned_df) == 5
        assert (dates[0], "MSFT") not in aligned_df.index

    def test_align_and_ffill_multiasset_full_grid(self):
        dates = pd.date_range("2023-01-01", periods=2)
        tickers = ["AAPL", "MSFT"]
        full_index = pd.MultiIndex.from_product(
            [dates, tickers], names=["datetime", "ticker"]
        )
        df = pd.DataFrame({"price": [100, 200, 110, 210]}, index=full_index)

        aligned_df = align_and_ffill_multiasset(df)
        pd.testing.assert_frame_equal(df, aligned_df)

    def test_align_and_ffill_bounded_max_ffill_and_no_volume_ffill(self):
        dates = pd.date_range("2023-01-01", periods=12, freq="1D", tz="UTC")
        # AAA stops trading after day 2 (delisting/halt for 9 days); BBB trades all 12 days
        rows_aaa = pd.DataFrame(
            {
                "datetime": dates[:3],
                "ticker": "AAA",
                "Close": [100.0, 101.0, 102.0],
                "Volume": [5000.0, 6000.0, 7000.0],
            }
        )
        rows_bbb = pd.DataFrame(
            {
                "datetime": dates,
                "ticker": "BBB",
                "Close": 200.0 + np.arange(12, dtype=float),
                "Volume": np.full(12, 9000.0),
            }
        )
        panel = pd.concat([rows_aaa, rows_bbb], ignore_index=True).set_index(
            ["datetime", "ticker"]
        )

        aligned = align_and_ffill_multiasset(panel, max_ffill=2)
        aaa_sub = aligned.xs("AAA", level="ticker")

        # AAA observed on days 0..2, bounded ffill for at most 2 bars (days 3..4), dropped after day 4
        assert list(aaa_sub.index) == list(dates[:5])
        assert aaa_sub.loc[dates[3], "Close"] == pytest.approx(102.0)
        assert aaa_sub.loc[dates[4], "Close"] == pytest.approx(102.0)
        # Volume must NEVER be forward-filled on halted/gap bars
        assert aaa_sub.loc[dates[3], "Volume"] == pytest.approx(0.0)
        assert aaa_sub.loc[dates[4], "Volume"] == pytest.approx(0.0)
        assert (dates[5], "AAA") not in aligned.index

    @settings(max_examples=15, deadline=None)
    @given(tz_map=mixed_tz_panel(min_bars=25, max_bars=45))
    def test_hypothesis_mixed_tz_restructure_and_bounded_align(self, tz_map):
        panel = restructure_map_2_multiasset_df(tz_map)
        assert str(panel.index.get_level_values("datetime").tz) == "UTC"

        aligned = align_and_ffill_multiasset(panel, max_ffill=3)
        assert str(aligned.index.get_level_values("datetime").tz) == "UTC"

        for tk, raw_df in tz_map.items():
            first_utc = raw_df.index.min()
            if first_utc.tzinfo is None:
                first_utc = first_utc.tz_localize("UTC")
            else:
                first_utc = first_utc.tz_convert("UTC")
            tk_dates = aligned.xs(tk, level="ticker").index
            assert (tk_dates >= first_utc).all()

    def test_align_and_ffill_flattens_ohl_to_close_on_gap_filled_bars(self):
        dates = pd.date_range("2023-01-01", periods=3, freq="1D", tz="UTC")
        rows_aaa = pd.DataFrame(
            {
                "datetime": [dates[0], dates[2]],
                "ticker": "AAA",
                "Open": [98.0, 103.0],
                "High": [110.0, 108.0],
                "Low": [92.0, 101.0],
                "Close": [102.0, 105.0],
                "Volume": [5000.0, 6000.0],
            }
        )
        rows_bbb = pd.DataFrame(
            {
                "datetime": dates,
                "ticker": "BBB",
                "Open": [200.0, 201.0, 202.0],
                "High": [205.0, 206.0, 207.0],
                "Low": [195.0, 196.0, 197.0],
                "Close": [202.0, 203.0, 204.0],
                "Volume": [9000.0, 9100.0, 9200.0],
            }
        )
        panel = pd.concat([rows_aaa, rows_bbb], ignore_index=True).set_index(
            ["datetime", "ticker"]
        )

        aligned = align_and_ffill_multiasset(panel, max_ffill=2)
        gap_bar = aligned.loc[(dates[1], "AAA")]
        assert gap_bar["Close"] == pytest.approx(102.0)
        assert gap_bar["Open"] == pytest.approx(102.0)
        assert gap_bar["High"] == pytest.approx(102.0)
        assert gap_bar["Low"] == pytest.approx(102.0)
        assert gap_bar["Volume"] == pytest.approx(0.0)

        # Observed bars must retain their original OHLC values untouched
        assert aligned.loc[(dates[0], "AAA"), "High"] == pytest.approx(110.0)
        assert aligned.loc[(dates[2], "AAA"), "Low"] == pytest.approx(101.0)

        # Also verify flattening works without a Volume column and with lowercase OHLC
        panel_lower_no_vol = panel.drop(columns=["Volume"]).rename(columns=str.lower)
        aligned_lower = align_and_ffill_multiasset(panel_lower_no_vol, max_ffill=2)
        gap_lower = aligned_lower.loc[(dates[1], "AAA")]
        assert gap_lower["close"] == pytest.approx(102.0)
        assert gap_lower["open"] == pytest.approx(102.0)
        assert gap_lower["high"] == pytest.approx(102.0)
        assert gap_lower["low"] == pytest.approx(102.0)


class TestPipeIndicatorAndSafeStack:
    def test_generate_ema_ribbon_names(self):
        names = generate_ema_ribbon_names()
        assert len(names) == 24
        assert names[0] == "EMAR_RS_VOL"
        assert names[-1] == "EMAR_VELOCITY_9v10"

        custom = generate_ema_ribbon_names(prefix="CUSTOM", M=3)
        assert custom == [
            "CUSTOM_RS_VOL",
            "CUSTOM_MICRO_1v2",
            "CUSTOM_MICRO_2v3",
            "CUSTOM_MACRO",
            "CUSTOM_STD",
            "CUSTOM_SKEW",
            "CUSTOM_KURT",
            "CUSTOM_CONSENSUS_RANK",
            "CUSTOM_VELOCITY_1v2",
            "CUSTOM_VELOCITY_2v3",
        ]

    def test_pipe_indicator_strict_zip_rejects_length_mismatch(self):
        dates = pd.date_range("2023-01-01", periods=5, tz="UTC")
        df = pd.DataFrame({"Close": [10.0, 11.0, 12.0, 13.0, 14.0]}, index=dates)

        def two_outputs(s):
            return s.to_numpy() * 2.0, s.to_numpy() * 3.0

        with pytest.raises(ValueError):
            pipe_indicator(
                df,
                two_outputs,
                input_map=["Close"],
                output_names=["only_one"],
            )

    def test_pipe_indicator_rejects_rangeindex_series_misalignment(self):
        dates = pd.date_range("2023-01-01", periods=5, tz="UTC")
        df = pd.DataFrame({"Close": [10.0, 11.0, 12.0, 13.0, 14.0]}, index=dates)

        def returns_range_index_series(s):
            return pd.Series(s.to_numpy() * 2.0)  # RangeIndex!

        with pytest.raises(ValueError, match="index|RangeIndex|align"):
            pipe_indicator(
                df,
                returns_range_index_series,
                input_map=["Close"],
                output_names=["doubled"],
            )

    def test_safe_stack_future_stack_no_future_warning_and_retains_nans(self):
        dates = pd.date_range("2023-01-01", periods=3, tz="UTC")
        cols = pd.Index(["AAA", "BBB"], name="ticker")
        df = pd.DataFrame(
            [[np.nan, 2.0], [1.0, np.nan], [3.0, 4.0]],
            index=pd.Index(dates, name="datetime"),
            columns=cols,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stacked = safe_stack(df, level="ticker")

        future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
        assert future_warnings == []
        assert len(stacked) == 6
        assert np.isnan(stacked.loc[(dates[0], "AAA")])
        assert np.isnan(stacked.loc[(dates[1], "BBB")])

    def test_align_and_ffill_multiasset_reorders_swapped_levels(self):
        dates = pd.date_range("2023-01-01", periods=3, tz="UTC")
        swapped_idx = pd.MultiIndex.from_product(
            [["AAA", "BBB"], dates], names=["ticker", "datetime"]
        )
        df = pd.DataFrame(
            {
                "Close": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
                "Volume": [100.0, 110.0, 120.0, 200.0, 210.0, 220.0],
            },
            index=swapped_idx,
        )
        aligned = align_and_ffill_multiasset(df)
        assert not aligned.empty
        assert list(aligned.index.names) == ["datetime", "ticker"]
        assert len(aligned) == 6
        assert aligned.loc[(dates[1], "AAA"), "Close"] == 11.0
        assert aligned.loc[(dates[2], "BBB"), "Close"] == 22.0
