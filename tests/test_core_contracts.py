"""
Wave 0 Core Contract Tests: pyquantflow.core (dataset, panel, defaults)
and offline synthetic Oracles A-F / Hypothesis strategies.

All tests execute strictly in memory with zero disk DB or network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from pyquantflow.core import (
    DEFAULT_DIAGNOSTIC_VOLATILITY_SPAN,
    DEFAULT_FFD_D_GRID,
    DEFAULT_FFD_SIGNIFICANCE_LEVEL,
    DEFAULT_FFD_THRES,
    DEFAULT_ROLLING_Z_WINDOW,
    DEFAULT_VOLATILITY_SPAN,
    RESERVED_METADATA_COLUMNS,
    LabelSchema,
    QuantDataset,
    TrainTestSplit,
    align_t1_to_X,
    apply_by_ticker,
    default_ffd_d_grid,
    normalise_utc_index,
    slice_purged_train,
)
from tests import oracles
from tests.strategies import (
    extreme_vol_ohlcv,
    interior_nan_ohlcv,
    mixed_tz_panel,
    non_unique_index_frame,
    quant_dataset_strategy,
)

pytestmark = pytest.mark.offline


# =====================================================================
# 1. Canonical Defaults (pyquantflow/core/defaults.py)
# =====================================================================
class TestCanonicalDefaults:
    def test_defaults_values_and_immutability(self):
        assert DEFAULT_FFD_THRES == pytest.approx(1e-4)
        assert DEFAULT_FFD_SIGNIFICANCE_LEVEL == pytest.approx(0.05)
        assert isinstance(DEFAULT_FFD_D_GRID, tuple)
        assert DEFAULT_FFD_D_GRID[0] == pytest.approx(0.0)
        assert DEFAULT_FFD_D_GRID[-1] == pytest.approx(1.0)
        assert DEFAULT_VOLATILITY_SPAN == 100
        assert DEFAULT_DIAGNOSTIC_VOLATILITY_SPAN == 20
        assert DEFAULT_ROLLING_Z_WINDOW == 20
        assert isinstance(RESERVED_METADATA_COLUMNS, frozenset)
        assert {"label", "t1", "tbl_return", "weight", "sample_weight"}.issubset(
            RESERVED_METADATA_COLUMNS
        )

    def test_default_ffd_d_grid_returns_fresh_copy(self):
        g1 = default_ffd_d_grid()
        g2 = default_ffd_d_grid()
        g1[0] = 999.0
        assert g2[0] == pytest.approx(0.0)


# =====================================================================
# 2. QuantDataset & TrainTestSplit Contract (pyquantflow/core/dataset.py)
# =====================================================================
class TestQuantDatasetContract:
    @staticmethod
    def _base_components(n: int = 10):
        dates = pd.date_range("2023-01-01", periods=n, freq="1D", tz="UTC")
        X = pd.DataFrame(
            {"f1": np.linspace(0.0, 1.0, n), "f2": np.linspace(1.0, 2.0, n)},
            index=dates,
        )
        y = pd.Series([0, 1] * (n // 2), index=dates, name="target")
        t1 = pd.Series(dates + pd.Timedelta(days=3), index=dates, name="t1")
        w = pd.Series(np.linspace(0.5, 1.5, n), index=dates, name="sample_weight")
        return X, y, t1, w

    def test_rejects_overlap_with_reserved_and_supplied_metadata(self):
        X, y, t1, w = self._base_components()

        for reserved in ("label", "t1", "tbl_return", "weight", "sample_weight"):
            X_bad = X.copy()
            X_bad[reserved] = 1.0
            with pytest.raises(ValueError, match="reserved|metadata"):
                QuantDataset(
                    X=X_bad,
                    y=y,
                    t1=t1,
                    sample_weight=w,
                    label_schema=LabelSchema.BINARY,
                )

        # Custom-named y column colliding with X.columns
        X_leak = X.copy()
        X_leak["custom_target"] = y.values
        y_named = y.rename("custom_target")
        with pytest.raises(ValueError, match="reserved|metadata"):
            QuantDataset(
                X=X_leak,
                y=y_named,
                t1=t1,
                sample_weight=w,
                label_schema="binary",
            )

    def test_enforces_index_alignment_across_all_fields(self):
        X, y, t1, w = self._base_components()
        shifted_idx = X.index + pd.Timedelta(days=1)

        with pytest.raises(ValueError, match="index"):
            QuantDataset(
                X=X,
                y=pd.Series(y.values, index=shifted_idx),
                t1=t1,
                sample_weight=w,
                label_schema="binary",
            )

        with pytest.raises(ValueError, match="index"):
            QuantDataset(
                X=X,
                y=y,
                t1=pd.Series(t1.values, index=shifted_idx),
                sample_weight=w,
                label_schema="binary",
            )

        with pytest.raises(ValueError, match="index"):
            QuantDataset(
                X=X,
                y=y,
                t1=t1,
                sample_weight=pd.Series(w.values, index=shifted_idx),
                label_schema="binary",
            )

    def test_atomic_iloc_slicing_and_immutability(self):
        X, y, t1, w = self._base_components(10)
        ds = QuantDataset(X=X, y=y, t1=t1, sample_weight=w, label_schema="binary")

        # Immutable frozen dataclass
        with pytest.raises(AttributeError):
            ds.X = X  # type: ignore[misc]

        # Array index slicing (e.g. CV fold indices)
        idx = np.array([1, 3, 5, 7])
        sub = ds.iloc[idx]
        assert len(sub) == 4
        assert sub.X.index.equals(X.index[idx])
        assert sub.y is not None and sub.y.index.equals(X.index[idx])
        assert sub.t1 is not None and sub.t1.index.equals(X.index[idx])
        assert sub.sample_weight is not None and sub.sample_weight.index.equals(
            X.index[idx]
        )
        assert sub.label_schema is LabelSchema.BINARY

        # Scalar integer slicing keeps 2D DataFrame & 1D Series
        single = ds.iloc[2]
        assert isinstance(single.X, pd.DataFrame)
        assert len(single) == 1
        assert single.X.index.equals(X.index[[2]])

        # Slice object
        sliced = ds.iloc[2:6]
        assert len(sliced) == 4
        assert sliced.X.index.equals(X.index[2:6])

    @pytest.mark.parametrize(
        ("schema", "valid_labels", "invalid_labels"),
        [
            ("binary", [0, 1, 0, 1], [-1, 0, 1, 0]),
            ("binary", [0, 0, 0, 0], [0, 1, 2, 1]),
            ("signed_ternary", [-1, 0, 1, -1], [0, 1, 2, 0]),
            ("ordinal_ternary", [0, 1, 2, 1], [-1, 0, 1, 2]),
        ],
    )
    def test_label_schema_validation(self, schema, valid_labels, invalid_labels):
        X, _, t1, w = self._base_components(4)
        y_ok = pd.Series(valid_labels, index=X.index)
        ds = QuantDataset(X=X, y=y_ok, t1=t1, sample_weight=w, label_schema=schema)
        assert ds.label_schema == LabelSchema(schema)

        y_bad = pd.Series(invalid_labels, index=X.index)
        with pytest.raises(ValueError, match="label|schema"):
            QuantDataset(X=X, y=y_bad, t1=t1, sample_weight=w, label_schema=schema)

    def test_requires_explicit_label_schema_when_y_present(self):
        X, y, t1, w = self._base_components(4)
        with pytest.raises(ValueError, match="label_schema"):
            QuantDataset(X=X, y=y, t1=t1, sample_weight=w, label_schema=None)

        with pytest.raises(ValueError):
            QuantDataset(X=X, y=y, t1=t1, sample_weight=w, label_schema="unknown")

    def test_rejects_non_integral_or_nan_labels(self):
        X, _, t1, w = self._base_components(4)
        with pytest.raises(ValueError):
            QuantDataset(
                X=X,
                y=pd.Series([0.0, 0.5, 1.0, 0.0], index=X.index),
                t1=t1,
                sample_weight=w,
                label_schema="binary",
            )
        with pytest.raises(ValueError):
            QuantDataset(
                X=X,
                y=pd.Series([0.0, np.nan, 1.0, 0.0], index=X.index),
                t1=t1,
                sample_weight=w,
                label_schema="binary",
            )

    def test_enforces_non_negative_finite_sample_weight(self):
        X, y, t1, _ = self._base_components(4)

        for bad_weights in (
            [-0.1, 1.0, 1.0, 1.0],
            [1.0, np.nan, 1.0, 1.0],
            [1.0, np.inf, 1.0, 1.0],
            [1.0, -np.inf, 1.0, 1.0],
        ):
            with pytest.raises(ValueError, match="sample_weight"):
                QuantDataset(
                    X=X,
                    y=y,
                    t1=t1,
                    sample_weight=pd.Series(bad_weights, index=X.index),
                    label_schema="binary",
                )

    def test_enforces_utc_normalised_t1_and_rejects_inverted_horizon(self):
        X, y, _, w = self._base_components(4)
        # Sydney-localised t1 -> normalised deterministically to UTC
        sydney_t1 = pd.Series(
            (X.index + pd.Timedelta(days=2)).tz_convert("Australia/Sydney"),
            index=X.index,
        )
        ds = QuantDataset(
            X=X, y=y, t1=sydney_t1, sample_weight=w, label_schema="binary"
        )
        assert ds.t1 is not None
        assert str(ds.t1.dt.tz) == "UTC"

        # Naive t1 -> normalised deterministically to UTC
        naive_t1 = pd.Series(
            (X.index + pd.Timedelta(days=2)).tz_localize(None),
            index=X.index,
        )
        ds_naive = QuantDataset(
            X=X, y=y, t1=naive_t1, sample_weight=w, label_schema="binary"
        )
        assert ds_naive.t1 is not None
        assert str(ds_naive.t1.dt.tz) == "UTC"

        # Numeric non-datetime t1 must fail fast (not convert to 1970 epoch ns)
        with pytest.raises((TypeError, ValueError)):
            QuantDataset(
                X=X,
                y=y,
                t1=pd.Series([1, 2, 3, 4], index=X.index),
                sample_weight=w,
                label_schema="binary",
            )

        # Inverted horizon t1 < t0 must fail fast
        inverted_t1 = pd.Series(X.index - pd.Timedelta(days=1), index=X.index)
        with pytest.raises(ValueError, match="t1"):
            QuantDataset(
                X=X, y=y, t1=inverted_t1, sample_weight=w, label_schema="binary"
            )

    def test_from_dataframe_factory(self):
        X, y, t1, w = self._base_components(6)
        df = X.copy()
        df["label"] = y
        df["t1"] = t1
        df["weight"] = w

        ds = QuantDataset.from_dataframe(
            df,
            feature_cols=["f1", "f2"],
            target_col="label",
            t1_col="t1",
            weight_col="weight",
            label_schema="binary",
        )
        assert ds.feature_names == ("f1", "f2")
        assert len(ds) == 6
        assert str(ds.t1.dt.tz) == "UTC"

    @settings(max_examples=20, deadline=None)
    @given(ds=quant_dataset_strategy())
    def test_hypothesis_quant_dataset_atomic_slicing(self, ds: QuantDataset):
        half = max(1, len(ds) // 2)
        sub = ds.iloc[:half]
        assert len(sub) == half
        assert sub.X.index.equals(ds.X.index[:half])
        if sub.t1 is not None:
            assert str(sub.t1.dt.tz) == "UTC"
        if sub.sample_weight is not None:
            assert np.all(np.isfinite(sub.sample_weight.values))
            assert np.all(sub.sample_weight.values >= 0.0)


class TestTrainTestSplitContract:
    def test_valid_purged_train_test_split(self):
        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(20, dtype=float)}, index=dates)
        y = pd.Series([0, 1] * 10, index=dates)
        t1 = pd.Series(dates + pd.Timedelta(days=2), index=dates)
        ds = QuantDataset(X=X, y=y, t1=t1, label_schema="binary")

        cutoff = pd.Timestamp("2023-01-12", tz="UTC")
        # Train rows whose t1 < cutoff: dates[0..8] have t1 <= Jan 11 < Jan 12
        train_ds = ds.iloc[:9]
        test_ds = ds.iloc[11:]

        split = TrainTestSplit(train=train_ds, test=test_ds, cutoff_date=cutoff)
        assert len(split.train) == 9
        assert len(split.test) == 9
        assert split.cutoff_date == cutoff

    def test_rejects_horizon_leakage_across_cutoff(self):
        dates = pd.date_range("2023-01-01", periods=20, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(20, dtype=float)}, index=dates)
        y = pd.Series([0, 1] * 10, index=dates)
        t1 = pd.Series(dates + pd.Timedelta(days=5), index=dates)
        ds = QuantDataset(X=X, y=y, t1=t1, label_schema="binary")

        cutoff = pd.Timestamp("2023-01-12", tz="UTC")
        # dates[9] = Jan 10, t1 = Jan 15 >= Jan 12 -> LEAK!
        with pytest.raises(ValueError, match="t1|cutoff|leak"):
            TrainTestSplit(train=ds.iloc[:10], test=ds.iloc[11:], cutoff_date=cutoff)

    def test_rejects_overlapping_indices_and_empty_train(self):
        dates = pd.date_range("2023-01-01", periods=10, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(10, dtype=float)}, index=dates)
        y = pd.Series([0, 1] * 5, index=dates)
        ds = QuantDataset(X=X, y=y, label_schema="binary")

        with pytest.raises(ValueError, match="overlap"):
            TrainTestSplit(train=ds.iloc[:6], test=ds.iloc[5:])

        with pytest.raises(ValueError, match="empty"):
            TrainTestSplit(train=ds.iloc[:0], test=ds.iloc[5:])


# =====================================================================
# 3. Shared Panel Primitives (pyquantflow/core/panel.py)
# =====================================================================
class TestPanelPrimitives:
    def test_normalise_utc_index_handles_naive_aware_mixed_dst_and_multiindex(self):
        # 1. tz-naive DatetimeIndex
        naive = pd.date_range("2023-01-01", periods=5, freq="1D")
        res_naive = normalise_utc_index(naive)
        assert isinstance(res_naive, pd.DatetimeIndex)
        assert str(res_naive.tz) == "UTC"
        assert res_naive[0] == pd.Timestamp("2023-01-01", tz="UTC")

        # 2. tz-aware DatetimeIndex (Sydney)
        sydney = pd.date_range(
            "2023-01-01", periods=5, freq="1D", tz="Australia/Sydney"
        )
        res_sydney = normalise_utc_index(sydney)
        assert str(res_sydney.tz) == "UTC"
        assert res_sydney[0] == sydney[0].tz_convert("UTC")

        # 3. Mixed-offset DST object array (strings and Timestamps across DST)
        mixed_obj = pd.Index(
            [
                "2023-01-01T11:00:00+11:00",
                "2023-07-01T10:00:00+10:00",
                pd.Timestamp("2023-03-15 09:30:00", tz="America/New_York"),
            ],
            dtype=object,
            name="datetime",
        )
        res_mixed = normalise_utc_index(mixed_obj)
        assert isinstance(res_mixed, pd.DatetimeIndex)
        assert str(res_mixed.tz) == "UTC"
        assert res_mixed.name == "datetime"
        assert res_mixed[0] == pd.Timestamp("2023-01-01T00:00:00Z")
        assert res_mixed[1] == pd.Timestamp("2023-07-01T00:00:00Z")
        assert res_mixed[2] == pd.Timestamp("2023-03-15T13:30:00Z")

        # 4. MultiIndex(['datetime', 'ticker'])
        midx = pd.MultiIndex.from_arrays(
            [mixed_obj, ["AAA", "AAA", "BBB"]],
            names=["datetime", "ticker"],
        )
        res_midx = normalise_utc_index(midx)
        assert isinstance(res_midx, pd.MultiIndex)
        assert res_midx.names == ["datetime", "ticker"]
        dt_level = res_midx.get_level_values("datetime")
        assert isinstance(dt_level, pd.DatetimeIndex)
        assert str(dt_level.tz) == "UTC"
        assert dt_level[0] == pd.Timestamp("2023-01-01T00:00:00Z")

    def test_apply_by_ticker_chronological_and_zero_cross_ticker_bleed(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        # Deliberately shuffle rows across tickers and time
        rows = [
            (dates[2], "AAA", 102.0),
            (dates[0], "BBB", 500.0),
            (dates[0], "AAA", 100.0),
            (dates[1], "BBB", 510.0),
            (dates[1], "AAA", 101.0),
            (dates[2], "BBB", 520.0),
        ]
        midx = pd.MultiIndex.from_tuples(
            [(r[0], r[1]) for r in rows], names=["datetime", "ticker"]
        )
        df = pd.DataFrame({"Close": [r[2] for r in rows]}, index=midx)

        seen_orders: list[bool] = []

        def diff_per_ticker(sub: pd.DataFrame) -> pd.DataFrame:
            seen_orders.append(bool(sub.index.is_monotonic_increasing))
            return sub.diff()

        out = apply_by_ticker(df, diff_per_ticker)
        assert all(seen_orders), (
            "apply_by_ticker did not sort chronologically per ticker"
        )
        # First bar of each ticker must be NaN (zero bleed from previous ticker!)
        assert np.isnan(out.loc[(dates[0], "AAA"), "Close"])
        assert np.isnan(out.loc[(dates[0], "BBB"), "Close"])
        assert out.loc[(dates[1], "AAA"), "Close"] == pytest.approx(1.0)
        assert out.loc[(dates[1], "BBB"), "Close"] == pytest.approx(10.0)

    def test_apply_by_ticker_raises_explicitly_never_falls_back_to_1d(self):
        dates = pd.date_range("2023-01-01", periods=4, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        df = pd.DataFrame({"Close": np.arange(len(midx), dtype=float)}, index=midx)

        def exploding_func(sub):
            raise RuntimeError("intentional ticker failure")

        with pytest.raises(RuntimeError, match="intentional ticker failure"):
            apply_by_ticker(df, exploding_func)

        # Missing ticker level in MultiIndex must raise ValueError
        bad_midx = pd.MultiIndex.from_product(
            [dates, [0, 1]], names=["datetime", "group"]
        )
        bad_df = pd.DataFrame(
            {"Close": np.arange(len(bad_midx), dtype=float)}, index=bad_midx
        )
        with pytest.raises(ValueError, match="ticker"):
            apply_by_ticker(bad_df, lambda s: s)

    def test_slice_purged_train_purges_dt_t1_and_na_t1_and_rejects_invalid_inputs(self):
        dates = pd.date_range("2023-01-01", periods=15, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        dt_vals = midx.get_level_values("datetime")
        t1_vals = pd.Series(dt_vals + pd.Timedelta(days=4), index=midx)
        # Inject an unresolved NaT in the training region
        t1_vals.iloc[0] = pd.NaT

        df = pd.DataFrame(
            {"Close": np.arange(len(midx), dtype=float), "t1": t1_vals},
            index=midx,
        )

        cutoff = "2023-01-10"
        cutoff_ts = pd.Timestamp(cutoff, tz="UTC")
        train, test = slice_purged_train(df, cutoff_date=cutoff, t1_col="t1")

        # All train dt < cutoff, all train t1 notna and < cutoff
        train_dts = train.index.get_level_values("datetime")
        assert (train_dts < cutoff_ts).all()
        assert train["t1"].notna().all()
        assert (pd.to_datetime(train["t1"], utc=True) < cutoff_ts).all()
        # NaT row (iloc[0]) was purged under default na_t1_policy="drop"
        assert (dates[0], "AAA") not in train.index
        # All test dt >= cutoff
        assert (test.index.get_level_values("datetime") >= cutoff_ts).all()

        # na_t1_policy="raise" fails fast on NaT t1
        with pytest.raises(ValueError, match="NaT|missing"):
            slice_purged_train(
                df, cutoff_date=cutoff, t1_col="t1", na_t1_policy="raise"
            )

        # Empty training split raises ValueError (cutoff before first date)
        with pytest.raises(ValueError, match="empty"):
            slice_purged_train(df, cutoff_date="2022-12-01", t1_col="t1")

        # Missing "datetime" level raises ValueError (never returns (df, df))
        no_dt_df = pd.DataFrame({"Close": [1.0, 2.0], "t1": [dates[1], dates[2]]})
        with pytest.raises(ValueError, match="datetime"):
            slice_purged_train(no_dt_df, cutoff_date=cutoff, t1_col="t1")

        bad_midx = pd.MultiIndex.from_tuples(
            [(0, "AAA"), (1, "BBB")], names=["bar", "ticker"]
        )
        with pytest.raises(ValueError, match="datetime"):
            slice_purged_train(
                pd.DataFrame(
                    {"Close": [1.0, 2.0], "t1": [dates[1], dates[2]]}, index=bad_midx
                ),
                cutoff_date=cutoff,
                t1_col="t1",
            )

    def test_align_t1_to_X_fails_fast_on_non_unique_or_ambiguous_indices(self):
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(6, dtype=float)}, index=dates)
        t1 = pd.Series(dates + pd.Timedelta(days=2), index=dates)

        aligned = align_t1_to_X(X, t1)
        assert aligned.index.equals(X.index)
        assert str(aligned.dt.tz) == "UTC"

        # MultiIndex X with single-level DatetimeIndex t1 broadcasts cleanly
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        X_panel = pd.DataFrame({"f1": np.arange(len(midx), dtype=float)}, index=midx)
        aligned_panel = align_t1_to_X(X_panel, t1, datetime_level="datetime")
        assert aligned_panel.index.equals(X_panel.index)
        assert aligned_panel.notna().all()

        # Non-unique X index must fail fast (NOT positional iloc[:len(X)])
        dup_dates = pd.DatetimeIndex([dates[0], dates[0], dates[1], dates[2]], tz="UTC")
        X_dup = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]}, index=dup_dates)
        with pytest.raises(ValueError, match="unique"):
            align_t1_to_X(X_dup, t1)

        # Non-unique t1 index must fail fast
        t1_dup = pd.Series(
            [dates[1], dates[2], dates[3], dates[4]],
            index=dup_dates,
        )
        with pytest.raises(ValueError, match="unique"):
            align_t1_to_X(X, t1_dup)

        # MultiIndex t1 with single-level X is ambiguous -> fail fast
        t1_multi = pd.Series(
            midx.get_level_values("datetime") + pd.Timedelta(days=2), index=midx
        )
        with pytest.raises(ValueError, match="MultiIndex|ambiguous"):
            align_t1_to_X(X, t1_multi)

    @settings(max_examples=15, deadline=None)
    @given(df_dup=non_unique_index_frame())
    def test_hypothesis_align_t1_rejects_all_non_unique_frames(self, df_dup):
        dates = pd.date_range("2023-01-01", periods=len(df_dup), freq="1D", tz="UTC")
        t1 = pd.Series(dates + pd.Timedelta(days=1), index=dates)
        with pytest.raises(ValueError, match="unique"):
            align_t1_to_X(df_dup, t1)

    @settings(max_examples=15, deadline=None)
    @given(tz_map=mixed_tz_panel())
    def test_hypothesis_normalise_utc_index_on_mixed_tz_panels(self, tz_map):
        for df in tz_map.values():
            norm = normalise_utc_index(df.index)
            assert isinstance(norm, pd.DatetimeIndex)
            assert str(norm.tz) == "UTC"
            assert len(norm) == len(df)


# =====================================================================
# 4. Offline Synthetic Oracles A–F & Expanded Hypothesis Strategies
# =====================================================================
class TestSyntheticOraclesAndStrategies:
    def test_oracle_a_fixtures(self):
        wick = oracles.oracle_a_intrabar_sl_wick_recovery()
        assert len(wick.ohlcv) == 6
        assert wick.ohlcv["Close"].iloc[0] == 100.0
        assert wick.sl_series.iloc[0] == 95.0
        assert wick.ohlcv["Low"].iloc[1] == 94.0
        assert wick.ohlcv["Close"].iloc[1] == 102.0
        assert wick.expected_label == 0
        assert wick.expected_t1 == wick.ohlcv.index[1]
        assert wick.expected_barrier_return == pytest.approx(-0.05)

        high_vol = oracles.oracle_a_extreme_high_vol_negative_sl()
        vol = high_vol.ohlcv["Close"].pct_change().ewm(span=high_vol.vol_span).std()
        naive_sl = high_vol.ohlcv["Close"] * (1.0 - vol * high_vol.sl_mult)
        assert (naive_sl <= 0.0).any(), (
            "Extreme-vol oracle must trigger negative naive SL"
        )

    def test_oracle_b_fixtures(self):
        flat = oracles.oracle_b_zero_vol_flatline()
        assert len(flat) == 50
        assert flat["Close"].nunique() == 1

        cusum = oracles.oracle_b_step_shock_cusum()
        assert list(cusum.returns.values) == [0.02, 0.03, -0.06, 0.01, 0.04]
        assert cusum.threshold == pytest.approx(0.04)
        assert cusum.expected_bitmask == [False, True, True, False, True]
        assert len(cusum.expected_events) == 3

        grid = oracles.oracle_b_half_open_concurrency_grid()
        assert len(grid.bar_index) == 6
        np.testing.assert_allclose(grid.expected_uniqueness, [1.0, 0.75, 0.50])
        assert grid.expected_concurrency == [0, 1, 1, 1, 2, 0]

    def test_oracle_c_fixtures(self):
        ramp = oracles.oracle_c_linear_ramp()
        np.testing.assert_allclose(ramp.values, 100.0 + 0.5 * np.arange(len(ramp)))

        ffd = oracles.oracle_c_binomial_ffd_identity()
        assert ffd.weights[0] == pytest.approx(1.0)
        assert ffd.weights[1] == pytest.approx(-ffd.d)
        assert len(ffd.expected_ffd) == len(ffd.series)

        bounce = oracles.oracle_c_bid_ask_bounce()
        assert list(bounce["Close"].iloc[:4]) == [100.0, 101.0, 100.0, 101.0]

        inverted = oracles.oracle_c_high_below_low()
        assert (inverted["High"] < inverted["Low"]).any()

        nans = oracles.oracle_c_interior_nans()
        assert nans["Close"].isna().any()
        assert nans["Close"].notna().iloc[0] and nans["Close"].notna().iloc[-1]

        short_200 = oracles.oracle_c_short_t200_series()
        assert len(short_200) == 200

    def test_oracle_d_fixtures(self):
        bundle = oracles.oracle_d_two_ticker_label_schemas()
        assert set(bundle.binary.X.index.get_level_values("ticker").unique()) == {
            "AAA",
            "BBB",
        }
        # Exact 5-day horizon
        dt_lvl = bundle.binary.X.index.get_level_values("datetime")
        assert (bundle.binary.t1.values == (dt_lvl + pd.Timedelta(days=5)).values).all()
        assert set(bundle.binary.y.unique()) == {0, 1}
        assert set(bundle.signed_ternary.y.unique()) == {-1, 0, 1}
        assert set(bundle.ordinal_ternary.y.unique()) == {0, 1, 2}
        assert set(bundle.single_class_zero.y.unique()) == {0}

    def test_oracle_e_fixtures(self):
        mixed = oracles.oracle_e_mixed_tz_staggered_panel()
        assert set(mixed.data_map.keys()) == {"ASX_A", "NYSE_B"}
        assert str(mixed.data_map["ASX_A"].index.tz) == "Australia/Sydney"
        assert str(mixed.data_map["NYSE_B"].index.tz) == "America/New_York"
        delta_days = (
            mixed.data_map["NYSE_B"].index[0].tz_convert("UTC")
            - mixed.data_map["ASX_A"].index[0].tz_convert("UTC")
        ).days
        assert 29 <= delta_days <= 31

        pf = oracles.oracle_e_simpsons_paradox_profit_factor()
        assert pf.naive_mean_profit_factor > 1.0
        assert pf.expected_pooled_profit_factor < 1.0
        assert pf.expected_pooled_profit_factor == pytest.approx(110.0 / 901.0)

    def test_oracle_f_fixture(self):
        split_seam = oracles.oracle_f_corporate_action_split_seam()
        assert list(split_seam.pre_split["Close"].values) == [200.0, 202.0, 204.0]
        assert list(split_seam.post_split_overlap["Close"].values) == [102.0, 103.0]
        assert list(split_seam.expected_adjusted["Close"].values) == [
            100.0,
            101.0,
            102.0,
            103.0,
        ]
        assert split_seam.split_ratio == pytest.approx(2.0)

    @settings(max_examples=10, deadline=None)
    @given(df_nan=interior_nan_ohlcv(), df_vol=extreme_vol_ohlcv())
    def test_hypothesis_expanded_strategies_in_memory(self, df_nan, df_vol):
        assert df_nan["Close"].isna().any()
        assert df_nan["Close"].notna().iloc[0] and df_nan["Close"].notna().iloc[-1]
        assert len(df_vol) >= 20
        assert (df_vol["Close"] > 0).all()


# =====================================================================
# 5. Review Remediation Regression Contracts
# =====================================================================
class TestCoreReviewRegressions:
    def test_quant_dataset_loc_single_row_preserves_index_names_and_dtypes(self):
        dates = pd.date_range("2023-01-01", periods=3, freq="1D", tz="UTC")
        midx = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"]], names=["datetime", "ticker"]
        )
        X = pd.DataFrame(
            {
                "int_col": np.arange(len(midx), dtype=np.int64),
                "float_col": np.linspace(0.5, 3.0, len(midx), dtype=np.float64),
            },
            index=midx,
        )
        y = pd.Series([0, 1] * 3, index=midx, name="target")
        t1 = pd.Series(
            midx.get_level_values("datetime") + pd.Timedelta(days=1),
            index=midx,
            name="t1",
        )
        w = pd.Series(np.ones(len(midx)), index=midx, name="sample_weight")
        ds = QuantDataset(X=X, y=y, t1=t1, sample_weight=w, label_schema="binary")

        # MultiIndex single-row loc selection
        sub = ds.loc[(dates[0], "AAA")]
        assert len(sub) == 1
        assert sub.X.index.names == ["datetime", "ticker"]
        assert sub.X["int_col"].dtype == np.int64
        assert sub.X["float_col"].dtype == np.float64
        # Remains compatible with downstream panel primitives
        train_df, _ = slice_purged_train(
            sub.X.assign(t1=sub.t1), cutoff_date=dates[2], t1_col="t1"
        )
        assert len(train_df) == 1

        # Named single-level DatetimeIndex single-row loc selection
        named_dates = pd.date_range(
            "2023-01-01", periods=3, freq="1D", tz="UTC", name="datetime"
        )
        X_flat = pd.DataFrame(
            {
                "int_col": np.array([1, 2, 3], dtype=np.int64),
                "float_col": [1.5, 2.5, 3.5],
            },
            index=named_dates,
        )
        ds_flat = QuantDataset(
            X=X_flat,
            y=pd.Series([0, 1, 0], index=named_dates),
            t1=pd.Series(named_dates + pd.Timedelta(days=1), index=named_dates),
            label_schema="binary",
        )
        sub_flat = ds_flat.loc[named_dates[0]]
        assert sub_flat.X.index.name == "datetime"
        assert sub_flat.X["int_col"].dtype == np.int64
        assert sub_flat.X["float_col"].dtype == np.float64

    def test_quant_dataset_rejects_non_series_metadata_with_type_error(self):
        dates = pd.date_range("2023-01-01", periods=3, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=dates)
        y_ok = pd.Series([0, 1, 0], index=dates)

        with pytest.raises(TypeError, match="y must be a pd.Series"):
            QuantDataset(X=X, y=[0, 1, 0], label_schema="binary")  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="t1 must be a pd.Series"):
            QuantDataset(X=X, y=y_ok, t1=list(dates), label_schema="binary")  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="sample_weight must be a pd.Series"):
            QuantDataset(
                X=X,
                y=y_ok,
                sample_weight=np.array([1.0, 1.0, 1.0]),  # type: ignore[arg-type]
                label_schema="binary",
            )

    def test_train_test_split_rejects_nat_cutoff_date(self):
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        X = pd.DataFrame({"f1": np.arange(6, dtype=float)}, index=dates)
        y = pd.Series([0, 1] * 3, index=dates)
        t1 = pd.Series(dates + pd.Timedelta(days=1), index=dates)
        ds = QuantDataset(X=X, y=y, t1=t1, label_schema="binary")

        for bad_cutoff in (pd.NaT, "NaT"):
            with pytest.raises(ValueError, match="NaT"):
                TrainTestSplit(
                    train=ds.iloc[3:], test=ds.iloc[:3], cutoff_date=bad_cutoff
                )

    def test_train_test_split_rejects_mixed_tz_overlap_when_cutoff_none(self):
        d_naive = pd.date_range("2023-01-01", periods=3, freq="1D")
        d_utc = pd.date_range("2023-01-01", periods=3, freq="1D", tz="UTC")
        ds_naive = QuantDataset(
            X=pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=d_naive),
            y=pd.Series([0, 1, 0], index=d_naive),
            label_schema="binary",
        )
        ds_utc = QuantDataset(
            X=pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=d_utc),
            y=pd.Series([0, 1, 0], index=d_utc),
            label_schema="binary",
        )
        with pytest.raises(ValueError, match="overlapping"):
            TrainTestSplit(train=ds_naive, test=ds_utc, cutoff_date=None)

        # MultiIndex mixed-tz overlap
        midx_naive = pd.MultiIndex.from_product(
            [d_naive, ["AAA"]], names=["datetime", "ticker"]
        )
        midx_sydney = pd.MultiIndex.from_product(
            [d_utc.tz_convert("Australia/Sydney"), ["AAA"]],
            names=["datetime", "ticker"],
        )
        ds_m1 = QuantDataset(
            X=pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=midx_naive),
            y=pd.Series([0, 1, 0], index=midx_naive),
            label_schema="binary",
        )
        ds_m2 = QuantDataset(
            X=pd.DataFrame({"f1": [1.0, 2.0, 3.0]}, index=midx_sydney),
            y=pd.Series([0, 1, 0], index=midx_sydney),
            label_schema="binary",
        )
        with pytest.raises(ValueError, match="overlapping"):
            TrainTestSplit(train=ds_m1, test=ds_m2, cutoff_date=None)

    def test_apply_by_ticker_respects_sort_chronologically_false_and_3_level_multiindex(
        self,
    ):
        dates = pd.date_range("2023-01-01", periods=3, freq="1D", tz="UTC")
        # Unsorted order within BBB and AAA
        rows = [
            (dates[2], "BBB", 20.0),
            (dates[0], "BBB", 10.0),
            (dates[1], "AAA", 5.0),
            (dates[0], "AAA", 1.0),
        ]
        midx = pd.MultiIndex.from_tuples(
            [(r[0], r[1]) for r in rows], names=["datetime", "ticker"]
        )
        df = pd.DataFrame({"Close": [r[2] for r in rows]}, index=midx)

        out_unsorted = apply_by_ticker(df, lambda s: s, sort_chronologically=False)
        assert list(out_unsorted.index) == list(midx)

        # 3-level MultiIndex(['datetime', 'ticker', 'exchange'])
        midx3 = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB"], ["ASX", "NYSE"]],
            names=["datetime", "ticker", "exchange"],
        )
        df3 = pd.DataFrame({"Close": np.arange(len(midx3), dtype=float)}, index=midx3)
        out3 = apply_by_ticker(df3, lambda s: s * 2.0)
        assert out3.index.names == ["datetime", "ticker", "exchange"]
        assert len(out3) == len(df3)
        np.testing.assert_allclose(
            out3.loc[midx3, "Close"].values, df3["Close"].values * 2.0
        )

    def test_align_t1_to_X_aligns_mixed_offset_object_string_indices(self):
        ix_a = pd.Index(
            ["2023-01-01T11:00:00+11:00", "2023-07-01T10:00:00+10:00"],
            dtype=object,
        )
        ix_b = pd.Index(
            ["2023-01-01T00:00:00+00:00", "2023-07-01T00:00:00+00:00"],
            dtype=object,
        )
        X_obj = pd.DataFrame({"f": [1.0, 2.0]}, index=ix_a)
        t1_obj = pd.Series(["2023-01-02T00:00:00Z", "2023-07-02T00:00:00Z"], index=ix_b)

        aligned = align_t1_to_X(X_obj, t1_obj)
        assert aligned.notna().all()
        assert aligned.index.equals(ix_a)
        assert aligned.iloc[0] == pd.Timestamp("2023-01-02T00:00:00Z")
        assert aligned.iloc[1] == pd.Timestamp("2023-07-02T00:00:00Z")

    def test_offline_guard_blocks_path_open_and_socket_connect_ex(self):
        import socket
        from pathlib import Path

        with pytest.raises(RuntimeError, match="binary DB"):
            Path("tests/stocks.db").read_bytes()

        with (
            pytest.raises(RuntimeError, match="binary DB"),
            Path("tests/stocks.db").open("rb"),
        ):
            pass

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(RuntimeError, match="network isolation"):
                sock.connect_ex(("127.0.0.1", 80))
        finally:
            sock.close()
