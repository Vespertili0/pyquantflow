"""
Offline unit tests for Symmetric CUSUM filtering and JAX alpha calibration
(AGY-83 / Wave 1A).

Strictly offline: zero reads from ``tests/stocks.db`` and zero network calls.
"""

from __future__ import annotations

import inspect
import warnings

import jax
import numpy as np
import pandas as pd
import pytest

from pyquantflow.core.defaults import DEFAULT_VOLATILITY_SPAN
from pyquantflow.data.assetorganiser import AssetOrganiser
from pyquantflow.data.labels.cusum import (
    _run_cusum_for_alphas,
    calibrate_cusum_alpha,
    get_cusum_events,
)

pytestmark = pytest.mark.offline


def _synthetic_prices(n: int = 100, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="1D", tz="UTC")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n)))
    return pd.Series(prices, index=dates, name="Close")


# =====================================================================
# Oracle B — Flatline & Hand-Solved Step-Shock CUSUM
# =====================================================================
class TestCUSUMFilter:
    def test_oracle_b_zero_vol_flatline_emits_zero_events_cpu_and_jax(
        self, oracle_b_flatline
    ):
        """
        Oracle B (zero-vol flatline): Both CPU get_cusum_events and JAX
        _run_cusum_for_alphas must emit 0 events when h <= 0.0 (never triggering
        0.0 >= 0.0).
        """
        returns = oracle_b_flatline["Close"].pct_change()
        vol = returns.ewm(span=10).std()  # 0.0 after initial NaNs

        # CPU with dynamic zero-vol threshold and scalar <= 0 thresholds
        assert len(get_cusum_events(returns, threshold=vol)) == 0
        assert len(get_cusum_events(returns, threshold=0.0)) == 0
        assert len(get_cusum_events(returns, threshold=-0.01)) == 0

        # JAX kernel directly
        mask = _run_cusum_for_alphas(
            returns.to_numpy(dtype=np.float64),
            vol.to_numpy(dtype=np.float64),
            np.array([0.5, 1.0, 2.0], dtype=np.float64),
        )
        assert int(np.asarray(mask, dtype=bool).sum()) == 0

        # JAX kernel with explicit non-positive threshold
        mask_neg = _run_cusum_for_alphas(
            np.zeros(20, dtype=np.float64),
            np.full(20, -1.0, dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        )
        assert int(np.asarray(mask_neg, dtype=bool).sum()) == 0

    def test_oracle_b_step_shock_exact_parity_cpu_and_jax_regardless_of_x64(
        self, oracle_b_cusum
    ):
        """
        Oracle B (step shocks): CPU and JAX kernels must match the hand-solved
        bitmask [False, True, True, False, True] bit-for-bit regardless of
        jax_enable_x64.
        """
        cpu_events = get_cusum_events(
            oracle_b_cusum.returns, threshold=oracle_b_cusum.threshold
        )
        assert cpu_events.equals(oracle_b_cusum.expected_events)

        vals = oracle_b_cusum.returns.to_numpy(dtype=np.float64)
        vol = np.full_like(vals, oracle_b_cusum.threshold)
        alphas = np.array([1.0], dtype=np.float64)

        prev_x64 = bool(getattr(jax.config, "jax_enable_x64", False))
        try:
            for flag in (False, True):
                jax.config.update("jax_enable_x64", flag)
                jax_mask = np.asarray(
                    _run_cusum_for_alphas(vals, vol, alphas)[0], dtype=bool
                ).tolist()
                assert jax_mask == oracle_b_cusum.expected_bitmask
        finally:
            jax.config.update("jax_enable_x64", prev_x64)

    def test_float64_boundary_parity_when_x64_disabled(self):
        """
        Boundary-sensitive sequence where float32 vs float64 diverges:
        In float64: 0.1 + 0.2 = 0.30000000000000004 < 0.3000000000000001 (False).
        In float32: float32(0.1) + float32(0.2) == float32(0.3000000000000001) (True).
        JAX kernel must match CPU bit-for-bit even when global jax_enable_x64=False.
        """
        dates = pd.date_range("2023-01-01", periods=4, freq="1D", tz="UTC")
        vals = np.array([0.1, 0.2, -0.1, -0.2], dtype=np.float64)
        series = pd.Series(vals, index=dates)
        h = np.float64(0.3000000000000001)

        cpu_events = get_cusum_events(series, threshold=float(h))
        cpu_mask = [ts in cpu_events for ts in dates]
        assert cpu_mask == [False, False, False, False]

        prev_x64 = bool(getattr(jax.config, "jax_enable_x64", False))
        try:
            jax.config.update("jax_enable_x64", False)
            jax_mask = np.asarray(
                _run_cusum_for_alphas(
                    vals, np.full_like(vals, h), np.array([1.0], dtype=np.float64)
                )[0],
                dtype=bool,
            ).tolist()
            assert jax_mask == cpu_mask
            assert bool(getattr(jax.config, "jax_enable_x64", False)) is False
        finally:
            jax.config.update("jax_enable_x64", prev_x64)

    def test_nan_series_resets_accumulators_and_bounded_threshold_gap(self):
        """
        An interior NaN in the series must reset running accumulators so pre-gap
        accumulation does not carry across the gap to trigger a spurious event.
        Multi-bar threshold gaps beyond the ffill bound must not trigger events.
        """
        dates = pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC")
        # 0.03 followed by NaN followed by 0.03: without reset, 0.03+0.03=0.06 >= 0.05!
        series = pd.Series([0.03, np.nan, 0.03, 0.0, 0.0, 0.0], index=dates)
        cpu_events = get_cusum_events(series, threshold=0.05)
        assert len(cpu_events) == 0

        jax_mask = np.asarray(
            _run_cusum_for_alphas(
                series.to_numpy(dtype=np.float64),
                np.full(len(series), 0.05, dtype=np.float64),
                np.array([1.0], dtype=np.float64),
            )[0],
            dtype=bool,
        )
        assert int(jax_mask.sum()) == 0

        # Bounded threshold gap: valid at bar 0, NaN at bars 1..4; shock at bar 4 must NOT fire
        shock_series = pd.Series([0.0, 0.0, 0.0, 0.0, 0.50, 0.0], index=dates)
        gapped_thresh = pd.Series(
            [0.05, np.nan, np.nan, np.nan, np.nan, np.nan], index=dates
        )
        events_gapped = get_cusum_events(shock_series, threshold=gapped_thresh)
        assert dates[4] not in events_gapped

    def test_no_false_monotonicity_warning_on_short_or_flat_series(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="1D", tz="UTC")
        for s in (
            pd.Series([], index=pd.DatetimeIndex([]), dtype=float),
            pd.Series([0.01], index=dates[:1]),
            pd.Series([0.01, 0.02], index=dates[:2]),
            pd.Series([0.0, 0.0, 0.0, 0.0, 0.0], index=dates),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                get_cusum_events(s, threshold=0.05)
            user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
            assert len(user_warns) == 0, f"Unexpected warning for {s.tolist()}"

        # A strictly trending 5-bar price series MUST still warn
        trending = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
        with pytest.warns(UserWarning, match="monotonic"):
            get_cusum_events(trending, threshold=1.0)

    def test_invalid_index_raises_type_error(self):
        non_dt = pd.Series([0.01, -0.02, 0.03], index=[0, 1, 2])
        with pytest.raises(TypeError):
            get_cusum_events(non_dt, threshold=0.01)

    def test_constant_and_dynamic_thresholds_on_synthetic_returns(self):
        returns = _synthetic_prices(100).pct_change()
        events = get_cusum_events(returns, threshold=0.02)
        assert isinstance(events, pd.DatetimeIndex)
        assert len(events) > 0
        assert events.is_monotonic_increasing
        assert events.is_unique
        assert set(events).issubset(set(returns.index))

        dyn_thresh = returns.ewm(span=20).std() * 2.0
        dyn_events = get_cusum_events(returns, threshold=dyn_thresh)
        assert isinstance(dyn_events, pd.DatetimeIndex)
        assert len(dyn_events) > 0


# =====================================================================
# Alpha Calibration
# =====================================================================
class TestCalibrateCusumAlpha:
    def test_default_span_matches_canonical_default(self):
        sig = inspect.signature(calibrate_cusum_alpha)
        assert sig.parameters["span"].default == DEFAULT_VOLATILITY_SPAN

    def test_validation_alpha_bounds_and_step(self):
        returns = _synthetic_prices(40).pct_change().dropna()
        with pytest.raises(ValueError, match="alpha_step"):
            calibrate_cusum_alpha(returns, target_events=5, alpha_step=0.0)
        with pytest.raises(ValueError, match="alpha_step"):
            calibrate_cusum_alpha(returns, target_events=5, alpha_step=-0.1)
        with pytest.raises(ValueError, match="alpha_min"):
            calibrate_cusum_alpha(
                returns, target_events=5, alpha_min=3.0, alpha_max=1.0
            )
        with pytest.raises(ValueError, match="alpha_min"):
            calibrate_cusum_alpha(
                returns, target_events=5, alpha_min=-0.5, alpha_max=1.0
            )
        with pytest.raises(ValueError, match="target_events"):
            calibrate_cusum_alpha(returns, target_events=None, objective="budget")
        with pytest.raises(ValueError, match="t1"):
            calibrate_cusum_alpha(returns, objective="uniqueness", t1=None)
        with pytest.raises(ValueError, match="Unknown objective"):
            calibrate_cusum_alpha(returns, target_events=5, objective="invalid")

    def test_budget_and_uniqueness_calibration(self):
        returns = _synthetic_prices(120, seed=99).pct_change().dropna()
        alpha_budget = calibrate_cusum_alpha(
            series=returns,
            target_events=10,
            alpha_min=0.5,
            alpha_max=5.0,
            alpha_step=0.1,
            span=20,
            objective="budget",
        )
        assert isinstance(alpha_budget, float)
        assert 0.5 <= alpha_budget <= 5.0

        t1 = pd.Series(returns.index + pd.Timedelta(days=5), index=returns.index)
        alpha_uniq = calibrate_cusum_alpha(
            series=returns,
            alpha_min=0.5,
            alpha_max=3.0,
            alpha_step=0.5,
            span=20,
            objective="uniqueness",
            t1=t1,
        )
        assert isinstance(alpha_uniq, float)
        assert 0.5 <= alpha_uniq <= 3.0


# =====================================================================
# AssetOrganiser Downsampling (Pure Synthetic, Zero DB)
# =====================================================================
class TestAssetOrganiserDownsampling:
    @pytest.fixture
    def synthetic_data_map(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=100, freq="1D", tz="UTC")
        data_map = {}
        for tk in ("AAA", "BBB"):
            prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=100)))
            df = pd.DataFrame(
                {
                    "close": prices,
                    "feature1": rng.normal(0.0, 1.0, size=100),
                    "target": rng.integers(0, 2, size=100),
                },
                index=dates,
            )
            df.index.name = "datetime"
            data_map[tk] = df
        return data_map

    def test_downsample_global_and_ticker_specific_events(self, synthetic_data_map):
        dates = synthetic_data_map["AAA"].index
        organiser = AssetOrganiser(
            data_map=synthetic_data_map,
            cutoff_date=dates[60],
            target_features=["target"],
        )
        organiser.prepare_multi_asset_frame()
        assert len(organiser.multi_asset) == 200

        global_events = [dates[2], dates[4]]
        organiser.downsample_to_events(global_events)
        assert len(organiser.multi_asset) == 4

        organiser2 = AssetOrganiser(
            data_map=synthetic_data_map,
            cutoff_date=dates[60],
            target_features=["target"],
        )
        organiser2.prepare_multi_asset_frame()
        organiser2.downsample_to_events(
            {
                "AAA": pd.DatetimeIndex([dates[1]]),
                "BBB": pd.DatetimeIndex([dates[4]]),
            }
        )
        assert len(organiser2.multi_asset) == 2
        assert (dates[1], "AAA") in organiser2.multi_asset.index
        assert (dates[4], "BBB") in organiser2.multi_asset.index

    def test_downsample_to_cusum_events_internal_and_external_vol(
        self, synthetic_data_map
    ):
        for df in synthetic_data_map.values():
            df["returns"] = df["close"].pct_change()
            df["rs_vol"] = df["returns"].ewm(span=20).std()

        cutoff = synthetic_data_map["AAA"].index[60]
        organiser = AssetOrganiser(
            data_map=synthetic_data_map,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        organiser.prepare_multi_asset_frame()
        alphas = organiser.downsample_to_cusum_events(
            target_events_train=5, filter_col="returns", span=20
        )
        assert set(alphas.keys()) == {"AAA", "BBB"}
        assert len(organiser.multi_asset) < 200
        assert organiser.multi_asset_train is not None
        assert organiser.multi_asset_test is not None

        organiser2 = AssetOrganiser(
            data_map=synthetic_data_map,
            cutoff_date=cutoff,
            target_features=["target"],
        )
        organiser2.prepare_multi_asset_frame()
        alphas_ext = organiser2.downsample_to_cusum_events(
            target_events_train=5, filter_col="returns", vol_col="rs_vol", span=20
        )
        assert set(alphas_ext.keys()) == {"AAA", "BBB"}
        assert len(organiser2.multi_asset) < 200

    def test_downsample_invalid_type_raises(self, synthetic_data_map):
        organiser = AssetOrganiser(
            data_map=synthetic_data_map,
            cutoff_date=synthetic_data_map["AAA"].index[60],
            target_features=["target"],
        )
        with pytest.raises(TypeError):
            organiser.downsample_to_events(12345)


def test_calibrate_cusum_alpha_uniqueness_handles_mismatched_timezones():
    """
    calibrate_cusum_alpha(..., objective='uniqueness') must normalise series and
    t1 indices to UTC so tz-naive or non-UTC t1 inputs match UTC events cleanly.
    """
    prices = _synthetic_prices(200, seed=17)
    returns = prices.pct_change().dropna()
    horizon = 5
    idx = returns.index
    t1_utc = pd.Series(
        [idx[min(i + horizon, len(idx) - 1)] for i in range(len(idx))],
        index=idx,
    )
    t1_naive = pd.Series(
        t1_utc.dt.tz_convert(None).to_numpy(),
        index=idx.tz_convert(None),
    )
    t1_sydney = pd.Series(
        t1_utc.dt.tz_convert("Australia/Sydney").to_numpy(),
        index=idx.tz_convert("Australia/Sydney"),
    )

    alpha_utc = calibrate_cusum_alpha(
        returns,
        objective="uniqueness",
        t1=t1_utc,
        alpha_min=0.5,
        alpha_max=3.0,
        alpha_step=0.5,
        span=20,
    )
    alpha_naive = calibrate_cusum_alpha(
        returns,
        objective="uniqueness",
        t1=t1_naive,
        alpha_min=0.5,
        alpha_max=3.0,
        alpha_step=0.5,
        span=20,
    )
    alpha_sydney = calibrate_cusum_alpha(
        returns,
        objective="uniqueness",
        t1=t1_sydney,
        alpha_min=0.5,
        alpha_max=3.0,
        alpha_step=0.5,
        span=20,
    )

    assert alpha_naive == pytest.approx(alpha_utc)
    assert alpha_sydney == pytest.approx(alpha_utc)
