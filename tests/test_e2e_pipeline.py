"""
Unmocked End-to-End Synthetic-Oracle Integration Test (`tests/test_e2e_pipeline.py`).

Executes the full quantitative research workflow 100% offline with zero mocks:
    DatabaseManager -> AssetOrganiser (labels, CUSUM, purged weights)
    -> DualGatePipelineFactory -> ClassifierEngine (Stage 1 primary)
    -> Purged OOF Bridge + derive_meta_labels -> ClassifierEngine (Stage 2 secondary)
    -> PrimarySecondaryClassifier (inference-only)
    -> project_signals_to_bars + SignalStrategy (BatchBacktester)
    -> compute_pbo
"""

from __future__ import annotations

import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from pyquantflow.backtesting.batchbacktest import BatchBacktester
from pyquantflow.core import LabelSchema, TrainTestSplit
from pyquantflow.data.assetorganiser import AssetOrganiser, PipelineStage
from pyquantflow.data.database import DatabaseManager
from pyquantflow.data.features.dualgatepipeline import DualGatePipelineFactory
from pyquantflow.data.labels.factory import TripleBarrierLabelFactory
from pyquantflow.diagnostics import compute_pbo
from pyquantflow.model.classifier import (
    PrimarySecondaryClassifier,
    derive_meta_labels,
)
from pyquantflow.model.cross_validation import PurgedKFoldCV
from pyquantflow.model.feature_evaluation import FeatureEvaluator
from pyquantflow.model.manager import ClassifierEngine
from pyquantflow.model.training import HyperparameterOptimiser
from pyquantflow.strategies.signal_strategy import (
    SignalStrategy,
    project_signals_to_bars,
)

pytestmark = pytest.mark.offline
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_synthetic_ohlcv_map(
    *,
    n_bars: int = 240,
    cutoff_idx: int = 165,
    seed: int = 42,
    post_cutoff_shock: float | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.Timestamp]:
    """
    Generate deterministic multi-asset OHLCV + feature panels with optional
    post-cutoff perturbation to verify strict temporal non-leakage.
    """
    dates = pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC")
    cutoff_ts = dates[cutoff_idx]
    rng = np.random.default_rng(seed)

    ohlcv_map: dict[str, pd.DataFrame] = {}
    feat_map: dict[str, pd.DataFrame] = {}

    for asset_i, ticker in enumerate(("SYN_A", "SYN_B", "SYN_C")):
        t = np.arange(n_bars, dtype=np.float64)
        cycle = 0.012 * np.sin(2.0 * np.pi * t / 18.0 + asset_i * 0.7)
        noise = rng.normal(0.0, 0.010, size=n_bars)
        log_rets = 0.0005 + cycle + noise
        close = (100.0 + 25.0 * asset_i) * np.exp(np.cumsum(log_rets))
        open_p = np.roll(close, 1)
        open_p[0] = close[0]
        spread = np.abs(close) * (0.006 + 0.004 * np.abs(np.cos(t / 7.0)))
        high = np.maximum(open_p, close) + spread
        low = np.maximum(np.minimum(open_p, close) - spread, 1e-3)
        volume = rng.uniform(5_000.0, 40_000.0, size=n_bars)

        # Persistent momentum signal (|ACF1| > 0.05) + strong AR(1) mean-reversion signal
        sig_mom = np.cumsum(cycle + 0.25 * noise)
        sig_mr = np.zeros(n_bars, dtype=np.float64)
        mr_eps = rng.normal(0.0, 0.5, size=n_bars)
        for k in range(1, n_bars):
            sig_mr[k] = -0.65 * sig_mr[k - 1] + mr_eps[k]
        const_noise = np.full(n_bars, 42.0, dtype=np.float64)
        raw_hl_range = (high - low) / close

        ohlcv = pd.DataFrame(
            {
                "Open": open_p,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": volume,
            },
            index=dates,
        )
        ohlcv.index.name = "datetime"

        feats = pd.DataFrame(
            {
                "sig_mom": sig_mom,
                "sig_mr": sig_mr,
                "const_noise": const_noise,
                "raw_hl_range": raw_hl_range,
            },
            index=dates,
        )
        feats.index.name = "datetime"

        if post_cutoff_shock is not None:
            ohlcv.iloc[cutoff_idx:] = ohlcv.iloc[cutoff_idx:] * post_cutoff_shock
            feats.iloc[cutoff_idx:, feats.columns.get_loc("sig_mom")] *= (
                post_cutoff_shock
            )
            feats.iloc[cutoff_idx:, feats.columns.get_loc("sig_mr")] += (
                post_cutoff_shock
            )
            feats.iloc[cutoff_idx:, feats.columns.get_loc("raw_hl_range")] *= (
                post_cutoff_shock
            )

        ohlcv_map[ticker] = ohlcv
        feat_map[ticker] = feats

    return ohlcv_map, feat_map, cutoff_ts


def _run_e2e_workflow(
    ohlcv_map: dict[str, pd.DataFrame],
    feat_map: dict[str, pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    mlflow_dir: Path,
) -> dict[str, Any]:
    """Execute the full unmocked offline research pipeline end-to-end."""
    # 1. DatabaseManager (:memory: SQLite persistence & UTC round-trip)
    loaded_data_map: dict[str, pd.DataFrame] = {}
    with DatabaseManager(":memory:") as db:
        cursor = db.conn.cursor()
        for ticker, ohlcv in ohlcv_map.items():
            cursor.execute(db._SQL_INSERT_TICKER, (ticker, "1d", datetime.now(UTC)))
            ticker_id = cursor.lastrowid
            db._insert_price_data(ticker_id, ohlcv)
        db.conn.commit()

        for ticker in ohlcv_map:
            reloaded = db.get_data(ticker)
            assert not reloaded.empty
            assert str(reloaded.index.tz) == "UTC"
            pd.testing.assert_frame_equal(
                reloaded[["Open", "High", "Low", "Close", "Volume"]],
                ohlcv_map[ticker][["Open", "High", "Low", "Close", "Volume"]],
                check_names=False,
                check_freq=False,
            )
            loaded_data_map[ticker] = reloaded.join(feat_map[ticker], how="inner")

    # 2. AssetOrganiser + DualGatePipelineFactory
    label_factory = TripleBarrierLabelFactory(
        pt_mult=2.0,
        sl_mult=2.0,
        horizon=4,
        vol_span=10,
    )
    organiser = AssetOrganiser(
        data_map=loaded_data_map,
        cutoff_date=cutoff_ts,
        target_features=["label"],
        weight_col="weight",
        label_factory=label_factory,
    )
    evaluator = FeatureEvaluator(
        features=["sig_mom", "sig_mr", "const_noise"],
        raw_features=["raw_hl_range"],
        target_col="label",
        weight_col="weight",
        t1_col="t1",
        cv=PurgedKFoldCV(n_splits=3, t1="t1", embargo_pct=0.01),
        ffd_thres=1e-2,
        rolling_z_window=10,
        memory_threshold=0.05,
        random_state=42,
    )
    dgp = DualGatePipelineFactory(price_col="Close", filter_col="Close")
    organiser, importance_df = dgp.execute(
        organiser=organiser,
        evaluator=evaluator,
        target_events_train=45,
        span=15,
        objective="budget",
        random_state=42,
    )

    assert organiser.stage == PipelineStage.WEIGHTED
    assert "const_noise" not in evaluator.selected_features_
    assert "const_noise" not in organiser.multi_asset.columns
    assert set(evaluator.selected_features_) == {"sig_mom", "sig_mr"}
    assert importance_df is not None and not importance_df.empty
    assert organiser.multi_asset_train is not None
    assert organiser.multi_asset_test is not None
    assert (organiser.multi_asset_train["t1"] < cutoff_ts).all()

    # 3. Stage 1 Primary ClassifierEngine
    stage1_features = list(evaluator.selected_features_) + list(evaluator.raw_features)
    split_s1 = organiser.get_classifierengine_payload(
        features=stage1_features,
    )
    assert isinstance(split_s1, TrainTestSplit)
    assert split_s1.train.label_schema == LabelSchema.ORDINAL_TERNARY

    cv_stage = PurgedKFoldCV(n_splits=3, embargo_pct=0.01)

    prev_tracking_uri = mlflow.get_tracking_uri()
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlflow_dir.as_uri())
    try:
        engine_s1 = ClassifierEngine(
            optimiser=HyperparameterOptimiser(
                study_name="e2e_stage1",
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=42),
            )
        )
        res_s1 = engine_s1.run_pipeline(
            split_s1,
            model_factory=lambda trial: DecisionTreeClassifier(
                max_depth=trial.suggest_int("max_depth", 2, 4),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 5),
                random_state=42,
            ),
            cv=cv_stage,
            metric=log_loss,
            needs_proba=True,
            n_trials=3,
            metric_kwargs={"labels": [0, 1, 2]},
            experiment_name="e2e_stage1_exp",
            run_name="stage1_run",
        )

        # 4. Purged OOF Bridge + derive_meta_labels + Stage 2 Secondary ClassifierEngine
        organiser.add_model_predictions(
            model=clone(res_s1.best_estimator),
            features=stage1_features,
            prefix="primary",
            cv=cv_stage,
            target_col="label",
            t1_col="t1",
            weight_col="weight",
        )

        # Purge-gap rows (dt < cutoff <= t1) intentionally hold NaN primary_pred;
        # derive meta-labels strictly on covered train OOF and test predictions.
        valid_pred_mask = organiser.multi_asset["primary_pred"].notna()
        organiser.multi_asset["meta_label"] = np.nan
        organiser.multi_asset.loc[valid_pred_mask, "meta_label"] = derive_meta_labels(
            oof_preds=organiser.multi_asset.loc[valid_pred_mask, "primary_pred"],
            y_primary=organiser.multi_asset.loc[valid_pred_mask, "label"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        organiser._split_train_test()

        sec_base_features = list(evaluator.selected_features_)
        sec_all_features = [*sec_base_features, "primary_pred", "primary_entropy"]
        split_s2 = organiser.get_classifierengine_payload(
            features=sec_all_features,
            target_col="meta_label",
            label_schema=LabelSchema.BINARY,
        )
        assert split_s2.train.label_schema == LabelSchema.BINARY

        engine_s2 = ClassifierEngine(
            optimiser=HyperparameterOptimiser(
                study_name="e2e_stage2",
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=42),
            )
        )
        res_s2 = engine_s2.run_pipeline(
            split_s2,
            model_factory=lambda trial: Pipeline(
                [
                    (
                        "to_array",
                        FunctionTransformer(
                            np.asarray, validate=False, check_inverse=False
                        ),
                    ),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            max_depth=trial.suggest_int("max_depth", 2, 4),
                            min_samples_leaf=trial.suggest_int(
                                "min_samples_leaf", 2, 5
                            ),
                            random_state=42,
                        ),
                    ),
                ]
            ),
            cv=cv_stage,
            metric=log_loss,
            needs_proba=True,
            n_trials=3,
            metric_kwargs={"labels": [0, 1]},
            experiment_name="e2e_stage2_exp",
            run_name="stage2_run",
            skops_trusted_types=["numpy.asarray"],
        )
    finally:
        mlflow.set_tracking_uri(prev_tracking_uri)

    # 5. Inference-only PrimarySecondaryClassifier
    assert not hasattr(PrimarySecondaryClassifier, "fit")
    meta_clf = PrimarySecondaryClassifier(
        primary_model=res_s1.best_estimator,
        secondary_model=res_s2.best_estimator,
        primary_features=stage1_features,
        secondary_features=sec_base_features,
        include_primary_pred=True,
        label_schema=LabelSchema.ORDINAL_TERNARY,
    )

    test_probas = meta_clf.predict_proba(split_s1.test)
    test_preds = meta_clf.predict(split_s1.test)
    assert test_probas.shape == (len(split_s1.test), 3)
    assert np.all(np.isfinite(test_probas))
    assert np.all((test_probas >= 0.0) & (test_probas <= 1.0))
    np.testing.assert_allclose(test_probas.sum(axis=1), 1.0, atol=1e-12)
    assert set(np.unique(test_preds)).issubset(
        LabelSchema.ORDINAL_TERNARY.allowed_values
    )

    test_signals_panel = meta_clf.transform(organiser.multi_asset_test)
    assert "final_decision" in test_signals_panel.columns
    assert "secondary_proba" in test_signals_panel.columns

    # 6. project_signals_to_bars + SignalStrategy (BatchBacktester) without mutating inputs
    test_ohlcv_map: dict[str, pd.DataFrame] = {}
    projected_map: dict[str, pd.DataFrame] = {}
    for ticker, ohlcv in ohlcv_map.items():
        test_ohlcv = ohlcv.loc[ohlcv.index >= cutoff_ts].copy()
        test_ohlcv_map[ticker] = test_ohlcv
        test_ohlcv_snapshot = test_ohlcv.copy(deep=True)

        tk_signals = test_signals_panel.xs(ticker, level="ticker").copy()
        tk_signals_snapshot = tk_signals.copy(deep=True)

        projected = project_signals_to_bars(
            test_ohlcv,
            tk_signals,
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        # Verify caller DataFrames were not mutated
        pd.testing.assert_frame_equal(test_ohlcv, test_ohlcv_snapshot, check_exact=True)
        pd.testing.assert_frame_equal(tk_signals, tk_signals_snapshot, check_exact=True)
        assert len(projected) == len(test_ohlcv)
        projected_map[ticker] = projected

    trial_variants = [
        {"min_proba": 0.0, "long_only": False, "max_holding_bars": 5},
        {"min_proba": 0.4, "long_only": False, "max_holding_bars": 5},
        {"min_proba": 0.0, "long_only": True, "max_holding_bars": 3},
    ]
    trial_return_series: list[pd.Series] = []
    primary_avg_metrics: dict[str, Any] = {}
    persisted_rows: list[dict[str, Any]] = []

    projected_snapshots = {tk: df.copy(deep=True) for tk, df in projected_map.items()}

    with BatchBacktester(results_db_path=":memory:") as backtester:
        for idx, variant_params in enumerate(trial_variants):
            avg_metrics = backtester.run_batch_backtest(
                strategy_class=SignalStrategy,
                data=projected_map,
                cash=10_000.0,
                commission=0.001,
                label_schema=LabelSchema.ORDINAL_TERNARY.value,
                **variant_params,
            )
            assert backtester.results is not None
            for tk, stats in backtester.results["individual_results"].items():
                assert "Error" not in stats, f"Backtest failed for {tk}: {stats}"
                assert np.isfinite(float(stats["Return [%]"]))
                assert np.isfinite(float(stats["Max. Drawdown [%]"]))

            if idx == 0:
                primary_avg_metrics = dict(avg_metrics)
                run_name = backtester.save_batch_results()
                assert run_name is not None
                persisted_rows = backtester.results_db.load_results(run_name)

            # Aggregate equal-weighted pooled equity curve returns across tickers for PBO
            eq_curves = [
                stats["_equity_curve"]["Equity"].pct_change().fillna(0.0)
                for stats in backtester.results["individual_results"].values()
            ]
            pooled_ret = pd.concat(eq_curves, axis=1).mean(axis=1)
            trial_return_series.append(pooled_ret)

    for tk, snap in projected_snapshots.items():
        pd.testing.assert_frame_equal(projected_map[tk], snap, check_exact=True)

    assert len(persisted_rows) == len(ohlcv_map)
    assert np.isfinite(float(primary_avg_metrics["Return [%]"]))
    assert np.isfinite(float(primary_avg_metrics["Max. Drawdown [%]"]))

    # 7. Multi-trial compute_pbo on aligned candidate strategy return matrix
    returns_matrix = pd.concat(trial_return_series, axis=1).to_numpy(dtype=np.float64)
    pbo_est, rank_dist, pbo_mat, logits = compute_pbo(returns_matrix, n_splits=4)
    assert 0.0 <= pbo_est <= 1.0
    assert np.all((rank_dist > 0.0) & (rank_dist < 1.0))
    assert np.all(np.isfinite(pbo_mat))
    assert np.all(np.isfinite(logits))

    return {
        "selected_features": list(evaluator.selected_features_),
        "optimal_d": dict(evaluator.stationary_transformer.optimal_d_),
        "train_weights": organiser.multi_asset_train["weight"].copy(),
        "train_labels": organiser.multi_asset_train["label"].copy(),
        "train_t1": organiser.multi_asset_train["t1"].copy(),
        "train_oof_pred": organiser.multi_asset_train["primary_pred"].copy(),
        "split_s1_train_X": split_s1.train.X.copy(),
        "split_s2_train_X": split_s2.train.X.copy(),
        "s1_best_params": dict(res_s1.best_params),
        "s1_best_cv_score": float(res_s1.best_cv_score),
        "s1_train_proba": res_s1.best_estimator.predict_proba(split_s1.train.X),
        "s2_best_params": dict(res_s2.best_params),
        "s2_best_cv_score": float(res_s2.best_cv_score),
        "s2_train_proba": res_s2.best_estimator.predict_proba(split_s2.train.X),
        "test_probas": test_probas,
        "test_preds": test_preds,
        "primary_avg_metrics": primary_avg_metrics,
        "pbo_est": pbo_est,
    }


def test_e2e_synthetic_oracle_pipeline_non_leakage_and_clean_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify the complete unmocked offline research pipeline produces valid
    probability simplexes, finite backtest/PBO metrics, zero broken-contract
    warnings, and bit-identical trained artefacts when post-cutoff bars are perturbed.
    """
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")

    base_ohlcv, base_feats, cutoff_ts = _make_synthetic_ohlcv_map(
        n_bars=240, cutoff_idx=165, seed=42, post_cutoff_shock=None
    )
    pert_ohlcv, pert_feats, _ = _make_synthetic_ohlcv_map(
        n_bars=240, cutoff_idx=165, seed=42, post_cutoff_shock=1.85
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        # Gate 1 deliberately emits a UserWarning when pruning zero-information 'const_noise'.
        baseline = _run_e2e_workflow(
            base_ohlcv, base_feats, cutoff_ts, tmp_path / "mlruns_base"
        )
        perturbed = _run_e2e_workflow(
            pert_ohlcv, pert_feats, cutoff_ts, tmp_path / "mlruns_pert"
        )

    # Ensure zero broken-contract warnings from pyquantflow modules or sklearn interfaces
    # (allow expected Gate 1 const_noise pruning warning)
    pkg_prefix = str(Path(__file__).resolve().parent.parent / "pyquantflow")
    unexpected = [
        w
        for w in caught_warnings
        if (
            (w.filename or "").startswith(pkg_prefix)
            or "feature names" in str(w.message)
        )
        and "const_noise" not in str(w.message)
        and "The 'generic' unit for NumPy timedelta is deprecated" not in str(w.message)
    ]
    if unexpected:
        details = "\n".join(
            f"- {w.filename}:{w.lineno} [{w.category.__name__}] {w.message}"
            for w in unexpected
        )
        pytest.fail(f"Unexpected pyquantflow warnings during E2E pipeline:\n{details}")

    # Strict temporal non-leakage across post-cutoff perturbation
    assert baseline["selected_features"] == perturbed["selected_features"]
    assert baseline["optimal_d"] == perturbed["optimal_d"]

    pd.testing.assert_series_equal(
        baseline["train_weights"], perturbed["train_weights"], check_exact=True
    )
    pd.testing.assert_series_equal(
        baseline["train_labels"], perturbed["train_labels"], check_exact=True
    )
    pd.testing.assert_series_equal(
        baseline["train_t1"], perturbed["train_t1"], check_exact=True
    )
    pd.testing.assert_series_equal(
        baseline["train_oof_pred"], perturbed["train_oof_pred"], check_exact=True
    )
    pd.testing.assert_frame_equal(
        baseline["split_s1_train_X"], perturbed["split_s1_train_X"], check_exact=True
    )
    pd.testing.assert_frame_equal(
        baseline["split_s2_train_X"], perturbed["split_s2_train_X"], check_exact=True
    )

    assert baseline["s1_best_params"] == perturbed["s1_best_params"]
    assert baseline["s1_best_cv_score"] == perturbed["s1_best_cv_score"]
    np.testing.assert_array_equal(
        baseline["s1_train_proba"], perturbed["s1_train_proba"]
    )

    assert baseline["s2_best_params"] == perturbed["s2_best_params"]
    assert baseline["s2_best_cv_score"] == perturbed["s2_best_cv_score"]
    np.testing.assert_array_equal(
        baseline["s2_train_proba"], perturbed["s2_train_proba"]
    )
