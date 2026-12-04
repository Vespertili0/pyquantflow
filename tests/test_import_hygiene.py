"""
Import-Order Hygiene & Global Side-Effect Isolation Tests (Wave 0).

Verifies that importing pyquantflow modules produces zero global state
mutations:
- Importing ``sadf`` or ``trend_scanning`` does not flip global
  ``jax.config.jax_enable_x64`` or alter CUSUM event bitmasks.
- Executing ``get_sadf_jax`` and ``trend_scanning`` uses local float64
  contexts and restores the caller's ``jax_enable_x64`` flag on exit.
- Importing ``pyquantflow.diagnostics`` does not monkey-patch ``.diagnostics``
  or ``plot_*`` attributes onto core domain classes.
- Importing ``pyquantflow.core`` is pure and side-effect-free.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.offline


def _run_python_snippet(code: str) -> dict:
    """Execute a self-contained Python snippet in a clean subprocess and parse JSON stdout."""
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    # Parse the last non-empty JSON line (ignore any JAX INFO stderr/stdout chatter)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert lines, (
        f"Expected JSON output on stdout, got empty stdout.\nSTDERR:\n{proc.stderr}"
    )
    return json.loads(lines[-1])


class TestJaxX64SideEffectIsolation:
    """Ensure sadf and trend_scanning do not mutate global jax_enable_x64."""

    _CUSUM_PROBE = """
        import json
        import jax
        import jax.numpy as jnp
        import numpy as np
        {pre_imports}
        from pyquantflow.data.labels.cusum import _run_cusum_for_alphas

        x64_flag = bool(getattr(jax.config, "jax_enable_x64", False))
        # Boundary-sensitive sequence where float32 vs float64 rounding diverges:
        # In float64: 0.1 + 0.2 = 0.30000000000000004 >= 0.30000000000000002 (True)
        # In float32: float32(0.1) + float32(0.2) == float32(0.3) == threshold
        # Combine with step-shock values so bitmasks directly expose dtype drift.
        vals = np.array(
            [0.02, 0.03, -0.06, 0.01, 0.04, 0.1, 0.2, -0.1, -0.2, 0.05],
            dtype=np.float64,
        )
        vol = np.full_like(vals, 0.04)
        # Include an alpha producing h = 0.30000000000000004 / 0.04 edge
        alphas = np.array([1.0, 7.500000000000001], dtype=np.float64)

        dtype = jnp.float64 if x64_flag else jnp.float32
        mask = _run_cusum_for_alphas(
            jnp.array(vals, dtype=dtype),
            jnp.array(vol, dtype=dtype),
            jnp.array(alphas, dtype=dtype),
        )
        print(json.dumps({{
            "x64_flag": x64_flag,
            "mask": np.asarray(mask, dtype=bool).tolist(),
        }}))
    """

    def test_cusum_bitmask_invariant_when_sadf_imported_beforehand(self):
        baseline = _run_python_snippet(self._CUSUM_PROBE.format(pre_imports=""))
        with_sadf = _run_python_snippet(
            self._CUSUM_PROBE.format(
                pre_imports="import pyquantflow.data.features.sadf  # noqa: F401"
            )
        )

        assert baseline["x64_flag"] is False
        assert with_sadf["x64_flag"] is False, (
            "Importing pyquantflow.data.features.sadf globally enabled jax_enable_x64."
        )
        assert with_sadf["mask"] == baseline["mask"], (
            f"CUSUM event bitmask changed after importing sadf: "
            f"{with_sadf['mask']} != {baseline['mask']}"
        )

    def test_cusum_bitmask_invariant_when_trend_scanning_imported_beforehand(self):
        baseline = _run_python_snippet(self._CUSUM_PROBE.format(pre_imports=""))
        with_ts = _run_python_snippet(
            self._CUSUM_PROBE.format(
                pre_imports="import pyquantflow.data.labels.trend_scanning  # noqa: F401"
            )
        )

        assert baseline["x64_flag"] is False
        assert with_ts["x64_flag"] is False, (
            "Importing pyquantflow.data.labels.trend_scanning globally enabled jax_enable_x64."
        )
        assert with_ts["mask"] == baseline["mask"], (
            f"CUSUM event bitmask changed after importing trend_scanning: "
            f"{with_ts['mask']} != {baseline['mask']}"
        )

    def test_sadf_and_trend_scanning_execution_restores_jax_x64_state(self):
        result = _run_python_snippet(
            """
            import json
            import jax
            import numpy as np
            import pandas as pd
            from pyquantflow.data.features.sadf import get_sadf_jax
            from pyquantflow.data.labels.trend_scanning import trend_scanning

            before = bool(getattr(jax.config, "jax_enable_x64", False))

            dates = pd.date_range("2023-01-01", periods=45, freq="1D", tz="UTC")
            prices = pd.Series(
                np.exp(np.linspace(0.0, 1.5, 45)) + 0.01 * np.sin(np.arange(45)),
                index=dates,
            )

            sadf_res = get_sadf_jax(prices, model="linear", lags=1, min_length=15)
            after_sadf = bool(getattr(jax.config, "jax_enable_x64", False))

            ts_res = trend_scanning(prices, windows=[5, 10])
            after_ts = bool(getattr(jax.config, "jax_enable_x64", False))

            # Also verify caller-enabled x64=True is preserved after execution
            jax.config.update("jax_enable_x64", True)
            _ = trend_scanning(prices, windows=[5, 10])
            preserved_true = bool(getattr(jax.config, "jax_enable_x64", False))

            print(json.dumps({
                "before": before,
                "after_sadf": after_sadf,
                "after_ts": after_ts,
                "preserved_true": preserved_true,
                "sadf_finite": int(np.isfinite(sadf_res.dropna().values).sum()),
                "ts_finite": int(np.isfinite(ts_res["t_value"].dropna().values).sum()),
            }))
            """
        )

        assert result["before"] is False
        assert result["after_sadf"] is False, (
            "get_sadf_jax leaked jax_enable_x64=True after execution."
        )
        assert result["after_ts"] is False, (
            "trend_scanning leaked jax_enable_x64=True after execution."
        )
        assert result["preserved_true"] is True
        assert result["sadf_finite"] > 0
        assert result["ts_finite"] > 0


class TestDiagnosticsMonkeyPatchIsolation:
    """Ensure importing pyquantflow.diagnostics performs zero monkey-patching."""

    def test_diagnostics_import_does_not_patch_core_classes(self):
        result = _run_python_snippet(
            """
            import json
            import sys
            import pyquantflow.diagnostics  # noqa: F401

            from pyquantflow.data.assetorganiser import AssetOrganiser
            from pyquantflow.data.sk_transformers import GSADFTransformer
            from pyquantflow.model.classifier import PrimarySecondaryClassifier
            from pyquantflow.model.cross_validation import (
                CombinatorialPurgedKFold,
                PurgedKFoldCV,
            )
            from pyquantflow.model.feature_evaluation import (
                FeatureEvaluator,
                StationaryTransformer,
            )

            targets = {
                "AssetOrganiser": AssetOrganiser,
                "PurgedKFoldCV": PurgedKFoldCV,
                "CombinatorialPurgedKFold": CombinatorialPurgedKFold,
                "StationaryTransformer": StationaryTransformer,
                "FeatureEvaluator": FeatureEvaluator,
                "PrimarySecondaryClassifier": PrimarySecondaryClassifier,
                "GSADFTransformer": GSADFTransformer,
            }

            patched = {}
            for name, cls in targets.items():
                attrs = [
                    attr
                    for attr in dir(cls)
                    if attr == "diagnostics" or attr.startswith("plot_")
                ]
                if attrs:
                    patched[name] = attrs

            print(json.dumps({
                "accessors_loaded": "pyquantflow.diagnostics._accessors" in sys.modules,
                "patched": patched,
            }))
            """
        )

        assert result["accessors_loaded"] is False, (
            "Importing pyquantflow.diagnostics eagerly imported _accessors."
        )
        assert result["patched"] == {}, (
            f"Importing pyquantflow.diagnostics monkey-patched core classes: {result['patched']}"
        )


class TestCorePackageImportHygiene:
    """Ensure pyquantflow.core is lightweight, pure, and free of side effects."""

    def test_core_import_is_pure_and_side_effect_free(self):
        result = _run_python_snippet(
            """
            import ast
            import json
            import pathlib
            import sys
            import pyquantflow.core as core

            core_dir = pathlib.Path(core.__file__).resolve().parent
            forbidden_imports = {
                "jax",
                "sklearn",
                "skfolio",
                "yfinance",
                "sqlite3",
                "mlflow",
                "optuna",
                "plotly",
                "backtesting",
            }
            found_forbidden = {}
            for py_file in sorted(core_dir.glob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf-8"))
                hits = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            if root in forbidden_imports:
                                hits.append(alias.name)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        root = node.module.split(".")[0]
                        if root in forbidden_imports:
                            hits.append(node.module)
                if hits:
                    found_forbidden[py_file.name] = hits

            jax_x64 = False
            if "jax" in sys.modules:
                import jax
                jax_x64 = bool(getattr(jax.config, "jax_enable_x64", False))

            print(json.dumps({
                "found_forbidden": found_forbidden,
                "jax_x64": jax_x64,
                "accessors_loaded": "pyquantflow.diagnostics._accessors" in sys.modules,
                "exports": sorted(core.__all__),
            }))
            """
        )

        assert result["found_forbidden"] == {}, (
            f"pyquantflow.core must not depend on heavy/side-effect libraries: {result['found_forbidden']}"
        )
        assert result["jax_x64"] is False
        assert result["accessors_loaded"] is False
        for required in (
            "LabelSchema",
            "QuantDataset",
            "TrainTestSplit",
            "align_t1_to_X",
            "apply_by_ticker",
            "normalise_utc_index",
            "slice_purged_train",
        ):
            assert required in result["exports"]
