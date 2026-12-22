"""
Unit tests for ASX universe collections, subset hierarchy, and vintage metadata.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

import pyquantflow
from pyquantflow import collection
from pyquantflow.collection import asx

pytestmark = pytest.mark.offline


class TestAsxUniverseIntegrity:
    """Verify ASX index subset hierarchy, ticker hygiene, and vintage metadata."""

    def test_subset_hierarchy(self):
        """asx20 ⊂ asx50 ⊂ asx100 ⊂ asx200 must hold strictly."""
        s20 = set(asx.asx20)
        s50 = set(asx.asx50)
        s100 = set(asx.asx100)
        s200 = set(asx.asx200)

        assert s20 < s50, f"asx20 not strict subset of asx50: {s20 - s50}"
        assert s50 < s100, f"asx50 not strict subset of asx100: {s50 - s100}"
        assert s100 < s200, f"asx100 not strict subset of asx200: {s100 - s200}"

    def test_restored_constituents_in_asx200(self):
        """ALL.AX and COH.AX must be present in asx200."""
        assert "ALL.AX" in asx.asx200
        assert "COH.AX" in asx.asx200

    def test_deferred_settlement_amcdd_resolved_to_amc(self):
        """Deferred-settlement AMCDD.AX must be replaced by standard AMC.AX."""
        for name, universe in (
            ("asx20", asx.asx20),
            ("asx50", asx.asx50),
            ("asx100", asx.asx100),
            ("asx200", asx.asx200),
        ):
            assert "AMCDD.AX" not in universe, (
                f"Deferred ticker AMCDD.AX found in {name}"
            )

        assert "AMC.AX" in asx.asx100
        assert "AMC.AX" in asx.asx200

    def test_no_duplicate_tickers_and_ax_suffix(self):
        """All ASX universes must contain unique .AX tickers with no whitespace."""
        for name, universe in (
            ("asx20", asx.asx20),
            ("asx50", asx.asx50),
            ("asx100", asx.asx100),
            ("asx200", asx.asx200),
        ):
            assert len(universe) == len(set(universe)), f"Duplicates found in {name}"
            for ticker in universe:
                assert isinstance(ticker, str)
                assert ticker == ticker.strip()
                assert ticker.endswith(".AX"), f"Non-ASX suffix in {name}: {ticker!r}"

    def test_vintage_date_metadata_exposed(self):
        """VINTAGE_DATE survivorship metadata must be exposed in asx and collection."""
        assert hasattr(asx, "VINTAGE_DATE")
        assert hasattr(collection, "VINTAGE_DATE")
        assert asx.VINTAGE_DATE == collection.VINTAGE_DATE
        # Must parse as a valid ISO-8601 calendar date (YYYY-MM-DD)
        parsed = dt.date.fromisoformat(asx.VINTAGE_DATE)
        assert parsed == dt.date(2026, 1, 19)

    def test_collection_package_reexports(self):
        """pyquantflow.collection must re-export ASX universes and VINTAGE_DATE."""
        assert collection.asx20 is asx.asx20
        assert collection.asx50 is asx.asx50
        assert collection.asx100 is asx.asx100
        assert collection.asx200 is asx.asx200

    def test_dead_config_module_removed(self):
        """Dead module pyquantflow/config.py must not exist in the package."""
        pkg_dir = Path(pyquantflow.__file__).resolve().parent
        assert not (pkg_dir / "config.py").exists(), (
            f"Dead module still exists at {pkg_dir / 'config.py'}"
        )
