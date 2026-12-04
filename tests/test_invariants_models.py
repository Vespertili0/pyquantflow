"""
Domain Invariant Tests: Ensemble & Meta-Labelling Classifiers.

Split from ``tests/test_mathematical_invariants.py`` so parallel Wave 1–3
workers never collide on a shared invariant test file.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.dummy import DummyClassifier

from pyquantflow.model.classifier import PrimarySecondaryClassifier

pytestmark = pytest.mark.offline


class TestPillar4MetaClassifierInvariants:
    """
    Mathematical invariants for hierarchical meta-model conditioning and
    timeout non-actionability.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([40, 60]),
        primary_side=st.sampled_from([-1]),
        secondary_decision=st.sampled_from([1]),
    )
    def test_invariant_meta_classifier_directional_consistency(
        self, n_samples, primary_side, secondary_decision
    ):
        """
        Hierarchical Directional Conditioning Invariant: In primary/secondary meta-labelling,
        the final ensemble decision must combine the primary trade direction with secondary actionability:
            y_final = y_prim * y_sec
        When the primary model predicts a SHORT position (y_prim = -1) and the secondary model
        confirms execution (y_sec = 1), the final prediction must be -1 (SHORT), not +1 (LONG).
        """
        X = pd.DataFrame(
            {
                "f1": np.linspace(-1.0, 1.0, n_samples),
                "f2": np.linspace(1.0, 2.0, n_samples),
            }
        )
        prim = DummyClassifier(strategy="constant", constant=primary_side)
        prim.fit(X[["f1"]], [primary_side] * n_samples)

        sec = DummyClassifier(strategy="constant", constant=secondary_decision)
        sec.fit(
            np.column_stack([X[["f2"]].values, np.zeros(n_samples)]),
            [secondary_decision] * n_samples,
        )

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            prefitted=True,
        )

        preds = clf.predict(X)
        expected = primary_side * secondary_decision
        assert np.all(preds == expected), (
            f"Directional inversion violation: primary model predicted {primary_side} and secondary predicted "
            f"{secondary_decision}, but ensemble outputted {preds[0]} (expected {expected})"
        )

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([30, 50]),
    )
    def test_invariant_meta_classifier_timeout_non_actionability(self, n_samples):
        """
        Meta-Labelling Conditioning Invariant: Vertical barrier timeouts (label 1) represent
        non-events/indecision where neither take profit nor stop loss was hit.
        Predicting a timeout must NEVER be treated as an actionable trade success (y_secondary = 1).
        y_secondary should be 0 for timeout outcomes.
        """
        y_primary = np.ones(n_samples, dtype=int)
        X = pd.DataFrame(
            {
                "f1": np.linspace(-1.0, 1.0, n_samples),
                "f2": np.linspace(1.0, 2.0, n_samples),
            }
        )

        prim = DummyClassifier(strategy="constant", constant=1)
        sec = DummyClassifier(strategy="constant", constant=1)

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
        )
        clf.fit(X, y_primary)

        assert 1 not in clf.secondary_model_.classes_, (
            "Meta-labelling timeout corruption: timeouts (label 1) were labelled as positive trade successes (y_secondary = 1)"
        )
