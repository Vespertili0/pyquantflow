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

from pyquantflow.core import LabelSchema
from pyquantflow.model.classifier import PrimarySecondaryClassifier, derive_meta_labels

pytestmark = pytest.mark.offline


class TestPillar4MetaClassifierInvariants:
    """
    Mathematical invariants for hierarchical meta-model conditioning and
    timeout non-actionability.
    """

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([40, 60]),
        primary_side=st.sampled_from([-1, 1]),
        secondary_decision=st.sampled_from([0, 1]),
    )
    def test_invariant_meta_classifier_directional_consistency(
        self, n_samples, primary_side, secondary_decision
    ):
        """
        Hierarchical Directional Conditioning Invariant: In primary/secondary meta-labelling
        under ``LabelSchema.SIGNED_TERNARY``, the final ensemble decision must combine the
        primary trade direction with secondary actionability:
            y_final = y_prim * y_sec
        When the primary model predicts a SHORT position (y_prim = -1) and the secondary model
        confirms execution (y_sec = 1), the final prediction must be -1 (SHORT), not +1 (LONG).
        When the secondary model rejects (y_sec = 0), the final prediction must be neutral (0).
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
            np.column_stack(
                [
                    X[["f2"]].to_numpy(),
                    np.full(n_samples, primary_side, dtype=float),
                    np.zeros(n_samples, dtype=float),
                ]
            ),
            [secondary_decision] * n_samples,
        )

        clf = PrimarySecondaryClassifier(
            primary_model=prim,
            secondary_model=sec,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.SIGNED_TERNARY,
        )

        preds = clf.predict(X)
        expected = primary_side * secondary_decision
        assert np.all(preds == expected), (
            f"Directional inversion violation: primary model predicted {primary_side} and secondary predicted "
            f"{secondary_decision}, but ensemble outputted {preds[0]} (expected {expected})"
        )

        out = clf.transform(X)
        assert np.all(out["final_decision"].to_numpy() == expected)

        probas = clf.predict_proba(X)
        assert probas.shape == (n_samples, 3)
        assert np.all((probas >= 0.0) & (probas <= 1.0))
        np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-12)

    @settings(max_examples=15, deadline=None)
    @given(
        n_samples=st.sampled_from([30, 50]),
        oof_class=st.sampled_from([0, 1, 2]),
        secondary_accept=st.sampled_from([0, 1]),
    )
    def test_invariant_meta_classifier_timeout_non_actionability(
        self, n_samples, oof_class, secondary_accept
    ):
        """
        Meta-Labelling Conditioning Invariant: Vertical barrier timeouts (label 1) in
        ``LabelSchema.ORDINAL_TERNARY`` ({0: SL, 1: Timeout, 2: TP}) represent
        non-events/indecision where neither take profit nor stop loss was hit.
        ``derive_meta_labels`` must mark timeout outcomes as ``0`` (never ``1``),
        and ``PrimarySecondaryClassifier`` must map timeout or rejected predictions
        to neutral Timeout (``1``) without inflating Stop-Loss (``0``) probability.
        """
        y_timeout = np.ones(n_samples, dtype=int)
        oof_preds = np.full(n_samples, oof_class, dtype=int)
        meta_labels = derive_meta_labels(
            oof_preds, y_timeout, label_schema=LabelSchema.ORDINAL_TERNARY
        )
        assert np.all(meta_labels == 0), (
            "Meta-labelling timeout corruption: timeouts (label 1) were labelled as positive trade successes (y_secondary = 1)"
        )

        X = pd.DataFrame(
            {
                "f1": np.linspace(-1.0, 1.0, n_samples),
                "f2": np.linspace(1.0, 2.0, n_samples),
            }
        )

        # 1) Secondary fitted on timeout meta-labels emits classes_ == [0] and 0.0 acceptance prob
        prim_timeout = DummyClassifier(strategy="constant", constant=1)
        prim_timeout.fit(X[["f1"]], y_timeout)

        sec_from_meta = DummyClassifier(strategy="most_frequent")
        sec_from_meta.fit(
            np.column_stack(
                [
                    X[["f2"]].to_numpy(),
                    np.ones(n_samples, dtype=float),
                    np.zeros(n_samples, dtype=float),
                ]
            ),
            meta_labels,
        )
        assert 1 not in sec_from_meta.classes_

        # Even if an external secondary model outputs accept (1), primary Timeout (1) stays neutral (1)
        sec_forced = DummyClassifier(strategy="constant", constant=secondary_accept)
        sec_forced.fit(
            np.column_stack(
                [
                    X[["f2"]].to_numpy(),
                    np.ones(n_samples, dtype=float),
                    np.zeros(n_samples, dtype=float),
                ]
            ),
            [secondary_accept] * n_samples,
        )

        clf_timeout = PrimarySecondaryClassifier(
            primary_model=prim_timeout,
            secondary_model=sec_forced,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        out_timeout = clf_timeout.transform(X)
        assert np.all(out_timeout["final_decision"].to_numpy() == 1)

        # 2) Rejected TP (2) maps to neutral Timeout (1) and never inflates SL (0) probability
        prim_tp = DummyClassifier(strategy="constant", constant=2)
        prim_tp.fit(X[["f1"]], np.full(n_samples, 2, dtype=int))

        clf_rejected_tp = PrimarySecondaryClassifier(
            primary_model=prim_tp,
            secondary_model=sec_from_meta,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        out_rejected = clf_rejected_tp.transform(X)
        probas_rejected = clf_rejected_tp.predict_proba(X)
        assert np.all(out_rejected["secondary_proba"].to_numpy() == 0.0)
        assert np.all(out_rejected["final_decision"].to_numpy() == 1)
        np.testing.assert_allclose(probas_rejected[:, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(probas_rejected[:, 1], 1.0, atol=1e-12)
        np.testing.assert_allclose(probas_rejected[:, 2], 0.0, atol=1e-12)

        # 3) With positive prior SL mass, secondary rejection transfers TP mass to Timeout (1), never SL (0)
        y_mixed = np.tile([0, 1, 2], n_samples // 3 + 1)[:n_samples]
        prim_mixed = DummyClassifier(strategy="prior")
        prim_mixed.fit(X[["f1"]], y_mixed)
        raw_prior = prim_mixed.predict_proba(X[["f1"]])

        clf_mixed_rejected = PrimarySecondaryClassifier(
            primary_model=prim_mixed,
            secondary_model=sec_from_meta,
            primary_features=["f1"],
            secondary_features=["f2"],
            label_schema=LabelSchema.ORDINAL_TERNARY,
        )
        cal_mixed = clf_mixed_rejected.predict_proba(X)
        np.testing.assert_allclose(cal_mixed[:, 0], raw_prior[:, 0], atol=1e-12)
        np.testing.assert_allclose(
            cal_mixed[:, 1], raw_prior[:, 1] + raw_prior[:, 2], atol=1e-12
        )
        np.testing.assert_allclose(cal_mixed[:, 2], 0.0, atol=1e-12)
        np.testing.assert_allclose(cal_mixed.sum(axis=1), 1.0, atol=1e-12)
