# Project: pyquantflow Mathematical & Statistical Audit and Remediation

## Architecture
`pyquantflow` is a local-first Financial Machine Learning and backtesting framework.
Active code packages:
- `pyquantflow/data/`: Data ingestion, pandas-pipe indicators, fractional differentiation, trend scanning, CUSUM filtering, triple-barrier labeling, sample weights, asset organization.
- `pyquantflow/model/`: Cross-validation (PurgedKFoldCV), ClassifierEngine, hyperparameter optimization, feature evaluation.
- `pyquantflow/portfolio/`: StrategyLab, combinatorial purged cross-validation, walk-forward analysis.
- `pyquantflow/diagnostics/`: Time-series econometrics, spread estimators, statistical divergence, backtest diagnostic metrics.
- `pyquantflow/backtesting/`: Event-driven backtesting execution, batch execution, SQLite persistence.

Test Harness:
- `tests/test_mathematical_invariants.py`: Property-based adversarial test suite using `hypothesis` (19 properties across 4 pillars, 100% passing).
- `tests/`: Full regression test suite (356 tests, 100% passing).

## Feature Inventory
| # | Feature / Domain Pillar | Scope / Target Modules | Milestone | Source |
|---|-------------------------|------------------------|-----------|--------|
| 1 | Pillar 1: Temporal Causality, Panel Alignment & CV | `pyquantflow/data/`, `pyquantflow/model/`, `pyquantflow/portfolio/` | Phase 1 & 3 | ORIGINAL_REQUEST §1 |
| 2 | Pillar 2: Econometrics, Linear Algebra & Kernels | `pyquantflow/data/features/`, `pyquantflow/model/feature_evaluation.py` | Phase 1 & 3 | ORIGINAL_REQUEST §2 |
| 3 | Pillar 3: Event-Driven Sampling, Labeling & Measure Theory | `pyquantflow/data/labels/`, `pyquantflow/data/features/` | Phase 1 & 3 | ORIGINAL_REQUEST §3 |
| 4 | Pillar 4: Ensemble Architecture, Portfolio Diagnostics | `pyquantflow/model/`, `pyquantflow/portfolio/`, `pyquantflow/diagnostics/`, `pyquantflow/backtesting/` | Phase 1 & 3 | ORIGINAL_REQUEST §4 |
| 5 | Adversarial Property Invariant Test Suite | `tests/test_mathematical_invariants.py` | Phase 1 | ORIGINAL_REQUEST Phase 1 |
| 6 | Scope Authorization Gate | Sentinel Approval | Phase 2 | ORIGINAL_REQUEST Phase 2 |
| 7 | Production Code Remediation | Active packages | Phase 3 | ORIGINAL_REQUEST Phase 3 |
| 8 | Legacy Test Reconciliation | `tests/` | Phase 3 | ORIGINAL_REQUEST Phase 3 |
| 9 | Full Suite Verification & Sign-off | Property + Regression suites | Phase 4 | ORIGINAL_REQUEST Phase 4 |
| 10 | Victory Audit & Claim | Sentinel Victory Auditor | Phase 5 | ORIGINAL_REQUEST Phase 5 |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| 1 | Phase 1: Invariant Formulation & Audit | Formulate invariants across 4 pillars, build `tests/test_mathematical_invariants.py`, verify failure on untouched code, produce Flaw Discovery Report | None | DONE |
| 2 | Phase 2: Scope Authorization Gate | Present Flaw Discovery Report to Sentinel; await formal authorization before touching production code | Milestone 1 | DONE |
| 3 | Phase 3: Mathematical Remediation | Fix production code, reconcile legacy tests, ensure all invariants pass | Milestone 2 | DONE |
| 4 | Phase 4: Full Suite Verification | Run full property + regression test suites, verify no bypasses or weakened tests | Milestone 3 | DONE (CLEAN) |
| 5 | Phase 5: Victory Claim | Report verified completion to Sentinel for independent Victory Audit | Milestone 4 | IN_PROGRESS |

## Interface Contracts & Remediation Work Packages
- All 19 invariants in `tests/test_mathematical_invariants.py` pass with pure in-memory synthetic data.
- All 356 regression tests pass across `tests/`.
- Zero circular imports between packages; API compatibility maintained.
- Forensic Auditor verdict: CLEAN.

## Code Layout
- `pyquantflow/`: Production code (Active: data, model, portfolio, diagnostics, backtesting; Read-only: collection, schema, theme)
- `tests/`: Unit tests and `tests/test_mathematical_invariants.py`
- `.agents/teamwork/`: Agent coordination metadata ONLY
