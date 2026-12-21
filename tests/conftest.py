"""
Shared pytest configuration, offline network/DB guards, and Oracle A–F fixtures.
"""

from __future__ import annotations

import builtins
import io
import socket
import sqlite3
from pathlib import Path

import pytest
from hypothesis import settings

from tests import oracles

# Register deterministic, deadline-free Hypothesis profiles suitable for JAX/pandas
settings.register_profile("ci", deadline=None, max_examples=25)
settings.register_profile("fast", deadline=None, max_examples=15)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "offline: mark test as strictly offline (blocks network sockets and disk SQLite/binary DB access).",
    )


@pytest.fixture(autouse=True)
def _enforce_offline_marker(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """
    Automatically enforce zero disk DB and zero network access for any test
    marked with ``@pytest.mark.offline``.
    """
    if request.node.get_closest_marker("offline") is None:
        yield
        return

    real_socket_connect = socket.socket.connect
    real_socket_connect_ex = socket.socket.connect_ex

    def _guarded_socket_connect(self, *args, **kwargs):
        if getattr(self, "family", None) == getattr(socket, "AF_UNIX", -1):
            return real_socket_connect(self, *args, **kwargs)
        raise RuntimeError(
            "Offline test violated network isolation by attempting socket access."
        )

    def _guarded_socket_connect_ex(self, *args, **kwargs):
        if getattr(self, "family", None) == getattr(socket, "AF_UNIX", -1):
            return real_socket_connect_ex(self, *args, **kwargs)
        raise RuntimeError(
            "Offline test violated network isolation by attempting socket access."
        )

    def _blocked_create_connection(*args, **kwargs):
        raise RuntimeError(
            "Offline test violated network isolation by attempting socket access."
        )

    real_sqlite_connect = sqlite3.connect

    def _guarded_sqlite_connect(database, *args, **kwargs):
        db_str = str(database)
        if (
            db_str == ":memory:"
            or db_str.startswith("file::memory:")
            or (db_str.startswith("file:") and "mode=memory" in db_str)
        ):
            return real_sqlite_connect(database, *args, **kwargs)
        raise RuntimeError(
            f"Offline test violated DB isolation by opening disk SQLite DB: {db_str!r}"
        )

    real_open = io.open

    def _guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)):
            lower = str(file).lower()
            if lower.endswith((".db", ".sqlite", ".sqlite3")):
                raise RuntimeError(
                    f"Offline test violated DB isolation by opening binary DB file: {file!r}"
                )
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", _guarded_socket_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_socket_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked_create_connection)
    monkeypatch.setattr(sqlite3, "connect", _guarded_sqlite_connect)
    monkeypatch.setattr(builtins, "open", _guarded_open)
    monkeypatch.setattr(io, "open", _guarded_open)
    yield


# =====================================================================
# Convenience Oracle Fixtures (A–F)
# =====================================================================
@pytest.fixture
def oracle_a_wick():
    return oracles.oracle_a_intrabar_sl_wick_recovery()


@pytest.fixture
def oracle_a_extreme_vol():
    return oracles.oracle_a_extreme_high_vol_negative_sl()


@pytest.fixture
def oracle_b_flatline():
    return oracles.oracle_b_zero_vol_flatline()


@pytest.fixture
def oracle_b_cusum():
    return oracles.oracle_b_step_shock_cusum()


@pytest.fixture
def oracle_b_concurrency():
    return oracles.oracle_b_half_open_concurrency_grid()


@pytest.fixture
def oracle_c_ramp():
    return oracles.oracle_c_linear_ramp()


@pytest.fixture
def oracle_c_ffd():
    return oracles.oracle_c_binomial_ffd_identity()


@pytest.fixture
def oracle_c_bounce():
    return oracles.oracle_c_bid_ask_bounce()


@pytest.fixture
def oracle_d_schemas():
    return oracles.oracle_d_two_ticker_label_schemas()


@pytest.fixture
def oracle_e_mixed_tz():
    return oracles.oracle_e_mixed_tz_staggered_panel()


@pytest.fixture
def oracle_e_simpsons_pf():
    return oracles.oracle_e_simpsons_paradox_profit_factor()


@pytest.fixture
def oracle_f_split_seam():
    return oracles.oracle_f_corporate_action_split_seam()
