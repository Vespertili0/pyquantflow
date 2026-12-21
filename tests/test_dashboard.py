import sqlite3

import pytest

from dashboard.dashboard import get_db_connection, is_safe_path, open_db_connection


class TestDashboardPathSafety:
    @pytest.mark.offline
    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            ":memory:",
            "file:stocks.db?mode=rwc",
            "FILE::memory:",
            ".",
            "../outside.db",
        ],
    )
    def test_is_safe_path_rejects_unsafe_or_special_inputs(self, tmp_path, bad_path):
        assert is_safe_path(bad_path, base_dir=tmp_path) is False

    @pytest.mark.offline
    def test_is_safe_path_accepts_file_inside_base_dir(self, tmp_path):
        db_file = tmp_path / "stocks.db"
        assert is_safe_path(str(db_file), base_dir=tmp_path) is True

    @pytest.mark.offline
    def test_get_db_connection_does_not_create_missing_file(self, tmp_path):
        missing = tmp_path / "missing.db"
        conn = get_db_connection(str(missing), base_dir=tmp_path)
        assert conn is None
        assert not missing.exists()

    def test_open_db_connection_opens_existing_file_read_only(self, tmp_path):
        db_file = tmp_path / "stocks.db"
        seed = sqlite3.connect(db_file)
        seed.execute("CREATE TABLE tickers (id INTEGER PRIMARY KEY, ticker TEXT)")
        seed.execute("INSERT INTO tickers (ticker) VALUES ('BHP.AX')")
        seed.commit()
        seed.close()

        with open_db_connection(str(db_file), base_dir=tmp_path) as conn:
            assert conn is not None
            rows = conn.execute("SELECT ticker FROM tickers").fetchall()
            assert rows == [("BHP.AX",)]
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE evil (x INT)")
