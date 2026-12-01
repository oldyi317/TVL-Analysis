import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from src.etl import match_crawler
from src.utils.db_config import get_connection
from tests.conftest import connect_seeded, http_error

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rescan(fake_official_site, tmp_db_path, pages):
    connect_seeded(tmp_db_path).close()
    fake_official_site({match_crawler.BASE_URL + path: page for path, page in pages.items()})
    with patch("src.etl.match_crawler.get_connection", lambda: get_connection(db_path=tmp_db_path)):
        match_crawler.main(["--range-start", "301", "--range-end", "302", "--delay", "0"])


def _stored_matches(tmp_db_path) -> int:
    conn = sqlite3.connect(tmp_db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    finally:
        conn.close()


@pytest.fixture
def played_page():
    return (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")


def test_rescan_stores_scores_from_pages_that_respond_200(fake_official_site, tmp_db_path, played_page):
    _rescan(fake_official_site, tmp_db_path, {"/game/301": played_page, "/wgame/301": "<html></html>"})

    assert _stored_matches(tmp_db_path) == 1


def test_rescan_reports_pages_requested(fake_official_site, tmp_db_path, capsys, played_page):
    _rescan(fake_official_site, tmp_db_path, {"/game/301": played_page, "/wgame/301": "<html></html>"})

    assert "本次請求：2 頁" in capsys.readouterr().out


def test_rescan_blocked_by_403_fails_and_stores_nothing(fake_official_site, tmp_db_path, played_page):
    blocked = http_error(403, match_crawler.BASE_URL + "/wgame/301")

    with pytest.raises(requests.HTTPError):
        _rescan(fake_official_site, tmp_db_path, {"/game/301": played_page, "/wgame/301": blocked})

    assert _stored_matches(tmp_db_path) == 0
