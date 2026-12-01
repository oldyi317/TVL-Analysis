import logging
import time
from pathlib import Path

import pandas as pd
import pytest
import requests

from src.etl import crawler, match_crawler, match_stats_writer, schedule_crawler
from src.etl.official_box_score import parse_box_score
from src.utils.constants import TVL_BASE_URL
from src.utils.db_config import get_connection
from tests.conftest import connect_seeded

FIXTURES = Path(__file__).resolve().parent / "fixtures"
_BOX_SCORE_GAMES = {
    ("F", 281): ("2026-10-24", "臺北鯨華", "高雄台電", 3, 4, 3, 1, 92, 89),
    ("M", 331): ("2026-10-25", "龍邁建設", "雲林美津濃", 5, 2, 0, 3, 56, 75),
}


def _response(status_code: int, text: str = "", url: str = "") -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.url = url
    response._content = text.encode("utf-8")
    return response


def _seed_unplayed(conn, game_id: int, gender: str, cup_id: int, match_date: str, home: str, away: str) -> None:
    conn.execute(
        """
        INSERT INTO matches (game_id, gender, cup_id, match_date, home_team, away_team)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (game_id, gender, cup_id, match_date, home, away),
    )


def _match_scores(db_path: Path, game_id: int, gender: str) -> tuple:
    conn = get_connection(db_path=db_path)
    try:
        return conn.execute(
            "SELECT home_set1, away_set1, home_total, away_total, home_sets_won, away_sets_won "
            "FROM matches WHERE game_id = ? AND gender = ?",
            (game_id, gender),
        ).fetchone()
    finally:
        conn.close()


def _box_score_html(gender: str, game_id: int) -> str:
    prefix = "wgame" if gender == "F" else "game"
    return (FIXTURES / f"boxscore_{prefix}_{game_id}.html").read_text(encoding="utf-8")


def _seed_box_score_candidate(conn, gender: str, game_id: int) -> None:
    match_date, home, away, home_id, away_id, hs, aws, ht, at = _BOX_SCORE_GAMES[(gender, game_id)]
    conn.execute(
        """
        INSERT INTO matches (game_id, gender, cup_id, match_date, round_name, is_golden_set,
                             home_team, away_team, home_team_id, away_team_id,
                             home_sets_won, away_sets_won, home_total, away_total)
        VALUES (?, ?, 22, ?, '例行賽 Week 1', 0, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (game_id, gender, match_date, home, away, home_id, away_id, hs, aws, ht, at),
    )
    teams = parse_box_score(_box_score_html(gender, game_id))["teams"]
    for team, team_id in zip(teams, (home_id, away_id)):
        for p in team["players"]:
            pid = conn.execute(
                "INSERT INTO players (name, gender) VALUES (?, ?)",
                (p["name"], gender),
            ).lastrowid
            conn.execute(
                "INSERT INTO season_rosters (player_id, team_id, gender, cup_id, jersey_number, position) "
                "VALUES (?, ?, ?, 22, ?, ?)",
                (pid, team_id, gender, p["jersey_number"], p["position"]),
            )


def test_crawler_fetch_page_connection_error_returns_none_and_logs_error(monkeypatch, caplog):
    target_url = f"{TVL_BASE_URL}/team/1"

    def fake_get(url, headers=None, timeout=None):
        raise requests.ConnectionError("connection failed")

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.ERROR):
        result = crawler.fetch_page(target_url)

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "無法取得頁面" in errors[0].message
    assert target_url in errors[0].message


def test_crawler_fetch_page_403_returns_none_and_logs_error(monkeypatch, caplog):
    target_url = f"{TVL_BASE_URL}/team/1"

    def fake_get(url, headers=None, timeout=None):
        return _response(403, url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.ERROR):
        result = crawler.fetch_page(target_url)

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "無法取得頁面" in errors[0].message
    assert target_url in errors[0].message
    assert "403" in errors[0].message


def test_crawler_fetch_page_allow_404_returns_none_without_error(monkeypatch, caplog):
    target_url = f"{TVL_BASE_URL}/team/1"

    def fake_get(url, headers=None, timeout=None):
        return _response(404, url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.WARNING):
        result = crawler.fetch_page(target_url, allow_404=True)

    assert result is None
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_crawler_fetch_page_404_without_allow_logs_error(monkeypatch, caplog):
    target_url = f"{TVL_BASE_URL}/team/1"

    def fake_get(url, headers=None, timeout=None):
        return _response(404, url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.ERROR):
        result = crawler.fetch_page(target_url)

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "無法取得頁面" in errors[0].message
    assert target_url in errors[0].message
    assert "404" in errors[0].message


def test_crawler_fetch_page_allow_404_still_logs_error_on_500(monkeypatch, caplog):
    target_url = f"{TVL_BASE_URL}/team/1"

    def fake_get(url, headers=None, timeout=None):
        return _response(500, url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.ERROR):
        result = crawler.fetch_page(target_url, allow_404=True)

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "無法取得頁面" in errors[0].message
    assert target_url in errors[0].message
    assert "500" in errors[0].message


def test_crawler_main_all_60_pages_fail_exits_1_without_writing_csv(monkeypatch, caplog):
    requested: list[str] = []

    def fake_get(url, headers=None, timeout=None):
        requested.append(url)
        raise requests.ConnectionError("unreachable")

    def fail_to_csv(*args, **kwargs):
        pytest.fail("不應寫出 CSV")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_to_csv)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as exc_info:
            crawler.main()

    assert exc_info.value.code == 1
    assert len(requested) == 60
    assert any(r.levelno == logging.ERROR and "未取得任何球員資料" in r.message for r in caplog.records)


def test_crawler_scrape_team_roster_empty_page_returns_empty_df_without_error(monkeypatch, caplog):
    def fake_get(url, headers=None, timeout=None):
        return _response(200, "<html><head><title>空頁</title></head><body></body></html>", url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.WARNING):
        df = crawler.scrape_team_roster(1, prefix="team")

    assert isinstance(df, pd.DataFrame) and df.empty
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("status_code", [403, 500])
def test_schedule_scrape_pages_men_http_error_skips_men_and_writes_women(
    monkeypatch, tmp_db_path, caplog, status_code
):
    women_pages = {
        "/wschedule": (FIXTURES / "wschedule_2026-10-15.html").read_text(encoding="utf-8"),
        "/wschedule/115": (FIXTURES / "wschedule_115_2026-10-15.html").read_text(encoding="utf-8"),
    }

    def fake_get(url, headers=None, timeout=None):
        path = url.removeprefix(TVL_BASE_URL)
        if path == "/schedule":
            return _response(status_code, url=url)
        return _response(200, women_pages[path], url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    conn = connect_seeded(tmp_db_path)
    try:
        with caplog.at_level(logging.ERROR):
            result = schedule_crawler.scrape_schedule_pages(conn)

        men_count = conn.execute("SELECT COUNT(*) FROM matches WHERE gender = 'M'").fetchone()[0]
        women_count = conn.execute("SELECT COUNT(*) FROM matches WHERE gender = 'F'").fetchone()[0]
    finally:
        conn.close()

    assert result["M"] == {"parsed": 0, "on_page": 0, "inserted": 0, "updated": 0}
    assert result["F"] == {"parsed": 57, "on_page": 57, "inserted": 57, "updated": 0}
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "整頁跳過" in errors[0].message
    assert f"{TVL_BASE_URL}/schedule" in errors[0].message
    assert str(status_code) in errors[0].message
    assert men_count == 0
    assert women_count == 57


def test_schedule_main_both_genders_403_exits_cleanly_with_no_rows(monkeypatch, tmp_db_path, caplog):
    connect_seeded(tmp_db_path).close()

    def fake_get(url, headers=None, timeout=None):
        return _response(403, url=url)

    monkeypatch.setattr(schedule_crawler, "get_connection", lambda: get_connection(db_path=tmp_db_path))
    monkeypatch.setattr(requests, "get", fake_get)

    with caplog.at_level(logging.ERROR):
        result = schedule_crawler.main()

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 2
    assert all("整頁跳過" in r.message and "403" in r.message for r in errors)
    conn = get_connection(db_path=tmp_db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 0
    finally:
        conn.close()


def test_match_scrape_page_connection_error_returns_none_and_logs_error(monkeypatch, caplog):
    def fake_get(url, headers=None, timeout=None):
        raise requests.ConnectionError("connection reset")

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.ERROR):
        result = match_crawler.scrape_match_page("game", 301)

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "無法取得" in errors[0].message
    assert f"{TVL_BASE_URL}/game/301" in errors[0].message


def test_match_scrape_page_500_raises_http_error(monkeypatch, caplog):
    def fake_get(url, headers=None, timeout=None):
        return _response(500, url=url)

    monkeypatch.setattr(requests, "get", fake_get)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(requests.HTTPError) as exc_info:
            match_crawler.scrape_match_page("game", 301)

    assert exc_info.value.response.status_code == 500
    assert not [r for r in caplog.records if r.levelno == logging.ERROR]


def test_match_by_date_connection_error_skips_first_and_commits_second(monkeypatch, tmp_db_path, caplog):
    conn = connect_seeded(tmp_db_path)
    _seed_unplayed(conn, 341, "M", 22, "2026-11-15", "屏東台電男排", "雲林美津濃")
    _seed_unplayed(conn, 342, "M", 22, "2026-11-15", "屏東台電男排", "雲林美津濃")
    conn.commit()
    conn.close()

    sample_html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")

    def fake_get(url, headers=None, timeout=None):
        if url.endswith("/game/341"):
            raise requests.ConnectionError("timeout")
        return _response(200, sample_html, url=url)

    monkeypatch.setattr(match_crawler, "get_connection", lambda: get_connection(db_path=tmp_db_path))
    monkeypatch.setattr(requests, "get", fake_get)

    with caplog.at_level(logging.WARNING):
        stats = match_crawler.scrape_matches_by_date("2026-11-15", delay=0)

    assert stats["skipped"] == 1
    assert stats["updated"] == 1
    assert stats["requested"] == 2
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(errors) == 1
    assert "無法取得" in errors[0].message and "/game/341" in errors[0].message
    assert len(warnings) == 1
    assert "未取得比分，略過" in warnings[0].message
    assert _match_scores(tmp_db_path, 341, "M") == (None, None, None, None, None, None)
    assert _match_scores(tmp_db_path, 342, "M") == (25, 20, 75, 60, 3, 0)


def test_match_by_date_500_raises_and_leaves_db_unchanged(monkeypatch, tmp_db_path, caplog):
    conn = connect_seeded(tmp_db_path)
    _seed_unplayed(conn, 341, "M", 22, "2026-11-15", "屏東台電男排", "雲林美津濃")
    _seed_unplayed(conn, 342, "M", 22, "2026-11-15", "屏東台電男排", "雲林美津濃")
    conn.commit()
    before = conn.execute("SELECT * FROM matches ORDER BY match_id").fetchall()
    conn.close()

    sample_html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")

    def fake_get(url, headers=None, timeout=None):
        if url.endswith("/game/342"):
            return _response(500, url=url)
        return _response(200, sample_html, url=url)

    monkeypatch.setattr(match_crawler, "get_connection", lambda: get_connection(db_path=tmp_db_path))
    monkeypatch.setattr(requests, "get", fake_get)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(requests.HTTPError) as exc_info:
            match_crawler.scrape_matches_by_date("2026-11-15", delay=0)

    assert exc_info.value.response.status_code == 500
    assert not [r for r in caplog.records if r.levelno == logging.ERROR]
    conn = get_connection(db_path=tmp_db_path)
    try:
        after = conn.execute("SELECT * FROM matches ORDER BY match_id").fetchall()
    finally:
        conn.close()
    assert after == before


def test_match_scrape_all_connection_error_treated_as_empty_and_continues(monkeypatch, tmp_db_path, caplog):
    connect_seeded(tmp_db_path).close()
    sample_html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")

    def fake_get(url, headers=None, timeout=None):
        if url.endswith("/game/302"):
            raise requests.ConnectionError("reset")
        return _response(200, sample_html, url=url)

    monkeypatch.setattr(match_crawler, "get_connection", lambda: get_connection(db_path=tmp_db_path))
    monkeypatch.setattr(requests, "get", fake_get)

    with caplog.at_level(logging.ERROR):
        stats = match_crawler.scrape_all_matches(prefixes=["game"], id_range=range(301, 304), delay=0)

    assert stats["requested"] == 3
    assert stats["inserted"] == 2
    assert stats["total"] == 2
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "無法取得" in errors[0].message and "/game/302" in errors[0].message
    conn = get_connection(db_path=tmp_db_path)
    try:
        rows = conn.execute("SELECT game_id, home_sets_won, away_sets_won FROM matches ORDER BY game_id").fetchall()
    finally:
        conn.close()
    assert rows == [(301, 3, 0), (303, 3, 0)]


@pytest.mark.parametrize("failure", ["connection_error", "http_403"])
def test_match_stats_writer_main_fetch_failure_skips_first_and_writes_second(
    monkeypatch, tmp_db_path, caplog, failure
):
    conn = connect_seeded(tmp_db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    _seed_box_score_candidate(conn, "F", 281)
    _seed_box_score_candidate(conn, "M", 331)
    conn.commit()
    conn.close()

    men_html = _box_score_html("M", 331)

    def fake_get(url, headers=None, timeout=None):
        if url.endswith("/wgame/281"):
            if failure == "connection_error":
                raise requests.ConnectionError("connection dropped")
            return _response(403, url=url)
        return _response(200, men_html, url=url)

    monkeypatch.setattr(match_stats_writer, "get_connection", lambda: get_connection(db_path=tmp_db_path))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(requests, "get", fake_get)

    with caplog.at_level(logging.ERROR):
        exit_code = match_stats_writer.main([])

    assert exit_code == 1
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    expected_detail = "connection dropped" if failure == "connection_error" else "403"
    assert "[F/281]" in errors[0].message
    assert "整場不寫" in errors[0].message
    assert expected_detail in errors[0].message

    conn = get_connection(db_path=tmp_db_path)
    try:
        women_stats = conn.execute(
            "SELECT COUNT(*) FROM player_match_stats s "
            "JOIN roster_registrations r ON r.registration_id = s.registration_id "
            "WHERE r.gender = 'F'"
        ).fetchone()[0]
        women_regs = conn.execute("SELECT COUNT(*) FROM roster_registrations WHERE gender = 'F'").fetchone()[0]
        men_stats = conn.execute(
            "SELECT COUNT(*) FROM player_match_stats s "
            "JOIN roster_registrations r ON r.registration_id = s.registration_id "
            "WHERE r.gender = 'M'"
        ).fetchone()[0]
        men_regs = conn.execute("SELECT COUNT(*) FROM roster_registrations WHERE gender = 'M'").fetchone()[0]
    finally:
        conn.close()

    assert women_stats == 0
    assert women_regs == 0
    assert men_stats == 25
    assert men_regs == 28


def test_network_guard_blocks_real_requests(block_network_requests):
    with pytest.raises(RuntimeError, match="測試不得連外") as exc_info:
        requests.get("https://tvl.ctvba.org.tw/")

    assert "https://tvl.ctvba.org.tw/" in str(exc_info.value)
    assert block_network_requests == ["https://tvl.ctvba.org.tw/"]
    block_network_requests.clear()
