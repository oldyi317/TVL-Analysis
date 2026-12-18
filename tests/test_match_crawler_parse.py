from pathlib import Path

import pytest

from src.etl.match_crawler import parse_match_page
from src.etl.match_crawler import read_match_page_state
from tests.conftest import match_page_with_sets

FIXTURES = Path(__file__).parent / "fixtures"


def test_played_match_scores():
    html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")
    match = parse_match_page(html, "game", 301)
    assert (match["home_team"], match["away_team"]) == ("屏東台電男排", "雲林美津濃")
    assert [match[f"home_set{i}"] for i in range(1, 6)] == [25, 25, 25, None, None]
    assert [match[f"away_set{i}"] for i in range(1, 6)] == [20, 20, 20, None, None]
    assert (match["home_total"], match["away_total"]) == (75, 60)
    assert (match["home_sets_won"], match["away_sets_won"]) == (3, 0)


# 官網 Total 欄只加打完的局，最後一分剛出現時還沒加進最後一局；每日更新照官網那一格寫，下一次執行重抓時改正（#395、#398）。
def test_last_point_keeps_official_totals():
    html = (FIXTURES / "match_pages/wgame_294_last_point.html").read_text(encoding="utf-8")
    match = parse_match_page(html, "wgame", 294)
    assert [match[f"home_set{i}"] for i in range(1, 6)] == [25, 27, 25, None, None]
    assert [match[f"away_set{i}"] for i in range(1, 6)] == [19, 25, 17, None, None]
    assert (match["home_sets_won"], match["away_sets_won"]) == (3, 0)
    assert (match["home_total"], match["away_total"]) == (52, 44)


def test_unplayed_match_keeps_empty_scores():
    html = (FIXTURES / "match_game_unplayed_sample.html").read_text(encoding="utf-8")
    match = parse_match_page(html, "game", 301)
    assert (match["match_date"], match["start_time"]) == ("2025-12-01", "16:30")
    for side in ("home", "away"):
        assert [match[f"{side}_set{i}"] for i in range(1, 6)] == [None] * 5
        assert match[f"{side}_total"] is None
        assert match[f"{side}_sets_won"] is None


def _score_fields(match) -> list:
    return [match[f"{side}_{col}"] for side in ("home", "away") for col in ("set1", "set2", "set3", "set4", "set5", "total", "sets_won")]


@pytest.mark.parametrize(
    "home_sets, away_sets, golden",
    [
        ([5], [5], False),
        ([15], [14], False),
        ([16], [18], False),
        ([25], [20], False),
        ([25, 25, 10], [20, 20, 5], False),
        ([25, 20, 25, 20, 14], [20, 25, 20, 25, 13], False),
        ([14], [14], True),
    ],
)
def test_unfinished_match_writes_no_scores(home_sets, away_sets, golden):
    match = parse_match_page(match_page_with_sets(home_sets, away_sets, golden), "game", 301)
    assert (match["match_date"], match["home_team"], match["away_team"]) == ("2025-12-01", "屏東台電男排", "雲林美津濃")
    assert _score_fields(match) == [None] * 14


@pytest.mark.parametrize(
    "home_sets, away_sets, golden, sets_won",
    [
        ([25, 25, 25], [20, 20, 20], False, (3, 0)),
        ([25, 20, 25, 25], [20, 25, 20, 20], False, (3, 1)),
        ([25, 20, 25, 20, 13], [20, 25, 20, 25, 15], False, (2, 3)),
        ([15], [8], True, (1, 0)),
    ],
)
def test_finished_match_scores_written_as_is(home_sets, away_sets, golden, sets_won):
    match = parse_match_page(match_page_with_sets(home_sets, away_sets, golden), "game", 301)
    pad = [None] * (5 - len(home_sets))
    assert _score_fields(match) == [
        *home_sets, *pad, sum(home_sets), sets_won[0],
        *away_sets, *pad, sum(away_sets), sets_won[1],
    ]


def test_missing_score_table():
    assert parse_match_page("<html></html>", "game", 301) is None


def test_womens_prefix_sets_gender():
    html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")
    assert parse_match_page(html, "wgame", 301)["gender"] == "F"


@pytest.mark.parametrize(
    "html",
    [
        "<html></html>",
        '<table class="match_table"><tr><th>隊伍</th></tr><tr><td>主隊</td></tr></table>',
        '<table class="match_table"><tr><th>隊伍</th></tr><tr><td></td><td>25</td></tr><tr><td>客隊</td><td>20</td></tr></table>',
        '<table class="match_table"><tr><th>隊伍</th></tr><tr><td>主隊</td><td>25</td></tr><tr><td></td><td>20</td></tr></table>',
        '<table class="match_table"><tr><th>隊伍</th></tr><tr><td>主隊</td><td>25</td></tr><tr></tr></table>',
    ],
)
def test_read_match_page_state_invalid_table_returns_none(html):
    assert read_match_page_state(html) is None
