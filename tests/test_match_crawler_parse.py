from pathlib import Path

from src.etl.match_crawler import parse_match_page

FIXTURES = Path(__file__).parent / "fixtures"


def test_played_match_scores():
    html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")
    match = parse_match_page(html, "game", 301)
    assert (match["home_team"], match["away_team"]) == ("屏東台電男排", "雲林美津濃")
    assert [match[f"home_set{i}"] for i in range(1, 6)] == [25, 25, 25, None, None]
    assert [match[f"away_set{i}"] for i in range(1, 6)] == [20, 20, 20, None, None]
    assert (match["home_total"], match["away_total"]) == (75, 60)
    assert (match["home_sets_won"], match["away_sets_won"]) == (3, 0)


def test_unplayed_match_keeps_empty_scores():
    html = (FIXTURES / "match_game_unplayed_sample.html").read_text(encoding="utf-8")
    match = parse_match_page(html, "game", 301)
    assert (match["match_date"], match["start_time"]) == ("2025-12-01", "16:30")
    for side in ("home", "away"):
        assert [match[f"{side}_set{i}"] for i in range(1, 6)] == [None] * 5
        assert match[f"{side}_total"] is None
        assert match[f"{side}_sets_won"] is None


def test_missing_score_table():
    assert parse_match_page("<html></html>", "game", 301) is None


def test_womens_prefix_sets_gender():
    html = (FIXTURES / "match_game_sample.html").read_text(encoding="utf-8")
    assert parse_match_page(html, "wgame", 301)["gender"] == "F"
