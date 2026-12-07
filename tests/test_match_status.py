import pytest

from src.etl.match_crawler import parse_match_page, upsert_match
from src.utils.match_status import HAS_RESULT_WHERE, UNPLAYED_WHERE, has_result, is_finished, sets_won
from tests.conftest import connect_seeded, match_page_with_sets


@pytest.mark.parametrize(
    "home, away, expected",
    [(3, 1, True), (None, 1, False), (3, None, False), (None, None, False), (float("nan"), 1.0, False)],
)
def test_has_result(home, away, expected):
    assert has_result(home, away) is expected


@pytest.mark.parametrize(
    "pairs, expected",
    [
        ([(5, 5)], False),
        ([(15, 14)], False),
        ([(25, 20), (25, 20), (10, 5)], False),
        ([(25, 20), (20, 25), (25, 20), (20, 25), (14, 13)], False),
        ([(25, 20), (20, 25), (25, 20), (20, 25), (14, 12)], False),
        ([(25, 20), (20, 25), (25, 20), (20, 25), (15, 13)], True),
        ([(25, 20), (25, 20), (26, 24)], True),
        ([(20, 25), (20, 25), (24, 25)], False),
        ([(25, 20), (25, 20), (24, 22)], False),
        ([(25, 20), (25, 20), (25, 20), (None, None), (None, None)], True),
        ([(None, None)] * 5, False),
    ],
)
def test_is_finished(pairs, expected):
    assert is_finished(pairs, is_golden_set=False) is expected


@pytest.mark.parametrize("pair, expected", [((13, 15), True), ((15, 8), True), ((14, 14), False)])
def test_is_finished_golden_set(pair, expected):
    assert is_finished([pair], is_golden_set=True) is expected


def test_sets_won_counts_only_finished_sets():
    assert sets_won([(25, 20), (20, 25), (25, 20), (10, 5)], is_golden_set=False) == (2, 1)


@pytest.fixture
def conn():
    conn = connect_seeded(":memory:")
    for game_id, h1, a1, hsw, asw in [(1, None, None, None, None), (2, None, None, None, None), (3, 25, 20, 3, 1)]:
        conn.execute(
            "INSERT INTO matches (game_id, gender, cup_id, match_date, home_team, away_team, "
            "home_set1, away_set1, home_sets_won, away_sets_won) VALUES (?, 'M', 21, '2025-12-01', 'A', 'B', ?, ?, ?, ?)",
            (game_id, h1, a1, hsw, asw),
        )
    in_progress = parse_match_page(match_page_with_sets([25, 15], [20, 14]), "game", 2)
    assert upsert_match(conn, in_progress) is False
    return conn


def _game_ids(conn, where):
    return [g for (g,) in conn.execute(f"SELECT game_id FROM matches WHERE {where} ORDER BY game_id")]


def test_unplayed_where_still_selects_in_progress(conn):
    assert _game_ids(conn, UNPLAYED_WHERE) == [1, 2]


def test_has_result_where_excludes_in_progress(conn):
    assert _game_ids(conn, HAS_RESULT_WHERE) == [3]
