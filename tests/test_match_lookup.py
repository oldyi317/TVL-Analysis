import pytest

from src.utils.match_lookup import Match, MatchLookup, Unmatched
from tests.conftest import STAT_COLUMNS, connect_seeded, seed_player, seed_registration, seed_stat


@pytest.fixture
def conn():
    db = connect_seeded(":memory:")
    seed_player(db, 1, "甲")
    seed_registration(db, 1, 1, 1)
    yield db
    db.close()


def stat(conn, opponent="雲林美津濃", golden=0):
    seed_stat(conn, 1, [0] * len(STAT_COLUMNS), opponent=opponent, golden=golden)
    return conn.execute("SELECT last_insert_rowid()").fetchone()[0]


def match(conn, game_id=101, home=1, away=2, golden=0, sets=(2, 1), round_name="例行賽 Week 1"):
    conn.execute(
        """
        INSERT INTO matches (cup_id, game_id, gender, match_date, home_team, away_team, home_team_id,
                             away_team_id, is_golden_set, round_name, home_sets_won, away_sets_won,
                             home_set1, away_set1, home_set2, away_set2, home_set3, away_set3)
        VALUES (21, ?, 'M', '2025-11-01', ?, ?, ?, ?, ?, ?, ?, ?, 25, 20, 18, 25, 15, 10)
        """,
        (game_id, str(home), str(away), home, away, golden, round_name, *sets),
    )


def test_match_and_scores(conn):
    stat_id = stat(conn)
    match(conn)
    result = MatchLookup.load(conn).of_stat(stat_id)
    assert result == Match(21, 101, "M", "2025-11-01", 1, 2, "例行賽 Week 1", 3, 58, 55)
    assert result.opponent_of(1) == 2
    assert result.opponent_of(2) == 1


def test_reversed_home_and_away(conn):
    stat_id = stat(conn)
    match(conn, home=2, away=1)
    assert MatchLookup.load(conn).of_stat(stat_id).game_id == 101


def test_golden_stat_matches_parent_only(conn):
    stat_id = stat(conn, golden=1)
    match(conn)
    match(conn, game_id=901, golden=1)
    assert MatchLookup.load(conn).of_stat(stat_id).game_id == 101


@pytest.mark.parametrize(("opponent", "reason"), [
    ("未知球隊", "對手隊名無法解析"),
    ("臺北鯨華", "對手組別與登錄組別不符"),
    ("2", "對手隊名無法解析"),
])
def test_unusable_opponent(conn, opponent, reason):
    stat_id = stat(conn, opponent)
    match(conn)
    assert MatchLookup.load(conn).of_stat(stat_id) == Unmatched(reason, 0, None)


@pytest.mark.parametrize("count", [0, 2])
def test_no_unique_match(conn, count):
    stat_id = stat(conn)
    for i in range(count):
        match(conn, game_id=101 + i)
    assert MatchLookup.load(conn).of_stat(stat_id) == Unmatched(f"對不回賽事（符合 {count} 場）", count, 2)


@pytest.mark.parametrize("sets", [(None, 1), (2, None)])
def test_missing_sets(conn, sets):
    stat_id = stat(conn)
    match(conn, sets=sets)
    assert MatchLookup.load(conn).of_stat(stat_id).sets is None


@pytest.mark.parametrize(("round_name", "regular"), [("例行賽 Week 1", True), ("非例行賽", False), (None, False)])
def test_regular_round(conn, round_name, regular):
    stat_id = stat(conn)
    match(conn, round_name=round_name)
    assert MatchLookup.load(conn).of_stat(stat_id).is_regular is regular


def test_unknown_stat_id(conn):
    with pytest.raises(KeyError):
        MatchLookup.load(conn).of_stat(42)
