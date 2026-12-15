import pytest

from tests.conftest import seed_player, seed_registration, seed_stat

MATCH_SQL = """
    INSERT INTO matches (game_id, gender, cup_id, match_date, home_team, away_team, home_team_id, away_team_id,
                         round_name)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, '例行賽 Week 1')
"""

MATCH_SQL_ROUND = """
    INSERT INTO matches (game_id, gender, cup_id, match_date, home_team, away_team, home_team_id, away_team_id,
                         round_name, home_sets_won, away_sets_won)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def stat(total_points):
    return (3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, total_points)


def build(conn):
    seed_player(conn, 1, "王小明")
    seed_player(conn, 2, "李大華")
    seed_player(conn, 3, "陳小美", gender="F")
    seed_registration(conn, 1, 1, 1, position="OH")
    seed_registration(conn, 2, 2, 2)
    seed_registration(conn, 3, 3, 4, gender="F")
    conn.execute(MATCH_SQL, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2))
    conn.execute(MATCH_SQL, (2, "M", 21, "2025-11-08", "雲林美津濃", "屏東台電", 2, 1))
    conn.execute(MATCH_SQL, (3, "M", 20, "2024-11-23", "屏東台電", "雲林美津濃", 1, 2))
    seed_stat(conn, 1, stat(12), "2025-11-01", "雲林美津濃")
    seed_stat(conn, 2, stat(7), "2025-11-01", "屏東台電")
    seed_stat(conn, 1, stat(8), "2025-11-08", "雲林美津濃")
    seed_stat(conn, 2, stat(9), "2025-11-08", "屏東台電")


def test_group_with_stats_has_summary_and_total_points_board(export_json):
    payload, _ = export_json(build, "leaders")
    entry = payload["leaders"][0]
    assert (entry["cup_id"], entry["group"], entry["games"], entry["through_date"]) == (21, "men", 2, "2025-11-08")
    assert [b["key"] for b in entry["boards"] if b["kind"] == "count"] == [
        "total_points", "attack_points", "block_points", "serve_points",
        "receive_excellent", "dig_excellent", "set_excellent"]
    board = entry["boards"][0]
    assert board["key"] == "total_points"
    assert [(r["rank"], r["name"], r["team_short"], r["value"]) for r in board["rows"]] == [
        (1, "王小明", "屏東台電", 20),
        (2, "李大華", "雲林美津濃", 16),
    ]
    assert board["rows"][0]["position"] == "OH"
    assert board["rows"][0]["title"] == "得分王"


def test_only_groups_with_stats_have_entries_men_before_women(export_json):
    def with_women(conn):
        build(conn)
        conn.execute(MATCH_SQL, (4, "F", 21, "2025-11-01", "高雄台電", "新北中纖", 4, 5))
        seed_stat(conn, 3, stat(5), "2025-11-01", "新北中纖")

    payload, _ = export_json(with_women, "leaders")
    assert [(e["cup_id"], e["group"]) for e in payload["leaders"]] == [(21, "men"), (21, "women")]
    assert payload["leaders"][1]["games"] == 1


def test_golden_set_rows_are_excluded_from_counts_rates_and_thresholds(export_json):
    """黃金決勝局統計列不進計數、比率，也不算進參賽次數。"""
    def build_golden(conn):
        seed_player(conn, 1, "王小明")
        seed_registration(conn, 1, 1, 1, position="OH")
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 1))
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2025-11-08", "雲林美津濃", "屏東台電", 2, 1, "例行賽 Week 2", 1, 3))
        # (sets, atk_tot, atk_pts, blk, srv_tot, srv_pts, rcv_tot, rcv_exc, dig_tot, dig_exc, set_tot, set_exc, pts)
        seed_stat(conn, 1, (3, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5), "2025-11-01", "雲林美津濃")
        seed_stat(conn, 1, (1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4), "2025-11-08", "雲林美津濃")
        seed_stat(conn, 1, (1, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6), "2025-11-08", "雲林美津濃", golden=1)

    payload, _ = export_json(build_golden, "leaders")
    boards = {b["key"]: b for b in payload["leaders"][0]["boards"]}
    assert boards["total_points"]["rows"][0]["value"] == 9
    assert boards["total_points"]["rows"][0]["breakdown"] == {"attack_points": 9, "block_points": 0, "serve_points": 0}
    assert boards["attack_points"]["rows"][0]["value"] == 9
    # 球隊已打 8 局，攻擊門檻 16 次；正規場次只有 14 次，含黃金決勝局才會是 20 次而跨過門檻
    assert boards["attack_success_rate"]["rows"] == []
    assert boards["points_per_game"]["rows"] == []


def test_golden_set_attempts_do_not_cross_the_floor(export_json):
    def build_golden(conn):
        seed_player(conn, 1, "王小明")
        seed_registration(conn, 1, 1, 1, position="OH")
        conn.execute(MATCH_SQL, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2))
        conn.execute(MATCH_SQL, (2, "M", 21, "2025-11-08", "雲林美津濃", "屏東台電", 2, 1))
        seed_stat(conn, 1, (None, 8, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4), "2025-11-01", "雲林美津濃")
        seed_stat(conn, 1, (None, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2), "2025-11-08", "雲林美津濃", golden=1)

    payload, _ = export_json(build_golden, "leaders")
    boards = {b["key"]: b for b in payload["leaders"][0]["boards"]}
    assert boards["attack_success_rate"]["rows"] == []


def test_rate_threshold_follows_each_teams_regular_sets(export_json):
    def build_sets(conn):
        seed_player(conn, 1, "王小明")
        seed_player(conn, 2, "李大華")
        seed_registration(conn, 1, 1, 1, position="OH")
        seed_registration(conn, 2, 2, 2, position="OH")
        seed_player(conn, 3, "陳大文")
        seed_registration(conn, 3, 3, 1, position="L", week="例行賽 Week 2", week_start="2025-11-08")
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 1))
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2025-11-08", "屏東台電", "臺北鳳凰", 1, 4, "例行賽 Week 2", 3, 1))
        seed_stat(conn, 1, (None, 15, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7), "2025-11-01", "雲林美津濃")
        seed_stat(conn, 2, (None, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5), "2025-11-01", "屏東台電")
        seed_stat(conn, 3, (None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), "2025-11-08", "臺北鳳凰")

    payload, _ = export_json(build_sets, "leaders")
    attack = next(b for b in payload["leaders"][0]["boards"] if b["key"] == "attack_success_rate")
    assert [r["player_id"] for r in attack["rows"]] == [2]
    assert attack["threshold"] == "門檻：攻擊次數達所屬球隊已打局數 × 2，季初至少 10 次（目前 10 到 16 次）"


def test_blocks_per_set_board_exists_for_official_source_season(export_json):
    def build_blocks(conn):
        seed_player(conn, 1, "王小明")
        seed_registration(conn, 1, 1, 1, position="MB")
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 1))
        seed_stat(conn, 1, (None, 20, 8, 3, 10, 2, 12, 6, 0, 0, 0, 0, 13), "2025-11-01", "雲林美津濃")

    payload, _ = export_json(build_blocks, "leaders")
    rate_boards = [b for b in payload["leaders"][0]["boards"] if b["kind"] == "rate"]
    assert [b["key"] for b in rate_boards] == [
        "attack_success_rate", "serve_point_rate", "receive_excellent_rate", "dig_excellent_rate",
        "set_excellent_rate", "points_per_game", "points_per_set", "attack_points_per_set",
        "blocks_per_set", "serve_points_per_set", "receive_excellent_per_set",
    ]
    by_key = {b["key"]: b for b in rate_boards}
    assert [(r["value"], r["numerator"], r["denominator"]) for r in by_key["points_per_set"]["rows"]] == [(3.25, 13, 4)]
    assert [(r["value"], r["numerator"], r["denominator"]) for r in by_key["attack_points_per_set"]["rows"]] == [(2.0, 8, 4)]
    assert [(r["value"], r["numerator"], r["denominator"]) for r in by_key["blocks_per_set"]["rows"]] == [(0.75, 3, 4)]
    assert [(r["value"], r["numerator"], r["denominator"]) for r in by_key["serve_points_per_set"]["rows"]] == [(0.5, 2, 4)]
    assert [(r["value"], r["numerator"], r["denominator"]) for r in by_key["receive_excellent_per_set"]["rows"]] == [(1.5, 6, 4)]


def test_each_group_has_four_volume_rates_without_golden_set_rows(export_json):
    def build_volume(conn):
        seed_player(conn, 1, "王小明")
        seed_player(conn, 2, "陳小美", gender="F")
        seed_registration(conn, 1, 1, 1, position="S")
        seed_registration(conn, 2, 2, 4, gender="F", position="OH")
        conn.execute(MATCH_SQL, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2))
        conn.execute(MATCH_SQL, (2, "F", 21, "2025-11-01", "高雄台電", "新北中纖", 4, 5))
        # (sets, atk_tot, atk_pts, blk, srv_tot, srv_pts, rcv_tot, rcv_exc, dig_tot, dig_exc, set_tot, set_exc, pts)
        seed_stat(conn, 1, (5, 20, 10, 0, 0, 0, 10, 4, 10, 5, 30, 12, 10), "2025-11-01", "雲林美津濃")
        seed_stat(conn, 1, (1, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10), "2025-11-01", "雲林美津濃", golden=1)
        seed_stat(conn, 2, (5, 30, 12, 0, 0, 0, 10, 6, 10, 2, 20, 10, 12), "2025-11-01", "新北中纖")

    payload, _ = export_json(build_volume, "leaders")
    men, women = payload["leaders"]
    assert [v["key"] for v in men["volume_rates"]] == [
        "attack_success_rate", "receive_excellent_rate", "dig_excellent_rate", "set_excellent_rate"]
    assert men["volume_rates"][0] == {
        "key": "attack_success_rate", "median_count": 20, "median_rate": 50.0,
        "points": [{"player_id": 1, "name": "王小明", "team_id": 1, "team_short": "屏東台電", "position": "S",
                    "count": 20, "rate": 50.0}],
    }
    assert [(p["player_id"], p["position"]) for p in women["volume_rates"][0]["points"]] == [(2, "OH")]
    assert women["volume_rates"][3]["points"] == []


def test_leaders_only_count_regular_season_and_expose_scope(export_json):
    def build_round(conn):
        seed_player(conn, 1, "甲")
        seed_registration(conn, 1, 1, 1)
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 1))
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2026-03-01", "屏東台電", "雲林美津濃", 1, 2, "總決賽 Week 19", 3, 0))
        seed_stat(conn, 1, (3, 20, 9, 2, 10, 1, 0, 0, 0, 0, 0, 0, 12), "2025-11-01", "雲林美津濃")
        seed_stat(conn, 1, (3, 35, 25, 3, 12, 2, 0, 0, 0, 0, 0, 0, 30), "2026-03-01", "雲林美津濃")

    payload, _ = export_json(build_round, "leaders")
    scope = payload["leaders"][0]
    assert scope["scope"] == "regular" and scope["games"] == 1 and scope["through_date"] == "2025-11-01"
    total = next(b for b in scope["boards"] if b["key"] == "total_points")
    assert total["rows"][0]["value"] == 12
    assert total["rows"][0]["breakdown"] == {"attack_points": 9, "block_points": 2, "serve_points": 1}


def test_playoff_only_player_is_absent(export_json):
    def build_round(conn):
        seed_player(conn, 1, "甲")
        seed_player(conn, 2, "乙")
        seed_registration(conn, 1, 1, 1)
        seed_registration(conn, 2, 2, 2)
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 1))
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2026-03-01", "屏東台電", "雲林美津濃", 1, 2, "總決賽 Week 19", 3, 0))
        seed_stat(conn, 1, stat(12), "2025-11-01", "雲林美津濃")
        seed_stat(conn, 2, stat(30), "2026-03-01", "屏東台電")

    payload, _ = export_json(build_round, "leaders")
    scope = payload["leaders"][0]
    assert scope["games"] == 1
    names = {r["name"] for b in scope["boards"] for r in b["rows"]}
    assert names == {"甲"}


ATTACK = (None, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5)
SHORT_ATTACK = (None, 9, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6)


def build_makeup(conn, second_match=None):
    seed_player(conn, 1, "王小明")
    seed_player(conn, 2, "李大華")
    seed_registration(conn, 1, 1, 1, position="OH")
    seed_registration(conn, 2, 2, 2, position="OH")
    conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 0))
    if second_match is not None:
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2025-11-08", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 2", *second_match))
    seed_stat(conn, 1, ATTACK, "2025-11-01", "雲林美津濃")
    seed_stat(conn, 2, SHORT_ATTACK, "2025-11-01", "屏東台電")


def makeup_flags(payload):
    return [r["makeup"] for b in payload["leaders"][0]["boards"] for r in b["rows"]]


@pytest.mark.parametrize("second_match", [(None, None), (3, 0)])
def test_makeup_is_absent_when_a_regular_match_has_no_score_or_no_stats(export_json, second_match):
    payload, _ = export_json(lambda conn: build_makeup(conn, second_match), "leaders")
    assert not any(makeup_flags(payload))


def test_makeup_is_present_when_regular_season_is_complete(export_json):
    payload, _ = export_json(lambda conn: build_makeup(conn), "leaders")
    attack = next(b for b in payload["leaders"][0]["boards"] if b["key"] == "attack_success_rate")
    assert [(r["player_id"], r["makeup"]) for r in attack["rows"]] == [(2, True), (1, False)]


def test_scored_match_without_stats_does_not_count_toward_team_sets(export_json):
    def build(conn):
        seed_player(conn, 1, "王小明")
        seed_registration(conn, 1, 1, 1, position="OH")
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 1", 3, 2))
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2025-11-08", "屏東台電", "雲林美津濃", 1, 2, "例行賽 Week 2", 3, 2))
        seed_stat(conn, 1, ATTACK, "2025-11-01", "雲林美津濃")

    payload, _ = export_json(build, "leaders")
    attack = next(b for b in payload["leaders"][0]["boards"] if b["key"] == "attack_success_rate")
    assert attack["threshold"] == "門檻：攻擊次數達所屬球隊已打局數 × 2（目前 10 次）"


def test_shared_team_id_counts_sets_per_gender(export_json):
    def build(conn):
        seed_player(conn, 1, "王小明")
        seed_player(conn, 2, "陳小美", gender="F")
        seed_registration(conn, 1, 1, 4, position="OH")
        seed_registration(conn, 2, 2, 4, gender="F", position="OH")
        conn.execute(MATCH_SQL_ROUND, (1, "M", 21, "2025-11-01", "臺北鳳凰", "屏東台電", 4, 1, "例行賽 Week 1", 3, 1))
        conn.execute(MATCH_SQL_ROUND, (2, "M", 21, "2025-11-08", "臺北鳳凰", "屏東台電", 4, 1, "例行賽 Week 2", 3, 1))
        conn.execute(MATCH_SQL_ROUND, (3, "F", 21, "2025-11-01", "高雄台電", "新北中纖", 4, 5, "例行賽 Week 1", 3, 0))
        seed_stat(conn, 1, ATTACK, "2025-11-01", "屏東台電")
        seed_stat(conn, 1, ATTACK, "2025-11-08", "屏東台電")
        seed_stat(conn, 2, ATTACK, "2025-11-01", "新北中纖")

    payload, _ = export_json(build, "leaders")
    men, women = [next(b for b in e["boards"] if b["key"] == "attack_success_rate")["threshold"]
                  for e in payload["leaders"]]
    assert "目前 16 次" in men
    assert "目前 10 次" in women
