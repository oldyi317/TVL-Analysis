import pytest

from tests.conftest import seed_player, seed_registration, seed_stat

MATCH_SQL = """
    INSERT INTO matches (game_id, gender, cup_id, match_date, is_golden_set, home_team, away_team,
                         home_team_id, away_team_id, home_set1, home_set2, home_set3, home_set4,
                         away_set1, away_set2, away_set3, away_set4, home_sets_won, away_sets_won)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
THREE_SETS = (25, 25, 25, None, 20, 22, 23, None)
FOUR_SETS = (25, 25, 20, 25, 10, 12, 25, 15)


def match(conn, game_id, home, away, sets=THREE_SETS, gender="M", cup_id=21, date="2025-11-01", golden=0):
    (home_name, home_id), (away_name, away_id) = home, away
    pairs = [(h, a) for h, a in zip(sets[:4], sets[4:]) if h is not None and a is not None]
    home_won = sum(h > a for h, a in pairs) if pairs else None
    away_won = sum(a > h for h, a in pairs) if pairs else None
    conn.execute(
        MATCH_SQL,
        (game_id, gender, cup_id, date, golden, home_name, away_name, home_id, away_id, *sets, home_won, away_won),
    )


def stat(attack=(0, 0), block=0, serve=(0, 0), receive=(0, 0), dig=(0, 0), sets=(0, 0), sets_played=3):
    return (sets_played, attack[1], attack[0], block, serve[1], serve[0], receive[1], receive[0],
            dig[1], dig[0], sets[1], sets[0], 0)


PHOENIX, TAIPOWER, MIZUNO, LONGMAI = (("臺北鳳凰", 4), ("屏東台電", 1), ("雲林美津濃", 2), ("龍邁建設", 5))
KAOHSIUNG, JINGHUA = ("高雄台電", 4), ("臺北鯨華", 3)


def player(conn, pid, team_id, gender="M", cup_id=21):
    seed_player(conn, pid, f"球員{pid}", gender=gender)
    seed_registration(conn, pid, pid, team_id, cup_id=cup_id, gender=gender)


@pytest.fixture
def export(export_json):
    return lambda build: export_json(build, "team_advanced")[0]["team_advanced"]


def team(payload, cup_id, group, team_id):
    scope = next(s for s in payload if (s["cup_id"], s["group"]) == (cup_id, group))
    return next(t for t in scope["teams"] if t["team_id"] == team_id)


def test_same_team_id_men_and_women_are_aggregated_separately(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 1, KAOHSIUNG, JINGHUA, FOUR_SETS, gender="F")
        player(conn, 1, 4)
        player(conn, 2, 4, gender="F")
        seed_stat(conn, 1, stat(attack=(5, 10), block=3), opponent="屏東台電")
        seed_stat(conn, 2, stat(attack=(4, 20), block=2), opponent="臺北鯨華")

    payload = export(build)
    men, women = team(payload, 21, "men", 4), team(payload, 21, "women", 4)
    assert men["metrics"]["attack_success_rate"] == {"numerator": 5, "denominator": 10, "value": 50.0, "rank": 1}
    assert men["metrics"]["blocks_per_set"]["value"] == 1.0
    assert women["metrics"]["attack_success_rate"]["value"] == 20.0
    assert women["metrics"]["blocks_per_set"] == {"numerator": 2, "denominator": 4, "value": 0.5, "rank": 1}


def test_metric_is_team_sum_divided_not_player_average_and_zero_denominator_is_null(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER)
        player(conn, 1, 4)
        player(conn, 2, 4)
        seed_stat(conn, 1, stat(attack=(1, 1)), opponent="屏東台電")
        seed_stat(conn, 2, stat(attack=(1, 9)), opponent="屏東台電")

    metrics = team(export(build), 21, "men", 4)["metrics"]
    assert metrics["attack_success_rate"]["value"] == 20.0
    assert metrics["serve_point_rate"] == {"numerator": 0, "denominator": 0, "value": None, "rank": None}


def test_blocks_per_set_without_set_scores_keeps_zero_denominator_and_has_no_value(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, sets=(None,) * 8)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(block=2), opponent="屏東台電")

    phoenix = team(export(build), 21, "men", 4)
    assert phoenix["metrics"]["blocks_per_set"] == {"numerator": 2, "denominator": 0, "value": None, "rank": None}
    assert phoenix["trend"][0]["metrics"]["blocks_per_set"] == {"numerator": 2, "denominator": 0, "value": None}


def test_blocks_per_set_uses_score_sets_when_sets_played_is_missing(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, FOUR_SETS, cup_id=22, date="2026-10-17")
        player(conn, 1, 4, cup_id=22)
        seed_stat(conn, 1, stat(block=2, sets_played=None), match_date="2026-10-17", opponent="屏東台電")

    blocks = team(export(build), 22, "men", 4)["metrics"]["blocks_per_set"]
    assert blocks == {"numerator": 2, "denominator": 4, "value": 0.5, "rank": 1}


def test_golden_set_match_and_stat_rows_are_excluded(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 2, PHOENIX, TAIPOWER, (15, None, None, None, 10, None, None, None), golden=1)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(5, 10), block=3), opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(5, 5), block=3), opponent="屏東台電", golden=1)

    phoenix = team(export(build), 21, "men", 4)
    assert phoenix["games"] == 1
    assert phoenix["metrics"]["attack_success_rate"]["value"] == 50.0
    assert phoenix["metrics"]["blocks_per_set"] == {"numerator": 3, "denominator": 3, "value": 1.0, "rank": 1}


def test_group_rank_ties_share_rank_and_next_rank_skips(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER)
        match(conn, 2, MIZUNO, LONGMAI)
        for pid, team_id, attack, opponent in (
            (1, 4, (5, 10), "屏東台電"), (2, 1, (5, 10), "臺北鳳凰"),
            (3, 2, (4, 10), "龍邁建設"), (4, 5, (0, 0), "雲林美津濃"),
        ):
            player(conn, pid, team_id)
            seed_stat(conn, pid, stat(attack=attack), opponent=opponent)

    payload = export(build)
    ranks = {tid: team(payload, 21, "men", tid)["metrics"]["attack_success_rate"]["rank"] for tid in (4, 1, 2, 5)}
    assert ranks == {4: 1, 1: 1, 2: 3, 5: None}


def test_games_counts_matches_with_stats_per_team(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, date="2025-11-01")
        match(conn, 2, MIZUNO, PHOENIX, date="2025-11-08")
        match(conn, 3, PHOENIX, LONGMAI, date="2025-11-15")
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(), match_date="2025-11-01", opponent="屏東台電")
        seed_stat(conn, 1, stat(), match_date="2025-11-08", opponent="雲林美津濃")

    payload = export(build)
    assert [s["group"] for s in payload] == ["men"]
    assert team(payload, 21, "men", 4)["games"] == 2


def test_points_opponent_error_is_derived_per_game_and_summed(export):
    def build(conn):
        # 第 1 場：鳳凰 75 分、技術得分 5+3+2=10 → 65；第 2 場：鳳凰 75 分、技術得分 4+1=5 → 70
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS, date="2025-11-01")
        match(conn, 2, MIZUNO, PHOENIX, (20, 20, 20, None, 25, 25, 25, None), date="2025-11-08")
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(5, 10), block=3, serve=(2, 4)), match_date="2025-11-01", opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(4, 10), block=1), match_date="2025-11-08", opponent="雲林美津濃")

    phoenix = team(export(build), 21, "men", 4)
    assert phoenix["points"] == {"attack": 9, "block": 4, "serve": 2, "opponent_error": 135, "total": 150}


def test_negative_opponent_error_warns_and_is_not_corrected(export, caplog):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(80, 100)), opponent="屏東台電")

    with caplog.at_level("WARNING"):
        phoenix = team(export(build), 21, "men", 4)
    assert phoenix["points"]["opponent_error"] == 75 - 80
    assert any("game_id=1" in r.message and "team_id=4" in r.message and "-5" in r.message for r in caplog.records)


def test_points_exclude_golden_set_match_and_stat_rows(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 2, PHOENIX, TAIPOWER, (15, None, None, None, 10, None, None, None), golden=1)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(5, 10), block=3), opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(9, 9), block=9, serve=(9, 9)), opponent="屏東台電", golden=1)

    assert team(export(build), 21, "men", 4)["points"] == {
        "attack": 5, "block": 3, "serve": 0, "opponent_error": 67, "total": 75}


def test_points_same_team_id_men_and_women_are_separate(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 1, KAOHSIUNG, JINGHUA, FOUR_SETS, gender="F")
        player(conn, 1, 4)
        player(conn, 2, 4, gender="F")
        seed_stat(conn, 1, stat(attack=(5, 10)), opponent="屏東台電")
        seed_stat(conn, 2, stat(attack=(4, 20)), opponent="臺北鯨華")

    payload = export(build)
    assert team(payload, 21, "men", 4)["points"]["total"] == 75
    assert team(payload, 21, "women", 4)["points"] == {
        "attack": 4, "block": 0, "serve": 0, "opponent_error": 91, "total": 95}


def test_trend_is_sorted_by_date_with_opponent_and_null_for_zero_denominator(export):
    def build(conn):
        match(conn, 2, MIZUNO, PHOENIX, FOUR_SETS, date="2025-11-08")
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS, date="2025-11-01")
        player(conn, 1, 4)
        player(conn, 2, 4)
        seed_stat(conn, 1, stat(attack=(4, 10), block=2), match_date="2025-11-08", opponent="雲林美津濃")
        seed_stat(conn, 2, stat(attack=(2, 10), serve=(1, 5)), match_date="2025-11-08", opponent="雲林美津濃")
        seed_stat(conn, 1, stat(attack=(5, 10), block=3), match_date="2025-11-01", opponent="屏東台電")

    trend = team(export(build), 21, "men", 4)["trend"]
    assert [(g["game_id"], g["date"], g["opponent_id"]) for g in trend] == [
        (1, "2025-11-01", 1), (2, "2025-11-08", 2)]
    first, second = (g["metrics"] for g in trend)
    assert first["attack_success_rate"] == {"numerator": 5, "denominator": 10, "value": 50.0}
    assert first["serve_point_rate"] == {"numerator": 0, "denominator": 0, "value": None}
    assert first["blocks_per_set"] == {"numerator": 3, "denominator": 3, "value": 1.0}
    assert second["attack_success_rate"] == {"numerator": 6, "denominator": 20, "value": 30.0}
    assert second["serve_point_rate"]["value"] == 20.0
    assert second["blocks_per_set"] == {"numerator": 2, "denominator": 4, "value": 0.5}


def test_trend_excludes_golden_set_and_keeps_men_and_women_apart(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 2, PHOENIX, TAIPOWER, (15, None, None, None, 10, None, None, None), golden=1)
        match(conn, 1, KAOHSIUNG, JINGHUA, FOUR_SETS, gender="F")
        player(conn, 1, 4)
        player(conn, 2, 4, gender="F")
        seed_stat(conn, 1, stat(attack=(5, 10)), opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(9, 9)), opponent="屏東台電", golden=1)
        seed_stat(conn, 2, stat(attack=(4, 20)), opponent="臺北鯨華")

    payload = export(build)
    men, women = team(payload, 21, "men", 4)["trend"], team(payload, 21, "women", 4)["trend"]
    assert [(g["game_id"], g["opponent_id"], g["metrics"]["attack_success_rate"]["value"]) for g in men] == [
        (1, 1, 50.0)]
    assert [(g["game_id"], g["opponent_id"], g["metrics"]["attack_success_rate"]["value"]) for g in women] == [
        (1, 3, 20.0)]


def test_trend_includes_per_game_points_summing_to_season_points(export):
    def build(conn):
        # 第 1 場：鳳凰 75 分，兩位球員合計攻擊 7、攔網 3、發球 2 → 對手失誤 63
        # 第 2 場：鳳凰 62 分，攻擊 4、攔網 1、發球 0 → 對手失誤 57
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS, date="2025-11-01")
        match(conn, 2, MIZUNO, PHOENIX, FOUR_SETS, date="2025-11-08")
        player(conn, 1, 4)
        player(conn, 2, 4)
        seed_stat(conn, 1, stat(attack=(5, 10), block=2, serve=(2, 4)), match_date="2025-11-01", opponent="屏東台電")
        seed_stat(conn, 2, stat(attack=(2, 5), block=1), match_date="2025-11-01", opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(4, 10), block=1), match_date="2025-11-08", opponent="雲林美津濃")

    phoenix = team(export(build), 21, "men", 4)
    assert [g["points"] for g in phoenix["trend"]] == [
        {"attack": 7, "block": 3, "serve": 2, "opponent_error": 63, "total": 75},
        {"attack": 4, "block": 1, "serve": 0, "opponent_error": 57, "total": 62},
    ]
    for key in ("attack", "block", "serve", "opponent_error", "total"):
        assert sum(g["points"][key] for g in phoenix["trend"]) == phoenix["points"][key]


def test_trend_points_preserve_negative_opponent_error_with_single_warning(export, caplog):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(80, 100)), opponent="屏東台電")

    with caplog.at_level("WARNING"):
        phoenix = team(export(build), 21, "men", 4)
    assert phoenix["trend"][0]["points"] == {
        "attack": 80, "block": 0, "serve": 0, "opponent_error": -5, "total": 75}
    warnings = [r.message for r in caplog.records if "對手失誤得分推算為負值" in r.message]
    assert len(warnings) == 1
    assert "game_id=1" in warnings[0] and "team_id=4" in warnings[0] and "-5" in warnings[0]


def test_trend_points_exclude_golden_set(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 2, PHOENIX, TAIPOWER, (15, None, None, None, 10, None, None, None), golden=1)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(5, 10), block=3, serve=(1, 4)), opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(9, 9), block=9, serve=(9, 9)), opponent="屏東台電", golden=1)

    phoenix = team(export(build), 21, "men", 4)
    assert phoenix["trend"][0]["points"] == {
        "attack": 5, "block": 3, "serve": 1, "opponent_error": 66, "total": 75}


SCORING_PER_SET = (
    "points_per_set", "attack_points_per_set", "blocks_per_set",
    "serve_points_per_set", "opponent_error_points_per_set",
)
SCORING_PER_GAME = (
    "points_per_game", "attack_points_per_game", "blocks_per_game",
    "serve_points_per_game", "opponent_error_points_per_game",
)
EXPECTED_SCORING_KEYS = set(SCORING_PER_SET + SCORING_PER_GAME)
EXPECTED_METRICS_KEYS = {
    "attack_success_rate", "serve_point_rate", "receive_excellent_rate",
    "dig_excellent_rate", "set_excellent_rate", "blocks_per_set",
}


def test_scoring_contains_all_ten_metrics_sums_sources_and_matches_blocks_per_set(export):
    def build(conn):
        # 7 局 2 場：鳳凰總分 75 + 62 = 137；攻擊 29、攔網 7、發球 4、對手失誤 97
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS, date="2025-11-01")
        match(conn, 2, MIZUNO, PHOENIX, FOUR_SETS, date="2025-11-08")
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(16, 30), block=4, serve=(3, 10)), match_date="2025-11-01", opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(13, 25), block=3, serve=(1, 8)), match_date="2025-11-08", opponent="雲林美津濃")

    phoenix = team(export(build), 21, "men", 4)
    assert set(phoenix["metrics"]) == EXPECTED_METRICS_KEYS
    scoring = phoenix["scoring"]
    assert set(scoring) == EXPECTED_SCORING_KEYS
    assert scoring["blocks_per_set"] == phoenix["metrics"]["blocks_per_set"]

    per_set_sources = SCORING_PER_SET[1:]
    per_game_sources = SCORING_PER_GAME[1:]
    assert sum(scoring[k]["numerator"] for k in per_set_sources) == scoring["points_per_set"]["numerator"]
    assert sum(scoring[k]["numerator"] for k in per_game_sources) == scoring["points_per_game"]["numerator"]
    assert abs(sum(scoring[k]["value"] for k in per_set_sources) - scoring["points_per_set"]["value"]) <= 0.02
    assert abs(sum(scoring[k]["value"] for k in per_game_sources) - scoring["points_per_game"]["value"]) <= 0.02


def test_scoring_without_set_scores_has_null_per_set_and_valid_per_game(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, sets=(None,) * 8)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(10, 20), block=3, serve=(2, 5)), opponent="屏東台電")

    scoring = team(export(build), 21, "men", 4)["scoring"]
    for key in SCORING_PER_SET:
        assert scoring[key]["denominator"] == 0
        assert scoring[key]["value"] is None
        assert scoring[key]["rank"] is None
    assert scoring["points_per_game"] == {"numerator": 0, "denominator": 1, "value": 0.0, "rank": 1}
    assert scoring["attack_points_per_game"] == {"numerator": 10, "denominator": 1, "value": 10.0, "rank": 1}
    assert scoring["blocks_per_game"] == {"numerator": 3, "denominator": 1, "value": 3.0, "rank": 1}
    assert scoring["serve_points_per_game"] == {"numerator": 2, "denominator": 1, "value": 2.0, "rank": 1}
    assert scoring["opponent_error_points_per_game"] == {"numerator": -15, "denominator": 1, "value": -15.0, "rank": 1}


def test_scoring_ranks_tie_and_skip_and_null_has_no_rank(export):
    def build(conn):
        # 4 隊：鳳凰(4) 與 台電(1) 各 3 局、攔網 3 (1.0)；美津濃(2) 3 局、攔網 1 (0.33)；龍邁(5) 無局分 → 每局為 None，場均有值
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 2, MIZUNO, LONGMAI, THREE_SETS)
        match(conn, 3, LONGMAI, MIZUNO, sets=(None,) * 8, date="2025-11-08")
        # 龍邁只打第 3 場（無局分），鳳凰、台電、美津濃只打第 1、2 場
        for pid, tid, block, match_date, opponent in (
            (1, 4, 3, "2025-11-01", "屏東台電"),
            (2, 1, 3, "2025-11-01", "臺北鳳凰"),
            (3, 2, 1, "2025-11-01", "龍邁建設"),
            (4, 5, 2, "2025-11-08", "雲林美津濃"),
        ):
            player(conn, pid, tid)
            seed_stat(conn, pid, stat(block=block), match_date=match_date, opponent=opponent)

    payload = export(build)
    set_ranks = {tid: team(payload, 21, "men", tid)["scoring"]["blocks_per_set"]["rank"] for tid in (4, 1, 2, 5)}
    assert set_ranks == {4: 1, 1: 1, 2: 3, 5: None}
    game_ranks = {tid: team(payload, 21, "men", tid)["scoring"]["blocks_per_game"]["rank"] for tid in (4, 1, 2, 5)}
    assert game_ranks == {4: 1, 1: 1, 5: 3, 2: 4}


def test_scoring_negative_opponent_error_is_preserved_and_sums_to_points(export):
    def build(conn):
        # 鳳凰 3 局得 75 分，攻擊 80 → 對手失誤 -5；場均 -5.0、每局 -1.67
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        player(conn, 1, 4)
        seed_stat(conn, 1, stat(attack=(80, 100), block=0, serve=(0, 0)), opponent="屏東台電")

    scoring = team(export(build), 21, "men", 4)["scoring"]
    assert scoring["opponent_error_points_per_set"] == {"numerator": -5, "denominator": 3, "value": -1.67, "rank": 1}
    assert scoring["opponent_error_points_per_game"] == {"numerator": -5, "denominator": 1, "value": -5.0, "rank": 1}
    assert abs(sum(scoring[k]["value"] for k in SCORING_PER_SET[1:]) - scoring["points_per_set"]["value"]) <= 0.02
    assert abs(sum(scoring[k]["value"] for k in SCORING_PER_GAME[1:]) - scoring["points_per_game"]["value"]) <= 0.02


def test_scoring_excludes_golden_set_and_separates_men_and_women(export):
    def build(conn):
        match(conn, 1, PHOENIX, TAIPOWER, THREE_SETS)
        match(conn, 2, PHOENIX, TAIPOWER, (15, None, None, None, 10, None, None, None), golden=1)
        match(conn, 1, KAOHSIUNG, JINGHUA, FOUR_SETS, gender="F")
        player(conn, 1, 4)
        player(conn, 2, 4, gender="F")
        seed_stat(conn, 1, stat(attack=(15, 30), block=3, serve=(3, 6)), opponent="屏東台電")
        seed_stat(conn, 1, stat(attack=(9, 9), block=9, serve=(9, 9)), opponent="屏東台電", golden=1)
        seed_stat(conn, 2, stat(attack=(12, 30), block=2, serve=(2, 8)), opponent="臺北鯨華")

    payload = export(build)
    men = team(payload, 21, "men", 4)["scoring"]
    women = team(payload, 21, "women", 4)["scoring"]
    assert men["points_per_set"] == {"numerator": 75, "denominator": 3, "value": 25.0, "rank": 1}
    assert men["attack_points_per_game"] == {"numerator": 15, "denominator": 1, "value": 15.0, "rank": 1}
    assert women["points_per_set"] == {"numerator": 95, "denominator": 4, "value": 23.75, "rank": 1}
    assert women["attack_points_per_game"] == {"numerator": 12, "denominator": 1, "value": 12.0, "rank": 1}
