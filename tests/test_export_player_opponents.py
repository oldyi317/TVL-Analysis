import json

import pytest
from jsonschema import Draft202012Validator

from src.export.player_seasons import PLAY_FIELDS
from src.export.site_data import export_site_data
from src.utils.db_config import DB_PATH
from tests.conftest import ROOT, STAT_COLUMNS, insert_matches, match, seed_player, seed_registration, seed_stat

SCHEMA_PATH = ROOT / "web" / "schema" / "player_opponents.schema.json"
NAMES = {1: "屏東台電", 2: "雲林美津濃", 4: "臺北鳳凰", 5: "龍邁建設", 7: "獅子王", 11: "三福產業"}


def stats(**values):
    return [values.get(column, 0) for column in STAT_COLUMNS]


def day(n):
    return f"2025-11-{n:02d}"


def faced(conn, game_id, opponent, values=None, *, team=1, cup=21, reg=None, player=100, golden=0, **kw):
    """一場 team 對 opponent 的賽事，加上球員的一列統計；日期依 game_id 取。"""
    insert_matches(conn, [match(game_id, team, opponent, 3, 0, cup=cup, date=day(game_id), golden=golden, **kw)])
    reg = reg or team * 1000 + cup
    if not conn.execute("SELECT 1 FROM players WHERE player_id = ?", (player,)).fetchone():
        seed_player(conn, player, f"球員{player}")
    if not conn.execute("SELECT 1 FROM roster_registrations WHERE registration_id = ?", (reg,)).fetchone():
        seed_registration(conn, reg, player, team, cup_id=cup)
    seed_stat(conn, reg, values or stats(attack_total=1), day(game_id), NAMES[opponent], golden)


def export(export_json, build):
    payload, _ = export_json(build, "player_opponents")
    return payload


def player(payload, player_id=100):
    return next(p for p in payload["players"] if p["player_id"] == player_id)


def season_rows(payload, cup_id=21, player_id=100):
    return next(s for s in player(payload, player_id)["seasons"] if s["cup_id"] == cup_id)["rows"]


def versus(rows, opponent_id):
    return next(r for r in rows if r["opponent"]["team_id"] == opponent_id)


def test_playoffs_count_but_golden_set_and_all_zero_rows_do_not(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(total_points=3))
        faced(conn, 2, 2, stats(total_points=5), round_name="季後賽 Week 1")
        seed_stat(conn, 1021, stats(total_points=7), day(2), NAMES[2], golden=1)
        insert_matches(conn, [match(9, 1, 2, 0, 1, date=day(2), golden=1)])
        faced(conn, 3, 2, stats(sets_played=3))

    row = versus(season_rows(export(export_json, build)), 2)
    assert (row["games"], row["total_points"]) == (2, 8)


def test_rates_come_from_summed_totals_not_per_match_averages(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(attack_points=1, attack_total=2, serve_points=1, serve_total=30,
                                receive_excellent=5, receive_total=10, dig_excellent=0, dig_total=20,
                                set_excellent=1, set_total=11))
        faced(conn, 2, 2, stats(attack_points=1, attack_total=30))

    row = versus(season_rows(export(export_json, build)), 2)
    assert (row["attack_points"], row["attack_total"]) == (2, 32)
    assert row["rates"] == {
        "attack_success_rate": 6.25, "serve_point_rate": 3.33, "receive_excellent_rate": 50.0,
        "dig_excellent_rate": 0.0, "set_excellent_rate": 9.09,
    }


def test_zero_denominator_is_null_and_nine_attempts_are_flagged_but_ten_are_not(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(attack_total=4, serve_total=5, receive_total=6))
        faced(conn, 2, 2, stats(attack_total=5, serve_total=5, receive_total=3))
        faced(conn, 3, 5, stats(attack_total=10))

    payload = export(export_json, build)
    for rows in (season_rows(payload), player(payload)["all_time"]):
        row = versus(rows, 2)
        assert (row["attack_total"], row["serve_total"], row["receive_total"]) == (9, 10, 9)
        assert (row["rates"]["attack_success_rate"], row["rates"]["serve_point_rate"]) == (0.0, 0.0)
        assert (row["rates"]["dig_excellent_rate"], row["rates"]["set_excellent_rate"]) == (None, None)
        assert row["low_sample"] == ["attack_success_rate", "receive_excellent_rate"]
        assert versus(rows, 5)["low_sample"] == []


def test_matches_missing_receive_dig_and_set_count_as_played_but_add_nothing(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(attack_total=3, receive_total=8, receive_excellent=4, dig_total=6,
                                dig_excellent=3, set_total=4, set_excellent=2))
        faced(conn, 2, 2, stats(attack_total=7, receive_total=None, receive_excellent=None, dig_total=None,
                                dig_excellent=None, set_total=None, set_excellent=None))

    row = versus(season_rows(export(export_json, build)), 2)
    assert (row["games"], row["attack_total"]) == (2, 10)
    assert (row["receive_excellent"], row["receive_total"], row["dig_excellent"], row["dig_total"],
            row["set_excellent"], row["set_total"]) == (4, 8, 3, 6, 2, 4)
    assert (row["rates"]["receive_excellent_rate"], row["rates"]["dig_excellent_rate"],
            row["rates"]["set_excellent_rate"]) == (50.0, 50.0, 50.0)


AVERAGE_KEYS = ("points_per_game", "attack_points_per_game", "blocks_per_game", "serve_points_per_game")


def averaged(row):
    return [row["averages"][key] for key in AVERAGE_KEYS]


def test_averages_are_totals_over_counted_games(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(total_points=7, attack_points=2, block_points=1, serve_points=4))
        faced(conn, 2, 2, stats(total_points=3, attack_total=1))
        faced(conn, 3, 2, stats(attack_total=1))
        faced(conn, 4, 2, stats(sets_played=3))

    row = versus(season_rows(export(export_json, build)), 2)
    assert row["games"] == 3
    assert averaged(row) == [3.33, 0.67, 0.33, 1.33]


def test_all_time_averages_use_cross_season_totals_not_the_mean_of_seasons(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(total_points=10, attack_points=8, attack_total=20, serve_points=4, serve_total=20,
                                block_points=6), cup=20)
        faced(conn, 2, 2, stats(total_points=2, attack_points=1, attack_total=5, block_points=1,
                                serve_points=1, serve_total=5))
        faced(conn, 3, 2, stats(attack_total=1))
        faced(conn, 4, 2, stats(attack_total=1))

    rows = player(export(export_json, build))["all_time"]
    assert averaged(versus(rows, 2)) == [3.0, 2.25, 1.75, 1.25]


def test_season_lists_standings_order_with_empty_unfaced_teams_and_without_own_team(export_json):
    def build(conn):
        faced(conn, 1, 2)
        insert_matches(conn, [match(2, 5, 4, 3, 0, date=day(2))])

    payload, out_dir = export_json(build, "player_opponents")
    standings = json.loads((out_dir / "standings.json").read_text(encoding="utf-8"))["standings"]
    ranked = [r["team_id"] for g in standings if g["cup_id"] == 21 and g["group"] == "men" for r in g["rows"]]
    rows = season_rows(payload)
    assert [r["opponent"]["team_id"] for r in rows] == [t for t in ranked if t != 1]
    assert {2, 4, 5} <= {r["opponent"]["team_id"] for r in rows}
    empty = versus(rows, 5)
    assert empty["games"] == 0
    assert [empty[k] for k in PLAY_FIELDS] == [None] * 12
    assert set(empty["rates"].values()) == {None}
    assert empty["averages"] == dict.fromkeys(AVERAGE_KEYS)
    assert empty["low_sample"] == []


def test_transferred_player_gets_one_row_per_opponent_including_the_current_team(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(total_points=4))
        faced(conn, 2, 4, stats(total_points=1))
        faced(conn, 3, 2, stats(total_points=6), team=4)
        faced(conn, 4, 1, stats(total_points=9), team=4)

    payload = export(export_json, build)
    for rows in (season_rows(payload), player(payload)["all_time"]):
        against = versus(rows, 2)
        assert (against["games"], against["total_points"]) == (2, 10)
        assert [r["opponent"]["team_id"] for r in rows].count(2) == 1
        assert (versus(rows, 1)["games"], versus(rows, 1)["total_points"]) == (1, 9)
        assert (versus(rows, 4)["games"], versus(rows, 4)["total_points"]) == (1, 1)


def test_all_time_sums_seasons_and_orders_by_games_then_points(export_json):
    def build(conn):
        faced(conn, 1, 2, stats(total_points=1), cup=20)
        faced(conn, 2, 2, stats(total_points=1))
        faced(conn, 3, 4, stats(total_points=5))
        faced(conn, 4, 5, stats(total_points=8))
        faced(conn, 5, 11, stats(total_points=5))
        insert_matches(conn, [match(6, 5, 7, 3, 0, date=day(6))])

    payload = export(export_json, build)
    rows = player(payload)["all_time"]
    assert [r["opponent"]["team_id"] for r in rows] == [2, 5, 4, 11]
    assert (rows[0]["games"], rows[0]["total_points"]) == (2, 2)
    assert [s["cup_id"] for s in player(payload)["seasons"]] == [20, 21]


def test_renamed_opponent_is_one_all_time_row_with_current_name_and_its_last_season_with_stats(export_json):
    def build(conn):
        conn.executemany(
            "INSERT OR REPLACE INTO team_season_names VALUES (5, 'M', ?, ?, ?)",
            [(20, "舊名企業", "舊名"), (21, "新名企業", "新名")],
        )
        faced(conn, 1, 5, cup=20)
        faced(conn, 2, 5, cup=21)
        faced(conn, 3, 2, cup=20)
        faced(conn, 4, 2, player=101, reg=9001, team=4)

    payload = export(export_json, build)
    assert [versus(season_rows(payload, cup), 5)["opponent"]["name"] for cup in (20, 21)] == ["舊名企業", "新名企業"]
    rows = player(payload)["all_time"]
    assert [r["opponent"]["team_id"] for r in rows] == [5, 2]
    assert versus(rows, 5)["opponent"] == {"team_id": 5, "name": "龍邁建設", "short_name": "龍邁建設", "cup_id": 21}
    assert versus(rows, 5)["games"] == 2
    assert versus(rows, 2)["opponent"]["cup_id"] == 21


@pytest.mark.parametrize("appearances, first, last", [
    ([(20, 1), (21, 1)], "2024-25", "2025-26"),
    ([(21, 1)], "2025-26", "2025-26"),
    ([(21, 0)], None, None),
], ids=["多季", "只有一季", "沒有出賽"])
def test_first_and_last_season_cover_counted_appearances_only(export_json, appearances, first, last):
    def build(conn):
        insert_matches(conn, [match(9, 1, 2, 3, 0, cup=22, date=day(9))])
        for game_id, (cup, played) in enumerate(appearances, 1):
            faced(conn, game_id, 2, stats(attack_total=played), cup=cup)

    payload = export(export_json, build)
    assert (payload["first_season"], payload["last_season"]) == (first, last)
    assert len(payload["players"]) == (1 if first else 0)


def test_both_groups_in_one_list_ordered_by_player_id(export_json):
    def build(conn):
        faced(conn, 1, 2, player=200)
        seed_player(conn, 100, "女球員", gender="F")
        seed_registration(conn, 5000, 100, 4, gender="F")
        insert_matches(conn, [match(2, 4, 5, 3, 0, date=day(2), gender="F")])
        seed_stat(conn, 5000, stats(attack_total=1), day(2), "新北中纖")

    payload = export(export_json, build)
    assert [(p["player_id"], p["group"]) for p in payload["players"]] == [(100, "women"), (200, "men")]
    assert versus(player(payload, 100)["all_time"], 5)["opponent"]["name"] == "新北中纖"


def test_opponent_missing_from_teams_is_left_out_with_a_warning(export_json, caplog):
    def build(conn):
        faced(conn, 1, 2)
        faced(conn, 2, 5)
        conn.execute("DELETE FROM teams WHERE team_id = 5 AND gender = 'M'")

    payload = export(export_json, build)
    assert [r["opponent"]["team_id"] for r in player(payload)["all_time"]] == [2]
    assert [r["opponent"]["team_id"] for r in season_rows(payload)] == [2]
    assert "對各隊數據略過 teams 沒有的 team_id：men [5]" in caplog.text


@pytest.fixture(scope="module")
def real_export(tmp_path_factory):
    if not DB_PATH.exists():
        pytest.skip("真實 DB 不存在")
    out_dir = tmp_path_factory.mktemp("real_out")
    export_site_data(DB_PATH, out_dir)
    return [json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("player_opponents", "players")]


def test_real_db_season_rows_add_up_to_the_player_seasons(real_export):
    splits, players = real_export
    Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(splits)
    expected = {
        (p["player_id"], s["cup_id"]): (s["games"], s["total_points"])
        for p in players["players"] for s in p["seasons"] if s["games"]
    }
    actual = {
        (p["player_id"], s["cup_id"]): (sum(r["games"] for r in s["rows"]),
                                        sum(r["total_points"] or 0 for r in s["rows"]))
        for p in splits["players"] for s in p["seasons"]
    }
    assert expected
    assert actual == expected
