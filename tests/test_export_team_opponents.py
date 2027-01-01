import json

import pytest
from jsonschema import Draft202012Validator

from src.export.site_data import export_site_data
from src.utils.db_config import DB_PATH
from tests.conftest import ROOT, insert_matches, match, unplayed

SCHEMA_PATH = ROOT / "web" / "schema" / "team_opponents.schema.json"
TOTALS = ("wins", "losses", "sets_won", "sets_lost", "points_for", "points_against")


def export(export_json, rows):
    payload, _ = export_json(lambda conn: insert_matches(conn, rows), "team_opponents")
    return payload


def team(records, team_id, group="men"):
    return next(t for t in records["teams"] if t["team_id"] == team_id and t["group"] == group)


def season_rows(records, team_id, cup_id=21, group="men"):
    return next(s for s in team(records, team_id, group)["seasons"] if s["cup_id"] == cup_id)["rows"]


def versus(rows, opponent_id):
    return next(r for r in rows if r["opponent"]["team_id"] == opponent_id)


def numbers(record):
    return [record[k] for k in ("games", "wins", "losses", "sets_won", "sets_lost", "points_for", "points_against")]


def test_each_side_reads_the_same_match_from_its_own_view(export_json):
    p = export(export_json, [match(1, 1, 2, 3, 1)])
    assert numbers(versus(season_rows(p, 1), 2)) == [1, 1, 0, 3, 1, 95, 85]
    assert numbers(versus(season_rows(p, 2), 1)) == [1, 0, 1, 1, 3, 85, 95]


def test_unplayed_opponents_are_listed_empty_in_standings_order(export_json):
    payload, out_dir = export_json(
        lambda conn: insert_matches(conn, [match(1, 5, 1, 3, 0), unplayed(2, 5, 2), unplayed(3, 1, 4)]),
        "team_opponents",
    )
    standings = json.loads((out_dir / "standings.json").read_text(encoding="utf-8"))["standings"]
    ranked = next(g for g in standings if g["cup_id"] == 21 and g["group"] == "men")["rows"]
    rows = season_rows(payload, 1)
    assert [r["opponent"]["team_id"] for r in rows] == [r["team_id"] for r in ranked if r["team_id"] != 1]
    assert numbers(versus(rows, 2)) == [0, None, None, None, None, None, None]


def test_playoffs_and_golden_set_are_not_counted(export_json):
    p = export(export_json, [
        match(1, 1, 2, 3, 0),
        match(2, 1, 2, 0, 3, date="2025-11-02", round_name="季後賽 Week 1"),
        match(3, 1, 2, 0, 3, date="2025-11-03", round_name="決賽"),
        match(4, 1, 2, 0, 1, golden=1),
    ])
    assert numbers(versus(season_rows(p, 1), 2)) == [1, 1, 0, 3, 0, 75, 60]


def test_renamed_team_uses_that_seasons_name_and_one_all_time_row(export_json):
    def build(conn):
        conn.executemany(
            "INSERT OR REPLACE INTO team_season_names VALUES (5, 'M', ?, ?, ?)",
            [(20, "舊名企業", "舊名"), (21, "新名企業", "新名")],
        )
        insert_matches(conn, [match(1, 1, 5, 3, 0, cup=20), match(2, 1, 5, 0, 3)])

    p, _ = export_json(build, "team_opponents")
    assert [versus(season_rows(p, 1, cup), 5)["opponent"] for cup in (20, 21)] == [
        {"team_id": 5, "name": "舊名企業", "short_name": "舊名", "cup_id": 20},
        {"team_id": 5, "name": "新名企業", "short_name": "新名", "cup_id": 21},
    ]
    [total] = team(p, 1)["all_time"]
    assert (total["opponent"]["name"], total["opponent"]["short_name"]) == ("龍邁建設", "龍邁建設")
    assert numbers(total) == [2, 1, 1, 3, 3, 135, 135]


def test_disbanded_opponent_stays_in_all_time(export_json):
    p = export(export_json, [match(1, 1, 7, 3, 0, cup=20), match(2, 1, 2, 3, 0)])
    assert [r["opponent"]["name"] for r in team(p, 1)["all_time"]] == ["雲林美津濃", "獅子王"]


def test_all_time_order_and_the_opponents_last_counted_season(export_json):
    p = export(export_json, [
        match(1, 1, 11, 0, 3, cup=20),
        match(2, 1, 5, 3, 0, cup=20),
        match(3, 1, 4, 0, 3, cup=20),
        match(4, 1, 2, 0, 3, cup=20),
        match(5, 1, 2, 0, 3, cup=20, date="2025-11-02"),
        match(6, 4, 5, 3, 0),
        unplayed(7, 2, 11),
        match(8, 2, 11, 3, 0, round_name="決賽", date="2025-11-02"),
    ])
    rows = team(p, 1)["all_time"]
    assert [r["opponent"]["team_id"] for r in rows] == [2, 5, 4, 11]
    assert [r["opponent"]["cup_id"] for r in rows] == [20, 21, 21, 20]


def test_same_team_id_in_each_group_is_a_different_team(export_json):
    p = export(export_json, [match(1, 4, 5, 3, 0), match(2, 4, 5, 0, 3, gender="F")])
    assert [t["group"] for t in p["teams"]] == ["men", "men", "women", "women"]
    assert [t["team_id"] for t in p["teams"]] == [4, 5, 4, 5]
    for group, name, wins in (("men", "龍邁建設", 1), ("women", "新北中纖", 0)):
        [row] = team(p, 4, group)["all_time"]
        assert (row["opponent"]["name"], row["games"], row["wins"]) == (name, 1, wins)
        assert [r["games"] for r in season_rows(p, 4, group=group)] == [1]


@pytest.mark.parametrize("rows, first, last", [
    ([match(1, 1, 2, 3, 0, cup=20), match(2, 1, 2, 3, 0), unplayed(3, 1, 2, cup=22)], "2024-25", "2025-26"),
    ([match(1, 1, 2, 3, 0), unplayed(2, 1, 2, cup=20)], "2025-26", "2025-26"),
    ([unplayed(1, 1, 2), match(2, 1, 2, 3, 0, cup=20, round_name="決賽")], None, None),
], ids=["多季", "只有一季", "沒有賽果"])
def test_first_and_last_season_cover_counted_results_only(export_json, rows, first, last):
    p = export(export_json, rows)
    assert (p["first_season"], p["last_season"]) == (first, last)


def test_team_id_missing_from_teams_is_left_out_with_a_warning(export_json, caplog):
    p = export(export_json, [match(1, 1, 2, 3, 0), match(2, 1, 99, 3, 0, date="2025-11-02")])
    assert [t["team_id"] for t in p["teams"]] == [1, 2]
    assert [r["opponent"]["team_id"] for r in team(p, 1)["all_time"]] == [2]
    assert "99" in caplog.text


@pytest.fixture(scope="module")
def real_export(tmp_path_factory):
    if not DB_PATH.exists():
        pytest.skip("真實 DB 不存在")
    out_dir = tmp_path_factory.mktemp("real_out")
    export_site_data(DB_PATH, out_dir)
    splits = json.loads((out_dir / "team_opponents.json").read_text(encoding="utf-8"))
    standings = json.loads((out_dir / "standings.json").read_text(encoding="utf-8"))["standings"]
    return splits, standings


def summed(rows, keys):
    return {key: sum(r[key] or 0 for r in rows) for key in keys}


def test_real_db_season_rows_add_up_to_the_standings(real_export):
    splits, standings = real_export
    Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(splits)
    expected = {(g["group"], g["cup_id"], r["team_id"]): (r, g["rows"]) for g in standings for r in g["rows"]}
    actual = {
        (t["group"], s["cup_id"], t["team_id"]): s["rows"]
        for t in splits["teams"] for s in t["seasons"]
    }
    assert actual.keys() == expected.keys()
    for key, rows in actual.items():
        own, group_rows = expected[key]
        assert summed(rows, TOTALS) == {k: own[k] for k in TOTALS}, key
        assert [r["opponent"]["team_id"] for r in rows] == [
            r["team_id"] for r in group_rows if r["team_id"] != key[2]
        ], key


def test_real_db_all_time_rows_add_up_to_the_season_rows(real_export):
    keys = ("games", *TOTALS)
    for t in real_export[0]["teams"]:
        season_rows_all = [r for s in t["seasons"] for r in s["rows"]]
        assert summed(t["all_time"], keys) == summed(season_rows_all, keys), (t["group"], t["team_id"])
