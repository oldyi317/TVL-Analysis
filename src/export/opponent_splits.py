"""球隊對各隊戰績的純函式。

不碰 SQL，匯出器只負責讀賽果與名次順序再呼叫 compute_team_records。
"""
from collections.abc import Iterable, Sequence

from src.export.standings import compute_standings

FIELDS = ("wins", "losses", "sets_won", "sets_lost", "points_for", "points_against")
NOT_PLAYED = {"games": 0, **dict.fromkeys(FIELDS)}


def _pair_records(results: Iterable[Sequence]) -> dict[tuple[int, int], dict]:
    by_pair: dict[frozenset[int], list[Sequence]] = {}
    for result in results:
        home, away = result[:2]
        if home is None or away is None:
            continue
        by_pair.setdefault(frozenset((home, away)), []).append(result)
    records = {}
    for pair, pair_results in by_pair.items():
        for row in compute_standings(pair, pair_results):
            (opponent_id,) = pair - {row["team_id"]}
            records[(row["team_id"], opponent_id)] = {
                "games": len(pair_results), **{field: row[field] for field in FIELDS},
            }
    return records


def compute_team_records(
    scopes: Iterable[tuple[int, list[int], list[Sequence]]],
) -> tuple[dict[int, dict], set[int]]:
    """一組別各季的對各隊戰績。

    scopes 每筆為 (cup_id, 依戰績名次排好的 team_id, 例行賽賽果)，依 cup_id 由小到大；
    賽果格式同 compute_standings。回傳 (各隊的 seasons 與 all_time, 有計入賽果的 cup_id)。
    """
    teams: dict[int, dict] = {}
    totals: dict[int, dict[int, dict]] = {}
    last_cup: dict[int, int] = {}
    counted: set[int] = set()
    for cup_id, ranked_ids, results in scopes:
        records = _pair_records(results)
        for team_id in ranked_ids:
            rows = [
                {"opponent_id": opponent_id, "cup_id": cup_id, **records.get((team_id, opponent_id), NOT_PLAYED)}
                for opponent_id in ranked_ids if opponent_id != team_id
            ]
            team = teams.setdefault(team_id, {"seasons": [], "all_time": []})
            team["seasons"].append({"cup_id": cup_id, "rows": rows})
        for (team_id, opponent_id), record in records.items():
            last_cup[team_id] = cup_id
            counted.add(cup_id)
            total = totals.setdefault(team_id, {}).setdefault(opponent_id, dict.fromkeys(("games", *FIELDS), 0))
            for key, value in record.items():
                total[key] += value
    for team_id, by_opponent in totals.items():
        ordered = sorted(by_opponent, key=lambda o: (-by_opponent[o]["games"], -by_opponent[o]["wins"], o))
        teams[team_id]["all_time"] = [
            {"opponent_id": o, "cup_id": last_cup[o], **by_opponent[o]} for o in ordered
        ]
    return teams, counted
