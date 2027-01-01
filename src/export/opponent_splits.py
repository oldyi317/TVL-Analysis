"""球隊對各隊戰績與球員對各隊數據的純函式。

不碰 SQL，匯出器只負責讀賽果、逐場紀錄與名次順序，再呼叫 compute_team_records、compute_player_splits。
"""
from collections.abc import Iterable, Sequence

from src.export.metrics import measure
from src.export.player_seasons import PLAY_FIELDS, has_played
from src.export.standings import compute_standings
from src.export.thresholds import THRESHOLD_FLOOR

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


RATE_KEYS = ("attack_success_rate", "serve_point_rate", "receive_excellent_rate",
             "dig_excellent_rate", "set_excellent_rate")
AVERAGE_KEYS = ("points_per_game", "attack_points_per_game", "blocks_per_game", "serve_points_per_game")


def _add(totals: dict, key, games: int, stats: dict) -> None:
    total = totals.setdefault(key, dict.fromkeys(("games", *PLAY_FIELDS), 0))
    total["games"] += games
    for field in PLAY_FIELDS:
        total[field] += stats[field]


def _split_row(opponent_id: int, cup_id: int, total: dict | None) -> dict:
    rates = dict.fromkeys(RATE_KEYS)
    low_sample = []
    averages = dict.fromkeys(AVERAGE_KEYS)
    if total:
        # 有列就至少出賽一場，場均一定有值
        averages = {key: round(measure(key, total).value, 2) for key in AVERAGE_KEYS}
        for key in RATE_KEYS:
            metric = measure(key, total)
            if metric.value is not None:
                rates[key] = round(metric.value, 2)
                if metric.denominator < THRESHOLD_FLOOR:
                    low_sample.append(key)
    total = total or {"games": 0, **dict.fromkeys(PLAY_FIELDS)}
    return {"opponent_id": opponent_id, "cup_id": cup_id, **total, "averages": averages,
            "rates": rates, "low_sample": low_sample}


def compute_player_splits(
    scopes: Iterable[tuple[int, list[int], list[tuple[int, int, int, dict]]]],
    last_cup: dict[int, int],
) -> tuple[dict[int, dict], set[int]]:
    """一組別各季的球員對各隊數據。

    scopes 每筆為 (cup_id, 依戰績名次排好的 team_id, 逐場紀錄)，依 cup_id 由小到大；
    逐場紀錄每筆為 (player_id, 球員當時的 team_id, 對手 team_id, 技術統計)。
    last_cup 是各對手最後一個有單場數據的 cup_id，歷年累計列用它。
    回傳 (各球員的 seasons 與 all_time, 有計入出賽的 cup_id)。
    """
    players: dict[int, dict] = {}
    totals: dict[int, dict[int, dict]] = {}
    counted: set[int] = set()
    for cup_id, ranked_ids, appearances in scopes:
        records: dict[int, dict[int, dict]] = {}
        own_teams: dict[int, set[int]] = {}
        for player_id, team_id, opponent_id, stats in appearances:
            if has_played(stats):
                _add(records.setdefault(player_id, {}), opponent_id, 1, stats)
                own_teams.setdefault(player_id, set()).add(team_id)
                counted.add(cup_id)
        for player_id, by_opponent in records.items():
            rows = [
                _split_row(o, cup_id, by_opponent.get(o)) for o in ranked_ids
                if o in by_opponent or o not in own_teams[player_id]
            ]
            entry = players.setdefault(player_id, {"seasons": [], "all_time": []})
            entry["seasons"].append({"cup_id": cup_id, "rows": rows})
            for opponent_id, record in by_opponent.items():
                _add(totals.setdefault(player_id, {}), opponent_id, record["games"], record)
    for player_id, by_opponent in totals.items():
        ordered = sorted(by_opponent, key=lambda o: (-by_opponent[o]["games"], -by_opponent[o]["total_points"], o))
        players[player_id]["all_time"] = [_split_row(o, last_cup[o], by_opponent[o]) for o in ordered]
    return players, counted
