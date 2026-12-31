"""球隊指標的純函式：全隊分子總和除以分母總和，再算組別內名次。

輸入為單一賽季單一組別的單場數據（box score 的正規列，不含黃金決勝局）與各場比分（局數、兩隊總分與兩隊編號，不含黃金決勝局）。
"""
import logging
from collections.abc import Iterable, Mapping

from src.export.games import Game
from src.export.metrics import columns, measure

logger = logging.getLogger(__name__)

METRICS = (
    "attack_success_rate", "serve_point_rate", "receive_excellent_rate",
    "dig_excellent_rate", "set_excellent_rate", "blocks_per_set",
)
SCORING_METRICS = (
    "points_per_set", "attack_points_per_set", "blocks_per_set",
    "serve_points_per_set", "opponent_error_points_per_set",
    "points_per_game", "attack_points_per_game", "blocks_per_game",
    "serve_points_per_game", "opponent_error_points_per_game",
)
TOTAL_FIELDS = columns(METRICS)


def _game_points(skill: Mapping[str, int], total_points: int, game_id: int, team_id: int) -> dict[str, int]:
    """單場得分來源（排除黃金決勝局）：球隊頁得分來源組成與單場頁賽後對戰比較共用。"""
    attack, block, serve = skill["attack_points"], skill["block_points"], skill["serve_points"]
    opponent_error = total_points - attack - block - serve
    if opponent_error < 0:
        logger.warning("對手失誤得分推算為負值：game_id=%s team_id=%s opponent_error=%s",
                       game_id, team_id, opponent_error)
    return {"attack": attack, "block": block, "serve": serve,
            "opponent_error": opponent_error, "total": total_points}


def _team_totals(games: Iterable[Game]) -> list[dict]:
    totals: dict[int, dict] = {}
    for game in games:
        match = game.match
        sets = match.sets or 0
        for rows, points in ((game.home, match.home_points), (game.away, match.away_points)):
            if not rows:
                continue
            team = totals.setdefault(rows[0]["team_id"], {
                "team_id": rows[0]["team_id"], "games": 0, "sets": 0, "total": 0, "opponent_error": 0,
                **dict.fromkeys(TOTAL_FIELDS, 0), "trend": [],
            })
            team["games"] += 1
            team["sets"] += sets
            skill = {field: sum(row[field] for row in rows) for field in TOTAL_FIELDS}
            for field in TOTAL_FIELDS:
                team[field] += skill[field]
            game_points = _game_points(skill, points, match.game_id, team["team_id"])
            team["trend"].append({
                "game_id": match.game_id, "date": match.date,
                "opponent_id": match.opponent_of(team["team_id"]),
                "points": game_points,
                "metrics": {key: _metric(skill, key, sets=sets) for key in METRICS},
            })
            team["total"] += game_points["total"]
            team["opponent_error"] += game_points["opponent_error"]
    for team in totals.values():
        team["trend"].sort(key=lambda g: (g["date"], g["game_id"]))
    return sorted(totals.values(), key=lambda t: t["team_id"])


def _metric(totals: Mapping, key: str, sets: int) -> dict:
    result = measure(key, totals, sets=sets)
    return {"numerator": result.numerator, "denominator": result.denominator,
            "value": None if result.value is None else round(result.value, 2)}


def _assign_ranks(teams: list[dict], section: str, keys: Iterable[str]) -> None:
    for key in keys:
        values = [t[section][key]["value"] for t in teams if t[section][key]["value"] is not None]
        for t in teams:
            metric = t[section][key]
            metric["rank"] = None if metric["value"] is None else 1 + sum(v > metric["value"] for v in values)


def _scoring_totals(t: Mapping) -> dict[str, int]:
    return {
        "total_points": t["total"],
        "attack_points": t["attack_points"],
        "block_points": t["block_points"],
        "serve_points": t["serve_points"],
        "opponent_error_points": t["opponent_error"],
        "games": t["games"],
    }


def compute_team_advanced(games: Iterable[Game]) -> list[dict]:
    """名次規則同排行榜：同值同名次、下一名跳號；沒有值的名次為 None。"""
    teams = []
    for t in _team_totals(games):
        scoring_totals = _scoring_totals(t)
        teams.append({
            "team_id": t["team_id"],
            "games": t["games"],
            "points": {"attack": t["attack_points"], "block": t["block_points"], "serve": t["serve_points"],
                       "opponent_error": t["opponent_error"], "total": t["total"]},
            "metrics": {key: _metric(t, key, sets=t["sets"]) for key in METRICS},
            "scoring": {key: _metric(scoring_totals, key, sets=t["sets"]) for key in SCORING_METRICS},
            "trend": t["trend"],
        })
    _assign_ranks(teams, "metrics", METRICS)
    _assign_ranks(teams, "scoring", SCORING_METRICS)
    return teams
