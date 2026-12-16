import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import median
from typing import Any, TypeVar

from src.export.games import Game
from src.export.metrics import SETS, measure
from src.export.player_seasons import STAT_FIELDS, has_played
from src.export.thresholds import (
    RATE_BOARDS, THRESHOLD_FLOOR, BoardSpec, attempts, threshold_for,
)

T = TypeVar("T")
logger = logging.getLogger(__name__)

SCORING_BOARDS = (
    BoardSpec("total_points", "總得分", "count", "得分王"),
    BoardSpec("attack_points", "攻擊得分", "count", "攻擊王"),
    BoardSpec("block_points", "攔網得分", "count", "攔網王"),
    BoardSpec("serve_points", "發球得分", "count", "發球王"),
)
COUNT_BOARDS = SCORING_BOARDS + (
    BoardSpec("receive_excellent", "接發球到位", "count", None),
    BoardSpec("dig_excellent", "防守到位", "count", None),
    BoardSpec("set_excellent", "舉球到位", "count", None, position="S"),
)

MATCH_TOP_LIMIT = 3
# 單場前三名沿用 SCORING_BOARDS 的項目與順序，只有這裡列出的顯示名稱不同（CONTEXT.md「單場前三名」）
MATCH_TOP_LABELS = {"total_points": "得分"}


def threshold_text(spec: BoardSpec, team_sets: Mapping[int, int]) -> str:
    thresholds = [threshold_for(spec, sets) for sets in team_sets.values()] or [THRESHOLD_FLOOR]
    raw_below_floor = not team_sets or any(int(spec.coefficient * sets) < THRESHOLD_FLOOR for sets in team_sets.values())
    low, high = min(thresholds), max(thresholds)
    current = f"{low} 次" if low == high else f"{low} 到 {high} 次"
    floor = f"，季初至少 {THRESHOLD_FLOOR} 次" if raw_below_floor else ""
    setter = "，只計舉球（S）" if spec.position == "S" else ""
    return f"門檻：{spec.attempts_label}達所屬球隊已打局數 × {spec.coefficient:g}{floor}（目前 {current}）{setter}"


def rank_ordered(values: Sequence) -> list[int]:
    """已排序的值轉名次：同值同名次，下一名跳號。"""
    ranks: list[int] = []
    for index, value in enumerate(values):
        ranks.append(ranks[-1] if index and value == values[index - 1] else index + 1)
    return ranks


def top_ranked(
    rows: Iterable[T],
    value: Callable[[T], int | float],
    limit: int,
    tiebreak: Callable[[T], Any] = lambda _: (),
) -> list[tuple[int, int | float, T]]:
    """濾掉 ≤ 0、依數值由高到低排序並以 rank_ordered 給名次，取到第 limit 名（並列者全列）。"""
    ordered = sorted((r for r in rows if value(r) > 0), key=lambda r: (-value(r), tiebreak(r)))
    values = [value(r) for r in ordered]
    ranked = list(zip(rank_ordered(values), values, ordered))
    if len(ranked) <= limit:
        return ranked
    cutoff = ranked[limit - 1][0]
    return [entry for entry in ranked if entry[0] <= cutoff]


def compute_match_top(rows: Iterable[Mapping], names: Mapping[int, str | None]) -> list[dict]:
    """一場賽事正賽（不含黃金決勝局）兩隊單場數據列 → 四個項目各自的前三名；全場皆為 0 的項目省略。"""
    pool = list(rows)

    def tiebreak(r: Mapping) -> tuple:
        name = (names.get(r["player_id"]) or "").strip()
        return (not name, name, r["jersey_number"] is None, r["jersey_number"] or 0, r["player_id"])

    boards = []
    for spec in SCORING_BOARDS:
        top = top_ranked(pool, lambda r, k=spec.key: r[k] or 0, MATCH_TOP_LIMIT, tiebreak)
        if not top:
            continue
        boards.append({
            "key": spec.key,
            "label": MATCH_TOP_LABELS.get(spec.key, spec.label),
            "rows": [
                {"rank": rank, "player_id": r["player_id"], "team_id": r["team_id"], "value": val}
                for rank, val, r in top
            ],
        })
    return boards


def makeup_candidate(spec: BoardSpec, rows: list[dict], team_sets: Mapping[int, int],
                     leader_rate: float | None) -> dict | None:
    """補算達標：次數未達門檻者，把差額全算失敗後仍嚴格高於第一名，才能上榜。"""
    if leader_rate is None:
        return None
    candidates = []
    for r in rows:
        count = attempts(r, spec)
        threshold = threshold_for(spec, team_sets.get(r["team_id"], 0))
        if not 0 < count < threshold:
            continue
        makeup_rate = r[spec.numerator] / threshold * spec.scale
        if makeup_rate > leader_rate:
            candidates.append(((-makeup_rate, -count, r["name"]), r))
    return min(candidates, key=lambda c: c[0])[1] if candidates else None


def _breakdown(row: Mapping) -> dict:
    return {key: row[key] for key in ("attack_points", "block_points", "serve_points")}


def _warn_scoring_mismatch(rows: Iterable[Mapping]) -> None:
    for r in rows:
        breakdown = _breakdown(r)
        if sum(breakdown.values()) != r["total_points"]:
            logger.warning("總得分與分項合計不符：player_id=%s 總得分=%s 分項=%s",
                           r["player_id"], r["total_points"], breakdown)


def _board(spec: BoardSpec, rows: list[dict], team_sets: Mapping[int, int], apply_makeup: bool = False) -> dict:
    if spec.kind == "rate":
        threshold = threshold_text(spec, team_sets)
    else:
        threshold = "只計舉球（S）" if spec.position == "S" else None
    if spec.position is not None:
        rows = [r for r in rows if r["position"] == spec.position]
    if spec.key == "total_points":
        # 先警告再濾 0：總得分 0、分項卻不是 0 的球員不上榜，但資料異常要留下紀錄
        _warn_scoring_mismatch(rows)
    if spec.kind == "count":
        rows = [r for r in rows if r[spec.key] > 0]
    tiebreak = {}
    makeup_ids: set[int] = set()
    candidate = None
    if spec.kind == "rate":
        per_set = spec.denominator == SETS
        qualified = []
        for r in rows:
            sets = team_sets.get(r["team_id"], 0)
            if attempts(r, spec) < threshold_for(spec, sets):
                continue
            result = measure(spec.key, r, sets=sets)
            if result.value is None:
                continue
            qualified.append({**r, spec.key: round(result.value, 2), "_measure": result})
            tiebreak[r["player_id"]] = result.numerator if per_set else result.denominator
        if spec.makeup and apply_makeup and qualified:
            leader_rate = max(r["_measure"].value for r in qualified)
        else:
            leader_rate = None
        candidate = makeup_candidate(spec, rows, team_sets, leader_rate) if spec.makeup and apply_makeup else None
        if candidate:
            makeup_ids.add(candidate["player_id"])
        rows = qualified
    ordered = sorted(rows, key=lambda r: (-r[spec.key], -tiebreak.get(r["player_id"], 0), r["name"]))
    ranks = rank_ordered([r[spec.key] for r in ordered])
    if candidate:
        result = measure(spec.key, candidate, sets=team_sets.get(candidate["team_id"], 0))
        ordered.insert(0, {**candidate, spec.key: round(result.value, 2), "_measure": result})
        ranks = [1] + [rank + 1 for rank in ranks]
    leaders = []
    for r, rank in zip(ordered, ranks):
        leader = {
            "rank": rank,
            "player_id": r["player_id"],
            "name": r["name"],
            "team_id": r["team_id"],
            "team_short": r["team_short"],
            "position": r["position"],
            "value": r[spec.key],
            "numerator": r["_measure"].numerator if spec.kind == "rate" else None,
            "denominator": r["_measure"].denominator if spec.kind == "rate" else None,
            "title": spec.title if rank == 1 else None,
            "makeup": r["player_id"] in makeup_ids,
        }
        if spec.key == "total_points":
            leader["breakdown"] = _breakdown(r)
        leaders.append(leader)
    return {"key": spec.key, "label": spec.label, "kind": spec.kind, "threshold": threshold,
            "position": spec.position, "rows": leaders}


def compute_leaders(rows: list[dict], team_sets: Mapping[int, int],
                    boards: Sequence[BoardSpec] = COUNT_BOARDS + RATE_BOARDS,
                    apply_makeup: bool = False) -> list[dict]:
    return [_board(spec, rows, team_sets, apply_makeup) for spec in boards]


VOLUME_RATE_KEYS = ("attack_success_rate", "receive_excellent_rate", "dig_excellent_rate", "set_excellent_rate")


def _median(values: list[float]) -> float | None:
    return round(median(values), 2) if values else None


def compute_volume_rates(rows: list[dict], team_sets: Mapping[int, int]) -> list[dict]:
    """量率散點：直接取同技術比率榜的上榜球員，門檻與舉球限 S 都與比率榜同一份邏輯。"""
    specs = {spec.key: spec for spec in RATE_BOARDS}
    result = []
    for key in VOLUME_RATE_KEYS:
        points = [
            {"player_id": r["player_id"], "name": r["name"], "team_id": r["team_id"],
             "team_short": r["team_short"], "position": r["position"], "count": r["denominator"],
             "rate": r["value"]}
            for r in _board(specs[key], rows, team_sets)["rows"]
        ]
        result.append({
            "key": key,
            "median_count": _median([p["count"] for p in points]),
            "median_rate": _median([p["rate"] for p in points]),
            "points": points,
        })
    return result


def regular_totals(games: Iterable[Game]) -> dict[int, dict]:
    totals: dict[int, dict] = {}
    for game in games:
        for row in (*game.home, *game.away):
            total = totals.setdefault(row["player_id"], {"games": 0, **{f: 0 for f in STAT_FIELDS}})
            total["games"] += has_played(row)
            for field in STAT_FIELDS:
                if total[field] is None or row[field] is None:
                    total[field] = None
                else:
                    total[field] += row[field]
    return totals


def count_team_sets(games: Iterable[Game], include_golden_set: bool = False) -> dict[int, int]:
    sets: dict[int, int] = {}
    for game in games:
        if game.match.sets is None:
            continue
        played = game.match.sets + (1 if include_golden_set and game.golden_set is not None else 0)
        for team_id in (game.match.home_team_id, game.match.away_team_id):
            sets[team_id] = sets.get(team_id, 0) + played
    return sets
