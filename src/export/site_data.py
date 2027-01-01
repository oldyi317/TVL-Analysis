import json
import logging
import re
import sqlite3
from datetime import date, datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from src.export.games import Game, load_games
from src.export.leaders import (
    compute_leaders, compute_match_top, compute_volume_rates, count_team_sets, regular_totals,
)
from src.export.metrics import measure
from src.export.opponent_splits import compute_player_splits, compute_team_records
from src.export.records import compute_records
from src.export.player_advanced import compute_advanced, distributions
from src.export.player_seasons import PLAY_FIELDS, STAT_FIELDS, Registration, SeasonRoster, SeasonTotals, compute_player_seasons
from src.export.standings import compute_standings
from src.export.team_advanced import compute_team_advanced
from src.export.thresholds import RATIO_KEYS
from src.export.venues import VENUES_PATH, load_venues, spelling_index, unmatched_venues
from src.utils.db_config import DB_PATH, PROJECT_ROOT, get_connection
from src.utils.match_lookup import Match, MatchLookup
from src.utils.match_status import HAS_RESULT_WHERE, set_pairs

DEFAULT_OUT_DIR = PROJECT_ROOT / "web" / "src" / "lib" / "data"
DEFAULT_PUSH_DIR = PROJECT_ROOT / "web" / "static" / "push"
TAIPEI = ZoneInfo("Asia/Taipei")
GROUP_BY_GENDER = {"M": "men", "F": "women"}
GROUP_ORDER = list(GROUP_BY_GENDER.values())
STANDINGS_NOTES: dict[tuple[int, str], str] = {}
WEEKDAYS = "一二三四五六日"
ROUND_NAME = re.compile(r"^(\S+?)\s*Week\s*(\d+)$")

logger = logging.getLogger(__name__)


def _seasons_payload(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        "SELECT cup_id, name, start_date, end_date FROM seasons ORDER BY cup_id"
    ).fetchall()
    if not rows:
        raise ValueError("seasons 表是空的，無法判定當季")
    seasons = [
        {"cup_id": cup_id, "name": name, "start_date": start, "end_date": end}
        for cup_id, name, start, end in rows
    ]
    return {"current_cup_id": seasons[-1]["cup_id"], "seasons": seasons}


def _cup_ids_by_team(conn: sqlite3.Connection) -> dict[tuple[int, str], list[int]]:
    rows = conn.execute(
        """
        SELECT team_id, gender, cup_id FROM (
            SELECT home_team_id AS team_id, gender, cup_id FROM matches
            UNION
            SELECT away_team_id AS team_id, gender, cup_id FROM matches
        )
        WHERE team_id IS NOT NULL
        ORDER BY cup_id
        """
    ).fetchall()
    result: dict[tuple[int, str], list[int]] = {}
    for team_id, gender, cup_id in rows:
        result.setdefault((team_id, gender), []).append(cup_id)
    return result


def _season_names_by_team(conn: sqlite3.Connection) -> dict[tuple[int, str], dict[int, tuple[str, str]]]:
    rows = conn.execute(
        "SELECT team_id, gender, cup_id, team_name, short_name FROM team_season_names"
    ).fetchall()
    result: dict[tuple[int, str], dict[int, tuple[str, str]]] = {}
    for team_id, gender, cup_id, team_name, short_name in rows:
        result.setdefault((team_id, gender), {})[cup_id] = (team_name, short_name)
    return result


def _names_by_cup(
    cup_ids: list[int], season_names: dict[int, tuple[str, str]], name: str, short_name: str
) -> dict[str, dict]:
    result = {}
    for cup_id in cup_ids:
        season_name, season_short = season_names.get(cup_id, (name, short_name))
        result[str(cup_id)] = {"name": season_name, "short_name": season_short}
    return result


def _teams_payload(conn: sqlite3.Connection) -> dict:
    cup_ids = _cup_ids_by_team(conn)
    season_names = _season_names_by_team(conn)
    rows = conn.execute(
        "SELECT team_id, gender, team_name, short_name, color, is_active FROM teams ORDER BY team_id"
    ).fetchall()
    teams = [
        {
            "team_id": team_id,
            "group": GROUP_BY_GENDER[gender],
            "name": team_name,
            "short_name": short_name or team_name,
            "color": color,
            "is_active": bool(is_active),
            "cup_ids": cup_ids.get((team_id, gender), []),
            "names_by_cup": _names_by_cup(
                cup_ids.get((team_id, gender), []),
                season_names.get((team_id, gender), {}),
                team_name,
                short_name or team_name,
            ),
        }
        for team_id, gender, team_name, short_name, color, is_active in rows
    ]
    teams.sort(key=lambda t: GROUP_ORDER.index(t["group"]))
    return {"teams": teams}


def _regular_results(conn: sqlite3.Connection, cup_id: int, gender: str) -> list[tuple]:
    return conn.execute(
        f"""
        SELECT home_team_id, away_team_id, home_sets_won, away_sets_won,
               home_set1, home_set2, home_set3, home_set4, home_set5,
               away_set1, away_set2, away_set3, away_set4, away_set5
        FROM matches
        WHERE cup_id = ? AND gender = ? AND is_golden_set = 0 AND round_name LIKE '例行賽%'
          AND {HAS_RESULT_WHERE}
        ORDER BY match_date, game_id
        """,
        (cup_id, gender),
    ).fetchall()


def _group_standings(conn: sqlite3.Connection, cup_id: int, gender: str) -> list[dict]:
    team_ids = conn.execute(
        """
        SELECT home_team_id FROM matches WHERE cup_id = ? AND gender = ? AND is_golden_set = 0
        UNION
        SELECT away_team_id FROM matches WHERE cup_id = ? AND gender = ? AND is_golden_set = 0
        """,
        (cup_id, gender, cup_id, gender),
    ).fetchall()
    return compute_standings([t for (t,) in team_ids if t is not None], _regular_results(conn, cup_id, gender))


def _standings_payload(conn: sqlite3.Connection) -> dict:
    cup_ids = [r[0] for r in conn.execute("SELECT cup_id FROM seasons ORDER BY cup_id")]
    standings = []
    for cup_id in cup_ids:
        for gender, group in GROUP_BY_GENDER.items():
            standings.append({
                "cup_id": cup_id,
                "group": group,
                "note": STANDINGS_NOTES.get((cup_id, gender)),
                "rows": _group_standings(conn, cup_id, gender),
            })
    return {"standings": standings}


def _current_team_names(conn: sqlite3.Connection) -> dict[tuple[int, str], tuple[str, str]]:
    return {
        (team_id, gender): (team_name, short_name or team_name)
        for team_id, gender, team_name, short_name in conn.execute(
            "SELECT team_id, gender, team_name, short_name FROM teams"
        )
    }


def _with_opponent(current: dict, gender: str, row: dict, names_by_team: dict) -> dict:
    opponent_id, cup_id = row.pop("opponent_id"), row.pop("cup_id")
    key = (opponent_id, gender)
    names = _names_by_cup([cup_id], names_by_team.get(key, {}), *current[key])[str(cup_id)]
    return {"opponent": {"team_id": opponent_id, **names, "cup_id": cup_id}, **row}


def _split_views(current: dict, gender: str, record: dict, season_names: dict) -> dict:
    return {
        "seasons": [
            {"cup_id": s["cup_id"], "rows": [_with_opponent(current, gender, r, season_names) for r in s["rows"]]}
            for s in record["seasons"]
        ],
        "all_time": [_with_opponent(current, gender, r, {}) for r in record["all_time"]],
    }


def _season_range(seasons_by_cup: dict[int, str], counted: set[int]) -> dict:
    return {
        "first_season": seasons_by_cup[min(counted)] if counted else None,
        "last_season": seasons_by_cup[max(counted)] if counted else None,
    }


def _team_opponents_payload(conn: sqlite3.Connection) -> dict:
    seasons_by_cup = {s["cup_id"]: s["name"] for s in _seasons_payload(conn)["seasons"]}
    season_names = _season_names_by_team(conn)
    current = _current_team_names(conn)

    teams = []
    counted: set[int] = set()
    for gender, group in GROUP_BY_GENDER.items():
        scopes = []
        unknown: set[int] = set()
        for cup_id in seasons_by_cup:
            ranked_ids = [r["team_id"] for r in _group_standings(conn, cup_id, gender)]
            unknown.update(t for t in ranked_ids if (t, gender) not in current)
            results = [
                r for r in _regular_results(conn, cup_id, gender)
                if (r[0], gender) in current and (r[1], gender) in current
            ]
            scopes.append((cup_id, [t for t in ranked_ids if (t, gender) in current], results))
        if unknown:
            logger.warning("對各隊戰績略過 teams 沒有的 team_id：%s %s", group, sorted(unknown))
        records, counted_cups = compute_team_records(scopes)
        counted |= counted_cups
        for team_id, record in sorted(records.items()):
            teams.append({"team_id": team_id, "group": group,
                          **_split_views(current, gender, record, season_names)})
    return {**_season_range(seasons_by_cup, counted), "teams": teams}


def _player_opponents_payload(conn: sqlite3.Connection, games: dict[tuple[int, str], dict[int, Game]]) -> dict:
    seasons_by_cup = {s["cup_id"]: s["name"] for s in _seasons_payload(conn)["seasons"]}
    season_names = _season_names_by_team(conn)
    current = _current_team_names(conn)
    players = []
    counted: set[int] = set()
    for gender, group in GROUP_BY_GENDER.items():
        scopes = []
        unknown: set[int] = set()
        last_cup: dict[int, int] = {}
        for cup_id in seasons_by_cup:
            ranked_ids = [r["team_id"] for r in _group_standings(conn, cup_id, gender)]
            appearances = []
            for game in games.get((cup_id, gender), {}).values():
                last_cup[game.match.home_team_id] = last_cup[game.match.away_team_id] = cup_id
                for row in (*game.home, *game.away):
                    opponent_id = game.match.opponent_of(row["team_id"])
                    if (opponent_id, gender) not in current:
                        unknown.add(opponent_id)
                        continue
                    appearances.append((row["player_id"], row["team_id"], opponent_id, row))
            scopes.append((cup_id, [t for t in ranked_ids if (t, gender) in current], appearances))
        if unknown:
            logger.warning("對各隊數據略過 teams 沒有的 team_id：%s %s", group, sorted(unknown))
        records, counted_cups = compute_player_splits(scopes, last_cup)
        counted |= counted_cups
        for player_id, record in records.items():
            players.append({"player_id": player_id, "group": group,
                            **_split_views(current, gender, record, season_names)})
    return {**_season_range(seasons_by_cup, counted), "players": sorted(players, key=lambda p: p["player_id"])}


def parse_round_name(round_name: str | None) -> tuple[str | None, int | None]:
    if not round_name:
        return None, None
    m = ROUND_NAME.match(round_name.strip())
    if not m:
        return round_name.strip(), None
    return m.group(1), int(m.group(2))


def _weekday(iso_date: str) -> str:
    return WEEKDAYS[date.fromisoformat(iso_date).weekday()]


def _match_entry(row: tuple) -> dict:
    (game_id, match_date, start_time, venue, round_name,
     home_id, away_id, home_sets_won, away_sets_won, home_win_prob, *scores) = row
    stage, week = parse_round_name(round_name)
    return {
        "game_id": game_id,
        "date": match_date,
        "weekday": _weekday(match_date),
        "start_time": start_time,
        "venue": venue,
        "stage": stage,
        "week": week,
        "home_team_id": home_id,
        "away_team_id": away_id,
        "sets": set_pairs(scores),
        "home_sets_won": home_sets_won,
        "away_sets_won": away_sets_won,
        "golden_set": None,
        "home_win_prob": home_win_prob,
    }


def _attach_golden_sets(entries: list[dict], golden_rows: list[tuple]) -> None:
    by_key: dict[tuple, list[dict]] = {}
    for e in entries:
        by_key.setdefault((e["date"], frozenset((e["home_team_id"], e["away_team_id"]))), []).append(e)
    for game_id, match_date, home_id, away_id, home_pts, away_pts in golden_rows:
        candidates = by_key.get((match_date, frozenset((home_id, away_id))), [])
        if len(candidates) != 1:
            raise ValueError(
                f"黃金決勝局 game_id={game_id} 同日同隊的母場次有 {len(candidates)} 場，無法對應"
            )
        parent = candidates[0]
        same_side = parent["home_team_id"] == home_id
        parent["golden_set"] = [home_pts, away_pts] if same_side else [away_pts, home_pts]


def _warn_unresolved_teams(conn: sqlite3.Connection, cup_id: int, gender: str) -> None:
    """隊名尚未進 team_seed 的場次 team_id 為 NULL，匯出略過並警告，不插補也不讓 schema 驗證失敗。"""
    rows = conn.execute(
        """
        SELECT game_id, home_team, away_team FROM matches
        WHERE cup_id = ? AND gender = ? AND (home_team_id IS NULL OR away_team_id IS NULL)
        ORDER BY game_id
        """,
        (cup_id, gender),
    ).fetchall()
    for game_id, home, away in rows:
        logger.warning(
            "隊伍未解析，略過匯出：cup_id=%s gender=%s game_id=%s %s vs %s（請補 sql/team_seed.sql）",
            cup_id, gender, game_id, home, away,
        )


def _group_matches(conn: sqlite3.Connection, cup_id: int, gender: str) -> list[dict]:
    _warn_unresolved_teams(conn, cup_id, gender)
    rows = conn.execute(
        """
        SELECT game_id, match_date, start_time, venue, round_name,
               home_team_id, away_team_id, home_sets_won, away_sets_won,
               (SELECT p.home_win_prob FROM match_predictions p WHERE p.match_id = matches.match_id
                ORDER BY length(p.model_version) DESC, p.model_version DESC, p.computed_at DESC LIMIT 1),
               home_set1, home_set2, home_set3, home_set4, home_set5,
               away_set1, away_set2, away_set3, away_set4, away_set5
        FROM matches
        WHERE cup_id = ? AND gender = ? AND is_golden_set = 0
          AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL
        ORDER BY match_date, game_id
        """,
        (cup_id, gender),
    ).fetchall()
    entries = [_match_entry(r) for r in rows]
    golden_rows = conn.execute(
        """
        SELECT game_id, match_date, home_team_id, away_team_id, home_set1, away_set1
        FROM matches
        WHERE cup_id = ? AND gender = ? AND is_golden_set = 1
          AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL
        """,
        (cup_id, gender),
    ).fetchall()
    _attach_golden_sets(entries, golden_rows)
    return entries


def _matches_payload(conn: sqlite3.Connection) -> dict:
    cup_ids = [r[0] for r in conn.execute("SELECT cup_id FROM seasons ORDER BY cup_id")]
    return {"matches": [
        {"cup_id": cup_id, "group": group, "matches": _group_matches(conn, cup_id, gender)}
        for cup_id in cup_ids
        for gender, group in GROUP_BY_GENDER.items()
    ]}


def _player_seasons(conn: sqlite3.Connection) -> dict[int, list[dict]]:
    sums = ", ".join(("CASE WHEN COUNT(s.sets_played) = COUNT(*) THEN SUM(s.sets_played) ELSE NULL END"
                      if f == "sets_played" else f"COALESCE(SUM(s.{f}), 0)") for f in STAT_FIELDS)
    played = " OR ".join(f"COALESCE(s.{f}, 0) <> 0" for f in PLAY_FIELDS)
    totals = {
        (player_id, cup_id): SeasonTotals(games, tuple(stats))
        for player_id, cup_id, games, *stats in conn.execute(
            f"""
            SELECT r.player_id, r.cup_id, SUM(CASE WHEN {played} THEN 1 ELSE 0 END), {sums}
            FROM player_match_stats s
            JOIN roster_registrations r ON r.registration_id = s.registration_id
            WHERE s.is_golden_set = 0
            GROUP BY r.player_id, r.cup_id
            """
        )
    }
    registrations = [
        Registration(*row)
        for row in conn.execute(
            """
            SELECT player_id, cup_id, team_id, jersey_number, position, week_start_date, registration_id
            FROM roster_registrations
            """
        )
    ]
    season_rosters = [
        SeasonRoster(*row)
        for row in conn.execute("SELECT player_id, cup_id, team_id, jersey_number, position FROM season_rosters")
    ]
    return compute_player_seasons(totals, registrations, season_rosters)


def _players_payload(conn: sqlite3.Connection) -> dict:
    seasons = _player_seasons(conn)
    rows = conn.execute(
        "SELECT player_id, gender, name, height_cm, weight_kg FROM players ORDER BY player_id"
    ).fetchall()
    players = [
        {
            "player_id": player_id,
            "group": GROUP_BY_GENDER[gender],
            "name": name,
            "height_cm": height,
            "weight_kg": weight,
            "seasons": seasons.get(player_id, []),
        }
        for player_id, gender, name, height, weight in rows
    ]
    players.sort(key=lambda p: GROUP_ORDER.index(p["group"]))
    return {"players": players}


def _advanced_scopes(conn: sqlite3.Connection) -> list[tuple[int, str, list[dict]]]:
    """有統計列的球員賽季合計，依 (賽季, 組別) 分池，池內依 player_id 排序。"""
    genders = dict(conn.execute("SELECT player_id, gender FROM players"))
    scopes: dict[tuple[int, str], list[dict]] = {}
    for player_id, seasons in _player_seasons(conn).items():
        for season in seasons:
            if season["games"] == 0:
                continue
            position = season["position"] or season["season_roster_position"]
            scopes.setdefault((season["cup_id"], genders[player_id]), []).append(
                {"player_id": player_id, **season, "position": position})
    ordered = sorted(scopes, key=lambda scope: (scope[0], GROUP_ORDER.index(GROUP_BY_GENDER[scope[1]])))
    return [(cup_id, gender, sorted(scopes[(cup_id, gender)], key=lambda r: r["player_id"])) for cup_id, gender in ordered]


def _advanced_entry(cup_id: int, group: str, result: dict) -> dict:
    return {
        "player_id": result["player_id"],
        "cup_id": cup_id,
        "group": group,
        "position": result["position"],
        "games": result["games"],
        "team_sets": result["team_sets"],
        "below_threshold": result["below_threshold"],
        "eligible": [key for key in RATIO_KEYS if key in result["eligible"]],
        "ratios": {
            key: {"numerator": metric.numerator, "denominator": metric.denominator,
                  "value": round(metric.value, 2) if metric.value is not None else None}
            for key, metric in result["ratios"].items()
        },
        "pr": result["pr"],
    }


def _distribution_entry(cup_id: int, group: str, position: str, metrics: dict[str, list[float]]) -> dict:
    return {
        "cup_id": cup_id,
        "group": group,
        "position": position,
        "metrics": {
            key: {"median": round(median(values), 2) if values else None, "values": [round(v, 2) for v in values]}
            for key, values in metrics.items()
        },
    }


def _player_advanced_payload(conn: sqlite3.Connection, games: dict[tuple[int, str], dict[int, Game]]) -> dict:
    players: list[dict] = []
    dists: list[dict] = []
    for cup_id, gender, rows in _advanced_scopes(conn):
        group = GROUP_BY_GENDER[gender]
        results = compute_advanced(rows, count_team_sets(games.get((cup_id, gender), {}).values()))
        players.extend(_advanced_entry(cup_id, group, r) for r in results)
        dists.extend(
            _distribution_entry(cup_id, group, position, metrics)
            for position, metrics in sorted(distributions(results).items())
        )
    return {"players": players, "distributions": dists}


def _rosters_payload(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        """
        SELECT cup_id, gender, team_id, week_label, week_start_date,
               player_id, jersey_number, position, source
        FROM roster_registrations
        ORDER BY cup_id, gender, team_id, week_start_date IS NULL, week_start_date, week_label,
                 jersey_number IS NULL, jersey_number, player_id
        """
    ).fetchall()
    rosters: dict[tuple, dict] = {}
    weeks: dict[tuple, dict] = {}

    def team_roster(cup_id, gender, team_id):
        team_key = (cup_id, gender, team_id)
        if team_key not in rosters:
            rosters[team_key] = {
                "cup_id": cup_id, "group": GROUP_BY_GENDER[gender], "team_id": team_id,
                "weeks": [], "season_roster": [],
            }
        return rosters[team_key]

    for cup_id, gender, team_id, label, start, player_id, jersey, position, source in rows:
        roster = team_roster(cup_id, gender, team_id)
        week_key = (cup_id, gender, team_id, label, start)
        if week_key not in weeks:
            weeks[week_key] = {"week_label": label, "week_start_date": start, "players": []}
            roster["weeks"].append(weeks[week_key])
        weeks[week_key]["players"].append(
            {"player_id": player_id, "jersey_number": jersey, "position": position, "source": source}
        )
    season_rows = conn.execute(
        """
        SELECT cup_id, gender, team_id, player_id, jersey_number, position
        FROM season_rosters
        ORDER BY cup_id, gender, team_id, jersey_number IS NULL, jersey_number, player_id
        """
    ).fetchall()
    for cup_id, gender, team_id, player_id, jersey, position in season_rows:
        team_roster(cup_id, gender, team_id)["season_roster"].append(
            {"player_id": player_id, "jersey_number": jersey, "position": position}
        )
    ordered = sorted(rosters.values(), key=lambda r: (r["cup_id"], GROUP_ORDER.index(r["group"]), r["team_id"]))
    return {"rosters": ordered}


PLAYER_GAME_METRICS = (
    "attack_success_rate", "serve_point_rate", "blocks_per_set",
    "receive_excellent_rate", "dig_excellent_rate", "set_excellent_rate",
)


def _regular_stat_row(row: dict, sets: int | None) -> dict:
    metrics = {}
    for key in PLAYER_GAME_METRICS:
        numerator, denominator, value = measure(key, row, sets=sets)
        metrics[key] = [numerator, denominator, round(value, 2) if value is not None else None]
    return {**row, "metrics": metrics}


def _box_score(game: Game, names: dict[int, str]) -> dict:
    golden = game.golden_set
    return {
        "game_id": game.match.game_id,
        "home": [_regular_stat_row(row, game.match.sets) for row in game.home],
        "away": [_regular_stat_row(row, game.match.sets) for row in game.away],
        "golden_set": {"home": golden.home, "away": golden.away} if golden else None,
        "top_performers": compute_match_top((*game.home, *game.away), names),
    }


def _box_scores_payload(conn: sqlite3.Connection, games: dict[tuple[int, str], dict[int, Game]]) -> dict:
    cup_ids = [r[0] for r in conn.execute("SELECT cup_id FROM seasons ORDER BY cup_id")]
    names = _player_names(conn)
    box_scores = []
    for cup_id in cup_ids:
        for gender, group in GROUP_BY_GENDER.items():
            ordered = sorted(games.get((cup_id, gender), {}).values(), key=lambda g: (g.match.date, g.match.game_id))
            box_scores.append({
                "cup_id": cup_id,
                "group": group,
                "games": [_box_score(game, names) for game in ordered],
            })
    return {"box_scores": box_scores}


def _player_names(conn: sqlite3.Connection) -> dict[int, str]:
    return dict(conn.execute("SELECT player_id, name FROM players"))


def _team_shorts(conn: sqlite3.Connection) -> dict[tuple[int, str], str]:
    return {
        (team_id, gender): short_name or team_name
        for team_id, gender, team_name, short_name in conn.execute(
            "SELECT team_id, gender, team_name, short_name FROM teams"
        )
    }


def _regular_complete(conn: sqlite3.Connection) -> dict[tuple[int, str], tuple[int, int, set[int]]]:
    found: dict[tuple[int, str], tuple[int, int, set[int]]] = {}
    for cup_id, gender, game_id, has_result in conn.execute(
        f"""
        SELECT cup_id, gender, game_id, {HAS_RESULT_WHERE}
        FROM matches WHERE is_golden_set = 0 AND round_name LIKE '例行賽%'
        """
    ):
        total, scored, ids = found.get((cup_id, gender), (0, 0, set()))
        found[(cup_id, gender)] = (total + 1, scored + has_result, ids | {game_id})
    return found


def _leaders_payload(conn: sqlite3.Connection, games: dict[tuple[int, str], dict[int, Game]]) -> dict:
    names = _player_names(conn)
    shorts = _team_shorts(conn)
    leaders = []
    schedule = _regular_complete(conn)
    for cup_id, gender, rows in _advanced_scopes(conn):
        regular = [g for g in games.get((cup_id, gender), {}).values() if g.match.is_regular]
        dates = [g.match.date for g in regular]
        totals = regular_totals(regular)
        team_sets = count_team_sets(regular)
        total, scored, scheduled_ids = schedule.get((cup_id, gender), (0, 0, set()))
        regular_complete = total > 0 and total == scored and scheduled_ids <= {g.match.game_id for g in regular}
        named = [
            {**{k: r[k] for k in ("player_id", "team_id", "position")}, **totals[r["player_id"]],
             "name": names[r["player_id"]], "team_short": shorts[(r["team_id"], gender)]}
            for r in rows if r["player_id"] in totals
        ]
        leaders.append({
            "cup_id": cup_id,
            "group": GROUP_BY_GENDER[gender],
            "scope": "regular",
            "through_date": max(dates, default=None),
            "games": len(dates),
            "boards": compute_leaders(named, team_sets, apply_makeup=regular_complete),
            "volume_rates": compute_volume_rates(named, team_sets),
        })
    return {"leaders": leaders}


def _season_short(season_names_by_team: dict, shorts: dict, team_id: int, gender: str, cup_id: int) -> str:
    season_name = season_names_by_team.get((team_id, gender), {}).get(cup_id)
    return season_name[1] if season_name else shorts[(team_id, gender)]


def _records_payload(conn: sqlite3.Connection, lookup: MatchLookup) -> dict:
    seasons = _seasons_payload(conn)
    season_names = {s["cup_id"]: s["name"] for s in seasons["seasons"]}
    players = _player_names(conn)
    shorts = _team_shorts(conn)
    season_names_by_team = _season_names_by_team(conn)
    fields = PLAY_FIELDS
    match_rows: dict[str, list[dict]] = {gender: [] for gender in GROUP_BY_GENDER}
    for stat_id, gender, cup_id, player_id, team_id, match_date, opponent, *values in conn.execute(
        f"""
        SELECT s.stat_id, r.gender, r.cup_id, r.player_id, r.team_id, s.match_date, s.opponent,
               {", ".join(f"s.{f}" for f in fields)}
        FROM player_match_stats s
        JOIN roster_registrations r ON r.registration_id = s.registration_id
        WHERE s.is_golden_set = 0 AND r.cup_id IN (SELECT cup_id FROM seasons)
        ORDER BY s.match_date, s.stat_id
        """
    ):
        match = lookup.of_stat(stat_id)
        if isinstance(match, Match):
            opponent_id = match.opponent_of(team_id)
            game_id = match.game_id if match.cup_id == cup_id else None
        else:
            opponent_id = match.opponent_team_id
            game_id = None
        if opponent_id is not None:
            opponent = _season_short(season_names_by_team, shorts, opponent_id, gender, cup_id)
        match_rows[gender].append({
            "player_id": player_id, "name": players[player_id], "cup_id": cup_id,
            "season": season_names[cup_id], "in_progress": cup_id == seasons["current_cup_id"],
            "team_id": team_id, "match_date": match_date, "stats": dict(zip(fields, values)),
            "team_short": _season_short(season_names_by_team, shorts, team_id, gender, cup_id),
            "opponent": opponent,
            "game_id": game_id,
        })
    records = []
    for gender, group in GROUP_BY_GENDER.items():
        rows = match_rows[gender]
        if not rows:
            records.append({"group": group, "coverage": None, "boards": []})
            continue
        cups = {r["cup_id"] for r in rows}
        records.append({
            "group": group,
            "coverage": {
                "first_season": season_names[min(cups)],
                "season_count": len(cups),
                "through_date": rows[-1]["match_date"],
            },
            "boards": compute_records(rows),
        })
    return {"records": records}


def _team_advanced_payload(games: dict[tuple[int, str], dict[int, Game]]) -> dict:
    team_advanced = []
    for cup_id, gender in sorted(games, key=lambda k: (k[0], GROUP_ORDER.index(GROUP_BY_GENDER[k[1]]))):
        team_advanced.append({
            "cup_id": cup_id,
            "group": GROUP_BY_GENDER[gender],
            "teams": compute_team_advanced(games[(cup_id, gender)].values()),
        })
    return {"team_advanced": team_advanced}


def _use_official_venue_names(matches: dict, venue_by_spelling: dict[str, dict]) -> None:
    for block in matches["matches"]:
        for entry in block["matches"]:
            venue = venue_by_spelling.get(entry["venue"])
            if venue:
                entry["venue"] = venue["name"]


def _warn_unmatched_venues(conn: sqlite3.Connection, venue_by_spelling: dict[str, dict]) -> None:
    for row in unmatched_venues(conn, venue_by_spelling):
        logger.warning(
            "場館表對不到：%s（%s，%s 場），請補 src/export/venues.json",
            row["venue"], row["season"], row["matches"],
        )


def _venues_payload(venues: list[dict]) -> dict:
    fields = ("name", "short_name", "county", "lat", "lon")
    return {"venues": [{field: venue[field] for field in fields} for venue in venues]}


def _generated_at() -> str:
    return datetime.now(TAIPEI).replace(microsecond=0).isoformat()


def _site_payload() -> dict:
    return {"generated_at": _generated_at()}


def _push_matches_payload(conn: sqlite3.Connection, seasons: dict, matches: dict) -> dict:
    cup_id = seasons["current_cup_id"]
    season = next(s["name"] for s in seasons["seasons"] if s["cup_id"] == cup_id)
    season_names = _season_names_by_team(conn)
    shorts = _team_shorts(conn)
    entries = []
    for gender, group in GROUP_BY_GENDER.items():
        block = next(b for b in matches["matches"] if b["cup_id"] == cup_id and b["group"] == group)
        entries += [
            {
                "group": group,
                "game_id": m["game_id"],
                "date": m["date"],
                "start_time": m["start_time"],
                "home": _season_short(season_names, shorts, m["home_team_id"], gender, cup_id),
                "away": _season_short(season_names, shorts, m["away_team_id"], gender, cup_id),
                "home_sets_won": m["home_sets_won"],
                "away_sets_won": m["away_sets_won"],
                "home_win_prob": m["home_win_prob"],
            }
            for m in block["matches"]
        ]
    return {
        "version": 1,
        "generated_at": _generated_at(),
        "cup_id": cup_id,
        "links": {
            "men": f"/{season}/men/matches/",
            "women": f"/{season}/women/matches/",
            "both": "/matches/",
        },
        "matches": entries,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_site_data(
    db_path: Path, out_dir: Path, push_dir: Path | None = None, venues_path: Path = VENUES_PATH
) -> None:
    venues = load_venues(venues_path)
    venue_by_spelling = spelling_index(venues)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path=db_path)
    try:
        seasons = _seasons_payload(conn)
        _write_json(out_dir / "seasons.json", seasons)
        _write_json(out_dir / "teams.json", _teams_payload(conn))
        _write_json(out_dir / "standings.json", _standings_payload(conn))
        _write_json(out_dir / "team_opponents.json", _team_opponents_payload(conn))
        matches = _matches_payload(conn)
        _use_official_venue_names(matches, venue_by_spelling)
        _warn_unmatched_venues(conn, venue_by_spelling)
        _write_json(out_dir / "matches.json", matches)
        _write_json(out_dir / "players.json", _players_payload(conn))
        lookup = MatchLookup.load(conn)
        games = load_games(conn, lookup)
        _write_json(out_dir / "player_opponents.json", _player_opponents_payload(conn, games))
        _write_json(out_dir / "player_advanced.json", _player_advanced_payload(conn, games))
        _write_json(out_dir / "rosters.json", _rosters_payload(conn))
        _write_json(out_dir / "box_scores.json", _box_scores_payload(conn, games))
        _write_json(out_dir / "leaders.json", _leaders_payload(conn, games))
        _write_json(out_dir / "records.json", _records_payload(conn, lookup))
        _write_json(out_dir / "team_advanced.json", _team_advanced_payload(games))
        _write_json(out_dir / "venues.json", _venues_payload(venues))
        _write_json(out_dir / "site.json", _site_payload())
        if push_dir is not None:
            push_dir.mkdir(parents=True, exist_ok=True)
            _write_json(push_dir / "matches.json", _push_matches_payload(conn, seasons, matches))
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    export_site_data(DB_PATH, DEFAULT_OUT_DIR, DEFAULT_PUSH_DIR)
    print(f"已匯出到 {DEFAULT_OUT_DIR}，推播賽事檔寫到 {DEFAULT_PUSH_DIR}")
