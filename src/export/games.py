import logging
import sqlite3
from dataclasses import dataclass

from src.export.player_seasons import STAT_FIELDS
from src.utils.match_lookup import Match, MatchLookup, Unmatched

logger = logging.getLogger(__name__)


@dataclass
class GoldenSet:
    home: list[dict]
    away: list[dict]


@dataclass
class Game:
    match: Match
    home: list[dict]
    away: list[dict]
    golden_set: GoldenSet | None = None


def _stat_entry(player_id: int, team_id: int, jersey, position, *values) -> dict:
    return {
        "player_id": player_id, "team_id": team_id, "jersey_number": jersey, "position": position,
        **dict(zip(STAT_FIELDS, values)),
    }


def load_games(conn: sqlite3.Connection, lookup: MatchLookup) -> dict[tuple[int, str], dict[int, Game]]:
    sums = ", ".join((f"s.{f}" if f == "sets_played" else f"COALESCE(s.{f}, 0)") for f in STAT_FIELDS)
    stat_rows = conn.execute(
        f"""
        SELECT s.stat_id, s.match_date, r.team_id, r.gender, s.opponent, s.is_golden_set,
               r.player_id, r.jersey_number, r.position, {sums}
        FROM player_match_stats s
        JOIN roster_registrations r ON r.registration_id = s.registration_id
        ORDER BY r.jersey_number IS NULL, r.jersey_number, r.player_id, s.stat_id
        """
    )
    games: dict[tuple[int, str], dict[int, Game]] = {}
    for stat_id, match_date, team_id, gender, opponent, golden, player_id, *rest in stat_rows:
        match = lookup.of_stat(stat_id)
        if isinstance(match, Unmatched):
            logger.warning(
                "統計列排除 stat_id=%s match_date=%s team_id=%s opponent=%s：%s",
                stat_id, match_date, team_id, opponent, match.reason,
            )
            continue
        group = games.setdefault((match.cup_id, gender), {})
        if match.game_id not in group:
            group[match.game_id] = Game(match, [], [])
        game = group[match.game_id]
        sides = game
        if golden:
            if game.golden_set is None:
                game.golden_set = GoldenSet([], [])
            sides = game.golden_set
        rows = sides.home if team_id == match.home_team_id else sides.away
        rows.append(_stat_entry(player_id, team_id, *rest))
    return games
