"""統計列不存賽事編號，讀取時依日期、組別與兩隊推導所屬賽事。現有資料全部對得回。
出現第一筆對不回的統計列，或同一天同兩隊打兩場時，應重新評估在寫入時記下賽事。
到時只需更換本模組的內部實作。
"""
import sqlite3
from dataclasses import dataclass

from src.utils.match_status import SET_COLS, set_pairs
from src.utils.teams import UnknownTeamError, resolve_team


@dataclass(frozen=True)
class Match:
    cup_id: int
    game_id: int
    gender: str
    date: str
    home_team_id: int
    away_team_id: int
    round_name: str | None
    sets: int | None
    home_points: int
    away_points: int

    @property
    def is_regular(self) -> bool:
        return (self.round_name or "").startswith("例行賽")

    def opponent_of(self, team_id: int) -> int:
        return self.away_team_id if team_id == self.home_team_id else self.home_team_id


@dataclass(frozen=True)
class Unmatched:
    reason: str
    found: int
    opponent_team_id: int | None


def _matches_by_teams(conn: sqlite3.Connection) -> dict[tuple, list[Match]]:
    matches = {}
    for cup, game_id, gender, date, home, away, round_name, home_sets, away_sets, *scores in conn.execute(
        f"""
        SELECT cup_id, game_id, gender, match_date, home_team_id, away_team_id, round_name,
               home_sets_won, away_sets_won, {", ".join(SET_COLS)}
        FROM matches WHERE is_golden_set = 0 AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL
        """
    ):
        pairs = set_pairs(scores)
        sets = None if home_sets is None or away_sets is None else home_sets + away_sets
        match = Match(cup, game_id, gender, date, home, away, round_name, sets,
                      sum(h for h, _ in pairs), sum(a for _, a in pairs))
        matches.setdefault((date, gender, frozenset((home, away))), []).append(match)
    return matches


class MatchLookup:
    def __init__(self, matches: dict[tuple, list[Match]], stats: dict[int, tuple],
                 opponents: dict[str, tuple[int, str] | None]):
        self._matches = matches
        self._stats = stats
        self._opponents = opponents

    @classmethod
    def load(cls, conn: sqlite3.Connection) -> "MatchLookup":
        opponents = {}
        for (name,) in conn.execute("SELECT DISTINCT opponent FROM player_match_stats"):
            try:
                opponents[name] = resolve_team(conn, name)
            except UnknownTeamError:
                opponents[name] = None
        stats = {
            stat_id: (date, team, gender, opponent)
            for stat_id, date, team, gender, opponent in conn.execute(
                """
                SELECT s.stat_id, s.match_date, r.team_id, r.gender, s.opponent
                FROM player_match_stats s
                JOIN roster_registrations r ON r.registration_id = s.registration_id
                """
            )
        }
        return cls(_matches_by_teams(conn), stats, opponents)

    def of_stat(self, stat_id: int) -> Match | Unmatched:
        date, team, gender, opponent = self._stats[stat_id]
        resolved = self._opponents[opponent]
        if resolved is None:
            return Unmatched("對手隊名無法解析", 0, None)
        opponent_id, opponent_gender = resolved
        if opponent_gender != gender:
            return Unmatched("對手組別與登錄組別不符", 0, None)
        candidates = self._matches.get((date, gender, frozenset((team, opponent_id))), [])
        if len(candidates) != 1:
            return Unmatched(f"對不回賽事（符合 {len(candidates)} 場）", len(candidates), opponent_id)
        return candidates[0]
