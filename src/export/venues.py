"""場館表的讀取與比對：官網的寫法整串原樣對回場館。

python -m src.export.venues 印出資料庫裡沒對到的寫法（JSON 清單）。
"""

import argparse
import json
import sqlite3
from pathlib import Path

from src.utils.db_config import DB_PATH, get_connection

VENUES_PATH = Path(__file__).with_name("venues.json")


def load_venues(path: Path = VENUES_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["venues"]


def spelling_index(venues: list[dict]) -> dict[str, dict]:
    return {spelling: venue for venue in venues for spelling in (venue["name"], *venue["aliases"])}


def unmatched_venues(conn: sqlite3.Connection, venue_by_spelling: dict[str, dict]) -> list[dict]:
    rows = conn.execute(
        """
        SELECT m.venue, COALESCE(s.name, 'cup ' || m.cup_id) AS season, COUNT(*)
        FROM matches m LEFT JOIN seasons s ON s.cup_id = m.cup_id
        WHERE m.venue <> '' AND m.is_golden_set = 0
        GROUP BY m.venue, m.cup_id
        ORDER BY m.cup_id, m.venue
        """
    ).fetchall()
    return [
        {"venue": venue, "season": season, "matches": count}
        for venue, season, count in rows if venue not in venue_by_spelling
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="列出資料庫裡場館表對不到的寫法")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--venues", type=Path, default=VENUES_PATH)
    args = parser.parse_args(argv)
    conn = get_connection(db_path=args.db)
    try:
        rows = unmatched_venues(conn, spelling_index(load_venues(args.venues)))
    finally:
        conn.close()
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
