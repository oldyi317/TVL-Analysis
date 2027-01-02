import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import requests
from jsonschema import Draft202012Validator, FormatChecker

from src.etl import official_site
from src.export.site_data import export_site_data
from src.utils.teams import apply_team_seed

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SQL = ROOT / "sql" / "schema.sql"
REGULAR = "例行賽 Week 1"
STAT_COLUMNS = [
    "sets_played", "attack_total", "attack_points", "block_points", "serve_total", "serve_points",
    "receive_total", "receive_excellent", "dig_total", "dig_excellent", "set_total", "set_excellent",
    "total_points",
]


@pytest.fixture
def tmp_db_path(tmp_path) -> Path:
    """回傳隔離的 SQLite 檔案路徑，測試用，不觸碰正式 DB。"""
    return tmp_path / "test.db"


def connect_seeded(db_path):
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))
    apply_team_seed(conn)
    return conn


def _set_scores(sets_won, sets_lost, win_pts, lose_pts):
    winner = [win_pts] * sets_won + [lose_pts] * sets_lost
    loser = [lose_pts] * sets_won + [win_pts] * sets_lost
    pad = [None] * (5 - len(winner))
    return winner + pad, loser + pad


def match(game_id, home, away, home_sets_won, away_sets_won, *, date="2025-11-01", cup=21,
          gender="M", round_name=REGULAR, golden=0, pts=(25, 20)):
    if home_sets_won > away_sets_won:
        home_sets, away_sets = _set_scores(home_sets_won, away_sets_won, *pts)
    else:
        away_sets, home_sets = _set_scores(away_sets_won, home_sets_won, *pts)
    return (game_id, gender, cup, date, round_name, golden, home, away, home, away,
            home_sets_won, away_sets_won, *home_sets, *away_sets)


def unplayed(game_id, home, away, **kw):
    row = list(match(game_id, home, away, 3, 0, **kw))
    row[10:] = [None] * (len(row) - 10)
    return tuple(row)


def insert_matches(conn, rows):
    conn.executemany(
        """
        INSERT INTO matches (game_id, gender, cup_id, match_date, round_name, is_golden_set,
                             home_team, away_team, home_team_id, away_team_id,
                             home_sets_won, away_sets_won,
                             home_set1, home_set2, home_set3, home_set4, home_set5,
                             away_set1, away_set2, away_set3, away_set4, away_set5)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        [(r[0], r[1], r[2], r[3], r[4], r[5], str(r[6]), str(r[7]), *r[8:]) for r in rows],
    )


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


def match_page_with_sets(home_sets, away_sets, golden=False) -> str:
    """把打完的頁面換成指定比分，還沒打的局留空。
    #395 在 2026-12-12、12-13 存下的進行中頁面與打完的頁面版面相同，還沒打的局也留空。
    官網剛開的局先顯示 0、0，Total 欄只加打完的局。"""
    html = (ROOT / "tests" / "fixtures" / "match_game_sample.html").read_text(encoding="utf-8")
    for team, scores in (("屏東台電男排", home_sets), ("雲林美津濃", away_sets)):
        cells = [str(s) for s in scores] + [""] * (5 - len(scores)) + [str(sum(scores))]
        row = f"<tr><td>{team}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
        html, replaced = re.subn(rf"<tr><td>{team}</td>.*?</tr>", row, html)
        assert replaced == 1
    if golden:
        html = html.replace("Game 301", "Game 301-1 (黃金決勝局)")
    return html


def seed_player(conn, player_id, name, gender="M", height=None, weight=None):
    conn.execute(
        "INSERT INTO players (player_id, name, gender, height_cm, weight_kg) VALUES (?, ?, ?, ?, ?)",
        (player_id, name, gender, height, weight),
    )


def seed_registration(conn, reg_id, player_id, team_id, cup_id=21, week="例行賽 Week 1", week_start="2025-11-01",
                      jersey=None, position=None, gender="M", source="match_page"):
    conn.execute(
        """
        INSERT INTO roster_registrations (registration_id, player_id, team_id, gender, cup_id, week_label,
                                          week_start_date, jersey_number, position, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (reg_id, player_id, team_id, gender, cup_id, week, week_start, jersey, position, source),
    )


def seed_season_roster(conn, player_id, team_id, cup_id=22, jersey=None, position=None, gender="M"):
    conn.execute(
        "INSERT INTO season_rosters (player_id, team_id, gender, cup_id, jersey_number, position) VALUES (?, ?, ?, ?, ?, ?)",
        (player_id, team_id, gender, cup_id, jersey, position),
    )


def seed_stat(conn, reg_id, values, match_date="2025-11-01", opponent="雲林美津濃", golden=0):
    conn.execute(
        f"""
        INSERT INTO player_match_stats (registration_id, match_date, opponent, is_golden_set, {", ".join(STAT_COLUMNS)})
        VALUES (?, ?, ?, ?, {", ".join("?" * len(STAT_COLUMNS))})
        """,
        (reg_id, match_date, opponent, golden, *values),
    )


@pytest.fixture
def export_json(tmp_db_path, tmp_path):
    """建 seed DB → 跑匯出器 → 讀指定 JSON 並用 web/schema 驗證，回傳 (payload, out_dir)。"""
    def run(build, name):
        conn = connect_seeded(tmp_db_path)
        build(conn)
        conn.commit()
        conn.close()
        out_dir = tmp_path / "out"
        export_site_data(tmp_db_path, out_dir)
        payload = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
        schema = json.loads((ROOT / "web" / "schema" / f"{name}.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
        return payload, out_dir
    return run


@pytest.fixture(autouse=True)
def block_network_requests(monkeypatch):
    blocked_urls: list[str] = []

    def _blocked_send(self, request, *args, **kwargs):
        url = getattr(request, "url", str(request))
        blocked_urls.append(url)
        raise RuntimeError(f"測試不得連外：{url}")

    monkeypatch.setattr(requests.sessions.Session, "send", _blocked_send)
    yield blocked_urls
    if blocked_urls:
        pytest.fail(f"測試不得連外：{', '.join(blocked_urls)}")


def http_error(status_code: int, url: str = "") -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    response.url = url
    return requests.HTTPError(f"{status_code} HTTP Error: {url}", response=response)


@pytest.fixture
def fake_official_site(monkeypatch):
    missing_urls = []

    def install(pages: dict[str, str | Exception]) -> list[str]:
        requested = []

        def fetch_html(url):
            requested.append(url)
            if url not in pages:
                missing_urls.append(url)
                raise AssertionError(f"假官網未列出網址：{url}")
            result = pages[url]
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(official_site, "fetch_html", fetch_html)
        return requested

    yield install
    if missing_urls:
        pytest.fail(f"假官網未列出網址：{', '.join(missing_urls)}")


def run_issue_script(
    tmp_path: Path,
    command: list[str],
    open_titles: tuple[str, ...] | list[str] = (),
    list_exit: int = 0,
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, list[str], str, list[str]]:
    """以假的 gh 跑開 issue 的腳本；回傳結果、gh issue create 收到的參數（每個一行）、內文與所有 gh 呼叫紀錄。"""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    titles = tmp_path / "titles.txt"
    titles.write_text("".join(t + "\n" for t in open_titles), encoding="utf-8")
    calls = tmp_path / "gh_calls.txt"
    create_args = tmp_path / "create_args.txt"
    create_body = tmp_path / "create_body.txt"
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{calls}"\n'
        f'if [ "$1 $2" = "issue list" ]; then cat "{titles}"; exit {list_exit}; fi\n'
        f'if [ "$1 $2" = "issue create" ]; then printf "%s\\n" "$@" > "{create_args}"; cat > "{create_body}"; exit 0; fi\n'
        "exit 99\n",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "oldyi317/TVL-Analysis",
        "GITHUB_RUN_ID": "123",
        **(extra_env or {}),
    }
    result = subprocess.run(command, env=env, timeout=30, capture_output=True, text=True)
    args = create_args.read_text(encoding="utf-8").splitlines() if create_args.exists() else []
    body = create_body.read_text(encoding="utf-8") if create_body.exists() else ""
    called = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return result, args, body, called


FAKE_GH = f"""#!{sys.executable}
import json
import os
import sys

with open(os.environ["GH_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")

with open(os.environ["GH_ROUTES"], encoding="utf-8") as f:
    routes = json.load(f)

args = sys.argv[1:]
if len(args) < 2 or args[0] != "api":
    sys.stderr.write(f"unexpected gh command: {{args}}\\n")
    sys.exit(1)

route = routes.get(args[1])
if route is None:
    sys.stderr.write(f"unmocked endpoint: {{args[1]}}\\n")
    sys.exit(1)

if route.get("stderr"):
    sys.stderr.write(route["stderr"])
if "raw" in route:
    sys.stdout.write(route["raw"])
elif "body" in route:
    sys.stdout.write(json.dumps(route["body"]))
sys.exit(route.get("exit_code", 0))
"""


def setup_fake_gh(tmp_path, monkeypatch, routes):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh_path = bin_dir / "gh"
    gh_path.write_text(FAKE_GH, encoding="utf-8")
    gh_path.chmod(0o755)

    log_path = tmp_path / "gh.log"
    log_path.write_text("", encoding="utf-8")
    routes_path = tmp_path / "routes.json"
    routes_path.write_text(json.dumps(routes), encoding="utf-8")

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("GH_LOG", str(log_path))
    monkeypatch.setenv("GH_ROUTES", str(routes_path))
    return log_path


@pytest.fixture(autouse=True)
def _own_machine_lock(tmp_path, monkeypatch):
    # verify.sh 拿著真的全機鎖跑 pytest：不隔開的話，跑腳本的測試會去排那把鎖
    monkeypatch.setenv("MACHINE_HEAVY_LOCK", str(tmp_path / "machine-heavy.lock"))
    for name in ("SKIP", "WAIT_SECONDS", "REPORT_SECONDS"):
        monkeypatch.delenv(f"MACHINE_HEAVY_LOCK_{name}", raising=False)
