"""交付指標（ADR 0018、docs/ops/delivery-metrics.md）：check 檢查救火 PR 的標記，供 .github/workflows/incident-marks.yml 執行；report 從 GitHub REST API 按月印出交付頻率、每日更新、前置時間與 PR 大小。"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

TAIPEI = timezone(timedelta(hours=8))
INCIDENT_LABEL = "incident"
FIXES_DEPLOY = "Fixes-deploy:"
DETECTED = "Detected:"
FIXES_DEPLOY_FORMAT = "`Fixes-deploy: #<失敗交付的 PR 編號>`（可多行，一行一個）"
DETECTED_FORMAT = "`Detected: YYYY-MM-DD HH:MM`（台北時間，恰好一行）"


REPO = "oldyi317/TVL-Analysis"
START_MONTH = (2026, 10)
DAILY_UPDATE_SINCE = "2026-09-30T16:00:00Z"  # 台北時間 2026-10-01 00:00:00
DAILY_UPDATE_BOT = "github-actions[bot]"
PER_PAGE = 100

HEADERS = (
    "月份",
    "交付",
    "每日更新",
    "前置時間中位數（小時）",
    "前置時間件數",
    "PR 大小中位數",
    "PR 大小最大值",
)


class GhError(RuntimeError):
    pass


def _gh_api(endpoint: str):
    try:
        proc = subprocess.run(["gh", "api", endpoint], capture_output=True, text=True)
    except OSError as e:
        raise GhError(f"呼叫 gh 失敗：{e}") from e
    if proc.returncode != 0:
        raise GhError(f"gh api {endpoint} 失敗（exit {proc.returncode}）：{proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except ValueError as e:
        raise GhError(f"gh api {endpoint} 回傳不是 JSON：{e}") from e


def _gh_api_paginated(endpoint: str) -> list:
    items = []
    sep = "&" if "?" in endpoint else "?"
    page = 1
    while True:
        batch = _gh_api(f"{endpoint}{sep}per_page={PER_PAGE}&page={page}")
        if not isinstance(batch, list):
            raise GhError(f"gh api {endpoint} 回傳不是陣列")
        items.extend(batch)
        if len(batch) < PER_PAGE:
            return items
        page += 1


def _taipei_month(raw: str) -> tuple[int, int]:
    local = datetime.fromisoformat(raw).astimezone(TAIPEI)
    return (local.year, local.month)


def _month_range(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    months = [start]
    while months[-1] < end:
        year, month = months[-1]
        months.append((year + 1, 1) if month == 12 else (year, month + 1))
    return months


def _format_median(values: list[float], fmt: str) -> str:
    return format(statistics.median(values), fmt) if values else "—"


def _lead_hours(number: int, merged_at: str) -> float | None:
    commits = _gh_api_paginated(f"repos/{REPO}/pulls/{number}/commits")
    if not commits:
        return None
    earliest = min(datetime.fromisoformat(c["commit"]["author"]["date"]) for c in commits)
    return (datetime.fromisoformat(merged_at) - earliest).total_seconds() / 3600


def _collect_report(now_taipei: datetime) -> list[tuple[str, ...]]:
    months = _month_range(START_MONTH, (now_taipei.year, now_taipei.month))
    deliveries: dict[tuple[int, int], int] = defaultdict(int)
    daily_updates: dict[tuple[int, int], int] = defaultdict(int)
    lead_hours: dict[tuple[int, int], list[float]] = defaultdict(list)
    sizes: dict[tuple[int, int], list[int]] = defaultdict(list)

    for pr in _gh_api_paginated(f"repos/{REPO}/pulls?state=closed&base=main"):
        if not pr["merged_at"] or pr["base"]["ref"] != "main":
            continue
        month = _taipei_month(pr["merged_at"])
        if month not in months:
            continue
        deliveries[month] += 1
        detail = _gh_api(f"repos/{REPO}/pulls/{pr['number']}")
        sizes[month].append(detail["additions"] + detail["deletions"])
        hours = _lead_hours(pr["number"], pr["merged_at"])
        if hours is not None:
            lead_hours[month].append(hours)

    for commit in _gh_api_paginated(f"repos/{REPO}/commits?sha=main&since={DAILY_UPDATE_SINCE}"):
        if (commit["author"] or {}).get("login") != DAILY_UPDATE_BOT:
            continue
        month = _taipei_month(commit["commit"]["committer"]["date"])
        if month in months:
            daily_updates[month] += 1

    return [
        (
            f"{year:04d}-{month:02d}",
            str(deliveries[(year, month)]),
            str(daily_updates[(year, month)]),
            _format_median(lead_hours[(year, month)], ".1f"),
            str(len(lead_hours[(year, month)]) or "—"),
            _format_median(sizes[(year, month)], "g"),
            str(max(sizes[(year, month)], default="—")),
        )
        for year, month in months
    ]


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align_right: bool) -> str:
    padding = " " * max(0, width - _display_width(text))
    return f"{padding}{text}" if align_right else f"{text}{padding}"


def _format_table(rows: list[tuple[str, ...]]) -> str:
    all_rows = [HEADERS, *rows]
    widths = [max(_display_width(row[i]) for row in all_rows) for i in range(len(HEADERS))]
    lines = []
    for row in all_rows:
        cells = [_pad(row[i], widths[i], align_right=(i > 0)) for i in range(len(HEADERS))]
        lines.append("  ".join(cells))
    return "\n".join(lines)


class IncidentMarks(NamedTuple):
    fixes_deploy: list[int]
    detected: datetime


class IncidentMarkError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def _values(lines: list[str], prefix: str) -> list[str]:
    return [line[len(prefix):].strip() for line in lines if line.startswith(prefix)]


def _fixes_deploy(values: list[str]) -> tuple[list[int], list[str]]:
    if not values:
        return [], [f"缺 `Fixes-deploy` 這一行。格式：{FIXES_DEPLOY_FORMAT}"]
    numbers, problems = [], []
    for value in values:
        match = re.fullmatch(r"#([0-9]+)", value)
        if match:
            numbers.append(int(match.group(1)))
        else:
            problems.append(f"`Fixes-deploy: {value}` 沒帶 `#數字`。格式：{FIXES_DEPLOY_FORMAT}")
    return numbers, problems


def _detected(values: list[str]) -> tuple[datetime | None, list[str]]:
    if not values:
        return None, [f"缺 `Detected` 這一行。格式：{DETECTED_FORMAT}"]
    if len(values) > 1:
        return None, [f"`Detected` 寫了 {len(values)} 行，只能一行。格式：{DETECTED_FORMAT}"]
    value = values[0]
    bad = [f"`Detected: {value}` 格式不對。格式：{DETECTED_FORMAT}"]
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}", value):
        return None, bad
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M").replace(tzinfo=TAIPEI), []
    except ValueError:
        return None, bad


def parse_incident_marks(body: str | None) -> IncidentMarks:
    """救火 PR 內文的標記；不齊或格式不對就丟 IncidentMarkError。check 與月報共用這一處定義。"""
    lines = [line.strip() for line in (body or "").splitlines()]
    fixes_deploy, fixes_problems = _fixes_deploy(_values(lines, FIXES_DEPLOY))
    detected, detected_problems = _detected(_values(lines, DETECTED))
    problems = fixes_problems + detected_problems
    if problems:
        raise IncidentMarkError(problems)
    return IncidentMarks(fixes_deploy, detected)


def _check(event_path) -> int:
    with open(event_path, encoding="utf-8") as f:
        pr = json.load(f)["pull_request"]
    if INCIDENT_LABEL not in {label["name"] for label in pr["labels"]}:
        print(f"沒掛 `{INCIDENT_LABEL}` label，不檢查")
        return 0
    try:
        marks = parse_incident_marks(pr["body"])
    except IncidentMarkError as e:
        print(f"救火 PR（掛了 `{INCIDENT_LABEL}`）的內文標記有問題：", file=sys.stderr)
        for problem in e.problems:
            print(f"- {problem}", file=sys.stderr)
        return 1
    fixes = "、".join(f"#{n}" for n in marks.fixes_deploy)
    print(f"救火 PR 標記齊全：Fixes-deploy {fixes}，Detected {marks.detected:%Y-%m-%d %H:%M}（台北時間）")
    return 0


def _report(now: datetime | None) -> int:
    now_taipei = (now or datetime.now(TAIPEI)).astimezone(TAIPEI)
    try:
        table = _format_table(_collect_report(now_taipei))
    except GhError as e:
        print(e, file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError) as e:
        print(f"GitHub 回傳的資料形狀不符預期：{e!r}", file=sys.stderr)
        return 1
    print(table)
    return 0


def main(argv=None, now=None) -> int:
    parser = argparse.ArgumentParser(description="交付指標")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="檢查救火 PR 的標記（讀 GitHub 傳給 workflow 的 PR 事件 JSON）")
    check.add_argument("event_path")
    commands.add_parser("report", help="按月印出交付指標（2026-10 到當月，台北時間切月）")
    args = parser.parse_args(argv)
    if args.command == "check":
        return _check(args.event_path)
    return _report(now)


if __name__ == "__main__":
    sys.exit(main())
