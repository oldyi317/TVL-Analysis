"""交付指標（ADR 0018、docs/ops/delivery-metrics.md）：check 檢查救火 PR 的標記，供 .github/workflows/incident-marks.yml 執行；report 從 GitHub REST API 按月印出交付指標、每日更新、PR 大小、恢復時間逐筆與標記異常。"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Callable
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
STABILITY_SINCE = datetime(2026, 12, 2, tzinfo=TAIPEI)
STABILITY_MONTH = (STABILITY_SINCE.year, STABILITY_SINCE.month)
DAILY_UPDATE_BOT = "github-actions[bot]"
PER_PAGE = 100


class Delivery(NamedTuple):
    number: int
    merged_at: datetime
    incident: bool
    body: str | None
    size: int | None
    lead_hours: float | None


class Facts(NamedTuple):
    deliveries: list[Delivery]
    daily_update_months: list[tuple[int, int]]


class Stability(NamedTuple):
    failed: int
    rework: int
    total: int
    recovery_hours: list[float]


class MonthStats(NamedTuple):
    month: tuple[int, int]
    deliveries: int
    daily_updates: int
    lead_hours: list[float]
    sizes: list[int]
    stability: Stability | None


class RecoveryRecord(NamedTuple):
    merged_at: datetime
    pr_number: int
    fixes_deploy: list[int]
    hours: float


class MarkAnomaly(NamedTuple):
    merged_at: datetime
    pr_number: int
    reason: str


class ReportData(NamedTuple):
    months: list[MonthStats]
    recoveries: list[RecoveryRecord]
    anomalies: list[MarkAnomaly]


class GhError(RuntimeError):
    pass


def gh_api(endpoint: str):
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
        batch = gh_api(f"{endpoint}{sep}per_page={PER_PAGE}&page={page}")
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


def _format_month(month: tuple[int, int]) -> str:
    return f"{month[0]:04d}-{month[1]:02d}"


def _month_arg(flag: str, raw: str, current_month: tuple[int, int]) -> tuple[int, int]:
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", raw):
        raise ValueError(f"{flag} 格式不對，要 YYYY-MM：{raw}")
    month = (int(raw[:4]), int(raw[5:]))
    if month < START_MONTH:
        raise ValueError(f"{flag} 最早只能 {_format_month(START_MONTH)}：{raw}")
    if month > current_month:
        raise ValueError(f"{flag} 最晚只能到當月（{_format_month(current_month)}）：{raw}")
    return month


def _month_bounds(
    since: str | None, until: str | None, current_month: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    start = START_MONTH if since is None else _month_arg("--since", since, current_month)
    end = current_month if until is None else _month_arg("--until", until, current_month)
    if start > end:
        raise ValueError(f"--since（{_format_month(start)}）不能晚於 --until（{_format_month(end)}）")
    return start, end


def _format_median(values: list[float]) -> str:
    if not values:
        return "—"
    return f"{statistics.median(values):.1f}".removesuffix(".0")


def _format_hours(values: list[float]) -> str:
    return f"{statistics.median(values):.1f}" if values else "—"


def _lead_hours(number: int, merged_at: datetime) -> float:
    commits = _gh_api_paginated(f"repos/{REPO}/pulls/{number}/commits")
    earliest = min(datetime.fromisoformat(c["commit"]["author"]["date"]) for c in commits)
    return (merged_at - earliest).total_seconds() / 3600


def _is_incident(pr: dict) -> bool:
    return INCIDENT_LABEL in {label["name"] for label in pr["labels"]}


def _format_rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "—"
    return f"{numerator / denominator:.0%}（{numerator}/{denominator}）"


def _fetch_facts(months: list[tuple[int, int]]) -> Facts:
    month_set = set(months)
    pulls = _gh_api_paginated(f"repos/{REPO}/pulls?state=closed&base=main")
    merged = [pr for pr in pulls if pr["merged_at"] and pr["base"]["ref"] == "main"]

    deliveries: list[Delivery] = []
    for pr in merged:
        merged_at = datetime.fromisoformat(pr["merged_at"]).astimezone(TAIPEI)
        number = pr["number"]
        if (merged_at.year, merged_at.month) in month_set:
            detail = gh_api(f"repos/{REPO}/pulls/{number}")
            size: int | None = detail["additions"] + detail["deletions"]
            lead_hours: float | None = _lead_hours(number, merged_at)
        else:
            size = None
            lead_hours = None
        deliveries.append(Delivery(number, merged_at, _is_incident(pr), pr["body"], size, lead_hours))

    daily_update_months = [
        _taipei_month(commit["commit"]["committer"]["date"])
        for commit in _gh_api_paginated(f"repos/{REPO}/commits?sha=main&since={DAILY_UPDATE_SINCE}")
        if (commit["author"] or {}).get("login") == DAILY_UPDATE_BOT
    ]
    return Facts(deliveries, daily_update_months)


def _process_incident(
    delivery: Delivery, delivery_numbers: set[int]
) -> tuple[list[int], RecoveryRecord | None, list[MarkAnomaly]]:
    number, merged_at = delivery.number, delivery.merged_at
    try:
        marks = parse_incident_marks(delivery.body)
    except IncidentMarkError as e:
        return [], None, [MarkAnomaly(merged_at, number, "；".join(e.problems))]

    valid_fixes: list[int] = []
    anomalies: list[MarkAnomaly] = []
    for target in marks.fixes_deploy:
        if target in delivery_numbers:
            valid_fixes.append(target)
        else:
            anomalies.append(MarkAnomaly(merged_at, number, f"#{target} 不是合併進 main 的 PR"))

    if marks.detected > merged_at:
        anomalies.append(
            MarkAnomaly(
                merged_at,
                number,
                f"Detected（{marks.detected:%Y-%m-%d %H:%M}）晚於合併時間（{merged_at:%Y-%m-%d %H:%M}）",
            )
        )
        return valid_fixes, None, anomalies

    hours = (merged_at - marks.detected).total_seconds() / 3600
    return valid_fixes, RecoveryRecord(merged_at, number, valid_fixes, hours), anomalies


def _compute_report(facts: Facts, months: list[tuple[int, int]]) -> ReportData:
    month_set = set(months)
    delivery_numbers = {d.number for d in facts.deliveries}
    incidents = {d.number: _process_incident(d, delivery_numbers) for d in facts.deliveries if d.incident}
    failed_numbers = {target for valid_fixes, _, _ in incidents.values() for target in valid_fixes}

    deliveries: dict[tuple[int, int], int] = defaultdict(int)
    daily_updates: dict[tuple[int, int], int] = defaultdict(int)
    lead_hours: dict[tuple[int, int], list[float]] = defaultdict(list)
    sizes: dict[tuple[int, int], list[int]] = defaultdict(list)
    failed: dict[tuple[int, int], int] = defaultdict(int)
    rework: dict[tuple[int, int], int] = defaultdict(int)
    stability_total: dict[tuple[int, int], int] = defaultdict(int)
    recovery_hours: dict[tuple[int, int], list[float]] = defaultdict(list)
    recoveries: list[RecoveryRecord] = []
    anomalies: list[MarkAnomaly] = []

    for d in facts.deliveries:
        month = (d.merged_at.year, d.merged_at.month)
        if month not in month_set:
            continue
        deliveries[month] += 1
        sizes[month].append(d.size)
        lead_hours[month].append(d.lead_hours)
        recovery = None
        if d.incident:
            _, recovery, pr_anomalies = incidents[d.number]
            anomalies.extend(pr_anomalies)
        if d.merged_at >= STABILITY_SINCE:
            stability_total[month] += 1
            if d.number in failed_numbers:
                failed[month] += 1
            if d.incident:
                rework[month] += 1
                if recovery is not None:
                    recovery_hours[month].append(recovery.hours)
                    recoveries.append(recovery)

    for month in facts.daily_update_months:
        daily_updates[month] += 1

    month_stats = [
        MonthStats(
            month=month,
            deliveries=deliveries[month],
            daily_updates=daily_updates[month],
            lead_hours=lead_hours[month],
            sizes=sizes[month],
            stability=(
                None
                if month < STABILITY_MONTH
                else Stability(
                    failed=failed[month],
                    rework=rework[month],
                    total=stability_total[month],
                    recovery_hours=recovery_hours[month],
                )
            ),
        )
        for month in months
    ]
    recoveries.sort(key=lambda r: (r.merged_at, r.pr_number))
    anomalies.sort(key=lambda a: (a.merged_at, a.pr_number))
    return ReportData(month_stats, recoveries, anomalies)


def _stability_col(fmt: Callable[[Stability], str]) -> Callable[[MonthStats], str]:
    def cell(m: MonthStats) -> str:
        return "沒有資料" if m.stability is None else fmt(m.stability)

    return cell


COLUMNS: tuple[tuple[str, Callable[[MonthStats], str]], ...] = (
    ("月份", lambda m: _format_month(m.month)),
    ("交付", lambda m: str(m.deliveries)),
    ("每日更新", lambda m: str(m.daily_updates)),
    ("前置時間中位數（小時）", lambda m: _format_hours(m.lead_hours)),
    ("前置時間件數", lambda m: str(len(m.lead_hours) or "—")),
    ("PR 大小中位數", lambda m: _format_median(m.sizes)),
    ("PR 大小最大值", lambda m: str(max(m.sizes, default="—"))),
    ("變更失敗率", _stability_col(lambda s: _format_rate(s.failed, s.total))),
    ("重工率", _stability_col(lambda s: _format_rate(s.rework, s.total))),
    ("恢復時間中位數（小時）", _stability_col(lambda s: _format_hours(s.recovery_hours))),
)


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align_right: bool) -> str:
    padding = " " * max(0, width - _display_width(text))
    return f"{padding}{text}" if align_right else f"{text}{padding}"


def _format_table(months: list[MonthStats]) -> str:
    headers = tuple(name for name, _ in COLUMNS)
    rows = [tuple(fmt(m) for _, fmt in COLUMNS) for m in months]
    all_rows = [headers, *rows]
    widths = [max(_display_width(cell) for cell in col) for col in zip(*all_rows)]
    lines = [
        "  ".join(
            _pad(cell, width, align_right=(i > 0))
            for i, (cell, width) in enumerate(zip(row, widths))
        )
        for row in all_rows
    ]
    return "\n".join(lines)


def _format_recovery_line(record: RecoveryRecord) -> str:
    fixes = "、".join(f"#{n}" for n in record.fixes_deploy) if record.fixes_deploy else "—"
    return f"#{record.pr_number}（失敗交付 {fixes}）：{record.hours:.1f} 小時"


def _format_report(report: ReportData) -> str:
    recovery_lines = [_format_recovery_line(r) for r in report.recoveries] or ["（無）"]
    anomaly_lines = [f"#{a.pr_number}：{a.reason}" for a in report.anomalies] or ["（無）"]
    return "\n".join([
        _format_table(report.months),
        "",
        "恢復時間",
        *recovery_lines,
        "",
        "標記異常",
        *anomaly_lines,
    ])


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
    if not _is_incident(pr):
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


def _report(now: datetime | None, since: str | None, until: str | None) -> int:
    now_taipei = (now or datetime.now(TAIPEI)).astimezone(TAIPEI)
    try:
        start, end = _month_bounds(since, until, (now_taipei.year, now_taipei.month))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    months = _month_range(start, end)
    try:
        output = _format_report(_compute_report(_fetch_facts(months), months))
    except GhError as e:
        print(e, file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError) as e:
        print(f"GitHub 回傳的資料形狀不符預期：{e!r}", file=sys.stderr)
        return 1
    print(output)
    return 0


def main(argv=None, now=None) -> int:
    parser = argparse.ArgumentParser(description="交付指標")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="檢查救火 PR 的標記（讀 GitHub 傳給 workflow 的 PR 事件 JSON）")
    check.add_argument("event_path")
    report = commands.add_parser(
        "report",
        help="按月印出交付指標（預設 2026-10 到當月，可用 --since／--until 指定，台北時間切月）",
    )
    report.add_argument("--since", help="起始月份（YYYY-MM，預設 2026-10）")
    report.add_argument("--until", help="結束月份（YYYY-MM，預設當月）")
    args = parser.parse_args(argv)
    if args.command == "check":
        return _check(args.event_path)
    return _report(now, args.since, args.until)


if __name__ == "__main__":
    sys.exit(main())
