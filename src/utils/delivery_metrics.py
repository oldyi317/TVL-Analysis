"""交付指標（ADR 0018、docs/ops/delivery-metrics.md）：check 檢查救火 PR 的標記，供 .github/workflows/incident-marks.yml 執行。"""
import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

TAIPEI = timezone(timedelta(hours=8))
INCIDENT_LABEL = "incident"
FIXES_DEPLOY = "Fixes-deploy:"
DETECTED = "Detected:"
FIXES_DEPLOY_FORMAT = "`Fixes-deploy: #<失敗交付的 PR 編號>`（可多行，一行一個）"
DETECTED_FORMAT = "`Detected: YYYY-MM-DD HH:MM`（台北時間，恰好一行）"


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="交付指標")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="檢查救火 PR 的標記（讀 GitHub 傳給 workflow 的 PR 事件 JSON）")
    check.add_argument("event_path")
    args = parser.parse_args(argv)
    return _check(args.event_path)


if __name__ == "__main__":
    sys.exit(main())
