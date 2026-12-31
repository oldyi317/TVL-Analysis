"""#473 把進行中賽事的比分變化錄成文字檔。"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import requests

from src.etl import official_site
from src.etl.match_page_sampler import (
    BLOCKED_STATUS_CODES,
    TAIPEI,
    MatchSpec,
    extract_set_cells,
    load_matches_for_date,
    parse_int,
    parse_match_page,
    query_matches_on,
    taipei_now,
    validate_date,
    validate_max_minutes,
)
from src.utils.constants import TVL_BASE_URL
from src.utils.match_status import SET_COLS, is_finished

INTERVAL_SECONDS = 15
FAILURE_PAUSE_SECONDS = 60
MAX_CONSECUTIVE_FAILURES = 10
DEFAULT_MAX_MINUTES = 320
PUSH_ATTEMPTS = 3
PUSH_RETRY_SECONDS = 5
PUSH_TIMEOUT_SECONDS = 60
GIT_TIMEOUT_SECONDS = 60
# 和 scripts/daily_update.sh 同一個機器人身分
BOT_IDENTITY = (
    "-c", "user.name=github-actions[bot]",
    "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
)


@dataclass(frozen=True)
class Reading:
    kind: str
    sets: list[list[int | None]] | None = None
    golden: bool | None = None
    status: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class MatchState:
    match: str
    last_sets: list[list[int | None]] | None = None
    finished: bool = False
    golden: bool | None = None
    failures: int = 0

    @property
    def abandoned(self) -> bool:
        return self.failures >= MAX_CONSECUTIVE_FAILURES

    @property
    def done(self) -> bool:
        return self.finished or self.abandoned


def read_page(html: str) -> Reading:
    parsed = parse_match_page(html)
    if parsed.cells is None:
        return Reading("blocked", status=200)
    cells = extract_set_cells(parsed.cells)
    if cells is None:
        return Reading("error", status=200, error="比分表列數不足")
    home, away = cells
    sets = [[parse_int(h), parse_int(a)] for h, a in zip(home, away)]
    return Reading("score", sets=sets, golden=parsed.is_golden)


def _read_match(fetch: Callable[[str], str], match: str) -> Reading:
    try:
        html = fetch(f"{TVL_BASE_URL}/{match}")
    except requests.RequestException as exc:
        status = getattr(exc.response, "status_code", None)
        if status in BLOCKED_STATUS_CODES:
            return Reading("blocked", status=status)
        return Reading("error", status=status, error=f"{type(exc).__name__}: {exc}")
    return read_page(html)


def _normalized(sets: list[list[int | None]]) -> list[list[int]]:
    return [[h or 0, a or 0] for h, a in sets]


def decide(state: MatchState, reading: Reading, at: datetime) -> tuple[MatchState, dict | None]:
    """拿上一個狀態與這次讀到的結果，決定要不要寫、寫什麼。"""
    base = {
        "at": at.isoformat(timespec="seconds"),
        "match": state.match,
        "game_id": int(state.match.split("/")[1]),
    }
    if reading.kind != "score":
        record = base | {"golden": state.golden, "kind": reading.kind, "status": reading.status}
        if reading.kind == "error":
            record["error"] = reading.error
        return replace(state, failures=state.failures + 1), record
    state = replace(state, golden=reading.golden, failures=0)
    sets = reading.sets
    finished = is_finished(sets, reading.golden)
    if state.last_sets is not None and _normalized(sets) == _normalized(state.last_sets):
        return replace(state, finished=finished), None
    current = max((i for i, (h, a) in enumerate(_normalized(sets)) if h > 0 or a > 0), default=0)
    home, away = _normalized(sets)[current]
    record = base | {
        "golden": reading.golden,
        "kind": "score",
        "set": current + 1,
        "home": home,
        "away": away,
        "sets": sets,
    }
    return replace(state, last_sets=sets, finished=finished), record


def _trace_path(out_dir: Path, target_date: str, match: str) -> Path:
    return out_dir / target_date / f"{match.replace('/', '_')}.jsonl"


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _end_of_day(target_date: str) -> datetime:
    return datetime.fromisoformat(target_date).replace(tzinfo=TAIPEI) + timedelta(days=1)


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _restore_state(path: Path, match: str) -> MatchState:
    scores = [r for r in _read_records(path) if r["kind"] == "score"]
    if not scores:
        return MatchState(match)
    last = scores[-1]
    return MatchState(
        match, last_sets=last["sets"], golden=last["golden"],
        finished=is_finished(last["sets"], last["golden"]),
    )


def should_relay(states: dict[str, MatchState], target_date: str, now: datetime) -> bool:
    """這一輪結束後要不要再接一輪。"""
    return any(not s.done for s in states.values()) and now < _end_of_day(target_date)


def _push(repo_dir: Path) -> str | None:
    """成功回 None，失敗或逾時回原因。"""
    # 輸出寫檔不接 pipe：git 的子程序會握著 pipe，逾時砍掉 git 之後仍要等它們結束
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as output:
        try:
            pushed = subprocess.run(
                ["git", "-C", str(repo_dir), "push", "origin", "HEAD"],
                stdout=output, stderr=output, timeout=PUSH_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return f"超過 {PUSH_TIMEOUT_SECONDS} 秒沒有回應"
        if pushed.returncode == 0:
            return None
        output.seek(0)
        return output.read().strip()


def publish(repo_dir: Path, message: str, *, sleep: Callable[[float], None] = time.sleep) -> bool:
    """有變更就 commit，再 push；回傳本機的 commit 是否都推上去了。push 失敗只警告、不拋。"""

    def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            check=check, capture_output=True, text=True, timeout=GIT_TIMEOUT_SECONDS,
        )

    git("add", "-A")
    if git("status", "--porcelain").stdout.strip():
        git(*BOT_IDENTITY, "commit", "-m", message)
    if git("rev-parse", "--verify", "-q", "HEAD", check=False).returncode != 0:
        return True
    for attempt in range(PUSH_ATTEMPTS):
        if attempt:
            sleep(PUSH_RETRY_SECONDS)
        failure = _push(repo_dir)
        if failure is None:
            return True
    print(f"警告：push 失敗 {PUSH_ATTEMPTS} 次，紀錄留在本機 commit：{failure}")
    return False


def _publisher(repo_dir: Path) -> Callable[[str], bool]:
    return lambda message: publish(repo_dir, message)


def run_recording(
    matches: list[MatchSpec], out_dir: Path, target_date: str, *, max_minutes: int = DEFAULT_MAX_MINUTES,
    now: Callable[[], datetime] = taipei_now, sleep: Callable[[float], None] = time.sleep,
    fetch: Callable[[str], str] | None = None, publish: Callable[[str], bool] | None = None,
) -> tuple[dict[str, MatchState], bool]:
    """回傳各場的最後狀態，以及結束時是否還有紀錄沒發佈成功。"""
    fetch = fetch or official_site.fetch_html_unpaced
    publish = publish or _publisher(out_dir)
    started_at = now()
    deadline = min(started_at + timedelta(minutes=max_minutes), _end_of_day(target_date))
    states = {m.key: _restore_state(_trace_path(out_dir, target_date, m.key), m.key) for m in matches}
    due = {m.key: max(m.start_at, started_at) for m in matches}

    unpublished = False
    try:
        while active := [key for key, state in states.items() if not state.done]:
            current = now()
            key = min(active, key=lambda k: (due[k], k))
            if max(due[key], current) >= deadline:
                # 立刻結束的話，下一棒一開始又沒事可做，會一棒接一棒空轉到快開賽
                if current < deadline:
                    sleep((deadline - current).total_seconds())
                break
            if due[key] > current:
                sleep((due[key] - current).total_seconds())
                current = now()
                if current >= deadline:
                    break
            reading = _read_match(fetch, key)
            states[key], record = decide(states[key], reading, current)
            if record is not None:
                _append(_trace_path(out_dir, target_date, key), record)
                unpublished = True
            if states[key].finished:
                unpublished = not publish(f"score-trace: {target_date} {key}")
            if states[key].abandoned:
                print(f"停錄 {key}：連續 {MAX_CONSECUTIVE_FAILURES} 次讀取失敗或被擋")
            if states[key].failures:
                due[key] = now() + timedelta(seconds=FAILURE_PAUSE_SECONDS)
            else:
                due[key] = max(due[key] + timedelta(seconds=INTERVAL_SECONDS), now())
    finally:
        if unpublished:
            unpublished = not publish(f"score-trace: {target_date}")
    return states, unpublished


@dataclass(frozen=True)
class TraceStats:
    score_count: int
    jumps: int
    rollbacks: int
    errors: int
    blocked: int
    finished: bool
    last_sets: list[list[int | None]] | None


def summarize_records(records: list[dict]) -> TraceStats:
    """一場紀錄的統計；跳分與倒退只看相鄰的兩筆比分紀錄。"""
    scores = [r for r in records if r["kind"] == "score"]
    flat = [[v for pair in _normalized(r["sets"]) for v in pair] for r in scores]
    steps = list(zip(flat, flat[1:]))
    # 逐局只加正的增加量：換局時漏掉的分數算得到，別局被更正扣分也不會抵銷
    totals = [[h + a for h, a in _normalized(r["sets"])] for r in scores]
    last = scores[-1] if scores else None
    return TraceStats(
        score_count=len(scores),
        jumps=sum(sum(max(0, y - x) for x, y in zip(a, b)) > 1 for a, b in zip(totals, totals[1:])),
        rollbacks=sum(any(y < x for x, y in zip(a, b)) for a, b in steps),
        errors=sum(r["kind"] == "error" for r in records),
        blocked=sum(r["kind"] == "blocked" for r in records),
        finished=last is not None and is_finished(last["sets"], last["golden"]),
        last_sets=last["sets"] if last else None,
    )


def _played(sets: list[list[int | None]]) -> list[tuple[int, list[int]]]:
    return [(i, pair) for i, pair in enumerate(_normalized(sets)) if any(pair)]


def compare_with_db(last_sets: list[list[int | None]] | None, db_scores: list[int | None] | None) -> str:
    """db_scores 依 match_status.SET_COLS 排；只比有分數的局。"""
    if db_scores is None or all(v is None for v in db_scores):
        return "資料庫還沒有比分"
    db_sets = [list(pair) for pair in zip(db_scores[:5], db_scores[5:])]
    return "相同" if _played(last_sets or []) == _played(db_sets) else "不同"


def format_summary(target_date: str, traces: list[list[dict]], db_scores: dict[str, list[int | None]]) -> str:
    sections = [f"# 比分紀錄統計 {target_date}"]
    for records in traces:
        match = records[0]["match"]
        stats = summarize_records(records)
        last = "、".join(f"{h}:{a}" for _, (h, a) in _played(stats.last_sets or []))
        sections.append("\n".join([
            f"## {match}",
            f"- 比分紀錄：{stats.score_count} 筆",
            f"- 一次跳超過 1 分：{stats.jumps} 次",
            f"- 比分倒退：{stats.rollbacks} 次",
            f"- 讀取失敗：{stats.errors} 次",
            f"- 被擋：{stats.blocked} 次",
            f"- 打完：{'是' if stats.finished else '否'}",
            f"- 最後一筆各局比分：{last or '無'}",
            f"- 與資料庫比對：{compare_with_db(stats.last_sets, db_scores.get(match))}",
        ]))
    return "\n\n".join(sections)


def _run_summary(out_dir: Path, target_date: str) -> int:
    traces = [records for path in sorted((out_dir / target_date).glob("*.jsonl")) if (records := _read_records(path))]
    if not traces:
        print(f"{target_date} 沒有比分紀錄")
        return 0
    print(format_summary(target_date, traces, dict(query_matches_on(target_date, SET_COLS))))
    return 0


def _write_github_output(relay: bool, target_date: str) -> None:
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"relay={'true' if relay else 'false'}\ndate={target_date}\n")


def main(
    argv=None, now: Callable[[], datetime] = taipei_now, sleep: Callable[[float], None] = time.sleep,
    fetch: Callable[[str], str] | None = None, publish: Callable[[str], bool] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="把進行中賽事的比分變化錄成文字檔（#473）")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="錄目標日期各場的比分變化")
    run_cmd.add_argument("--out", required=True, help="紀錄目錄（發佈時在這裡跑 git）")
    run_cmd.add_argument("--date", help="目標日期（YYYY-MM-DD，預設台北今天）")
    run_cmd.add_argument("--max-minutes", type=int, default=DEFAULT_MAX_MINUTES, help=f"最長執行分鐘數（預設 {DEFAULT_MAX_MINUTES}）")
    run_cmd.add_argument("--dry-run", action="store_true", help="不 commit、不 push、不接續")
    sum_cmd = commands.add_parser("summary", help="由紀錄檔產生 Markdown 統計")
    sum_cmd.add_argument("--out", required=True, help="紀錄目錄")
    sum_cmd.add_argument("--date", help="目標日期（YYYY-MM-DD，預設台北今天）")
    args = parser.parse_args(argv)

    today = now().strftime("%Y-%m-%d")
    try:
        target_date = validate_date(args.date, today)
        if args.command == "run":
            validate_max_minutes(args.max_minutes)
            # 還沒到的日期一場都不會開賽，照錄會空等到接續停不下來
            if date.fromisoformat(target_date) > date.fromisoformat(today):
                raise ValueError(f"{target_date} 還沒到，只能錄今天：{today}")
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.command == "summary":
        return _run_summary(Path(args.out), target_date)
    if date.fromisoformat(target_date) < date.fromisoformat(today):
        print(f"{target_date} 已過那一天的午夜，不錄")

    matches = load_matches_for_date(target_date)
    if not matches:
        print(f"{target_date} 沒有賽事")
        _write_github_output(False, target_date)
        return 0
    states, unpublished = run_recording(
        matches, Path(args.out), target_date, max_minutes=args.max_minutes, now=now, sleep=sleep, fetch=fetch,
        publish=(lambda message: True) if args.dry_run else publish,
    )
    _write_github_output(not args.dry_run and should_relay(states, target_date, now()), target_date)
    if unpublished:
        print("錯誤：還有比分紀錄沒有推上去", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
