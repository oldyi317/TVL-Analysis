"""#395 量測官網賽事頁在賽事進行中的更新頻率與版面（2026-12-12、12-13 專用，上線後可能刪除）。"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import requests
from bs4 import BeautifulSoup

from src.etl import official_site
from src.utils.constants import GAME_PAGE_PREFIXES, TVL_BASE_URL
from src.utils.db_config import get_connection
from src.utils.match_status import is_finished

TAIPEI = timezone(timedelta(hours=8))
FAST_INTERVAL = 10
DEFAULT_INTERVAL = 60
POST_FINISH_WINDOW = timedelta(minutes=10)
DEFAULT_MAX_MINUTES = 330
MAX_CONSECUTIVE_TRANSIENT = 3
BLOCKED_STATUS_CODES = {403, 429}
_UNSET = object()


@dataclass(frozen=True)
class MatchSpec:
    key: str
    start_at: datetime
    interval: int = DEFAULT_INTERVAL


@dataclass(frozen=True)
class ParsedPage:
    badge: str | None
    cells: list[list[str]] | None
    is_golden: bool


@dataclass
class _MatchState:
    spec: MatchSpec
    due: datetime
    last_badge: str | None | object = _UNSET
    seen_sets: set[int] = field(default_factory=set)
    finished_at: datetime | None = None
    badge_before_finish: str | None | object = _UNSET
    done: bool = False
    consecutive_errors: int = 0


def taipei_now() -> datetime:
    return datetime.now(TAIPEI)


def parse_int(text: str) -> int | None:
    s = text.strip()
    return int(s) if s.isascii() and s.isdigit() else None


def extract_set_cells(cells: list[list[str]] | None) -> tuple[list[str], list[str]] | None:
    if cells is None or len(cells) < 3:
        return None
    home = [cells[1][i] if i < len(cells[1]) else "" for i in range(1, 6)]
    away = [cells[2][i] if i < len(cells[2]) else "" for i in range(1, 6)]
    return home, away


def parse_match_page(html: str) -> ParsedPage:
    soup = BeautifulSoup(html, "html.parser")
    badge_el = soup.select_one("span.badge")
    badge = badge_el.get_text(strip=True) if badge_el else ""
    table = soup.find("table", class_="match_table")
    cells = (
        [[c.get_text(strip=True) for c in tr.find_all(["th", "td"])] for tr in table.find_all("tr")]
        if table is not None
        else None
    )
    gh = soup.find("div", class_="game_header")
    is_golden = bool(gh and "黃金決勝局" in gh.get_text(" | ", strip=True))
    return ParsedPage(badge=badge or None, cells=cells, is_golden=is_golden)


def _record_sample(
    jsonl_path: Path, sample_at: datetime, match: str, *, status: int | None,
    error: str | None = None, badge: str | None = None, cells: list[list[str]] | None = None,
    golden: bool | None = None, saved: str | None = None,
) -> None:
    record = {
        "at": sample_at.isoformat(timespec="seconds"), "match": match, "status": status,
        "error": error, "badge": badge, "cells": cells, "golden": golden, "saved": saved,
    }
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
    extracted = extract_set_cells(cells)
    scores = f"主[{' '.join(extracted[0])}] 客[{' '.join(extracted[1])}]" if extracted else "-"
    status_label = str(status) if status is not None else "ERR"
    err_note = f" {error}" if error else ""
    saved_note = f" -> {saved}" if saved else ""
    print(f"{sample_at:%H:%M:%S} {match} {status_label} {badge or '-'} {scores}{err_note}{saved_note}")


def _save_page(pages_dir: Path, key: str, sample_at: datetime, reasons: list[str], html: str) -> str:
    pages_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{key.replace('/', '_')}_{sample_at:%H%M%S}_{'_'.join(reasons)}.html"
    (pages_dir / filename).write_text(html, encoding="utf-8")
    return filename


def _collect_save_reasons(
    state: _MatchState, parsed: ParsedPage, pairs: list[tuple[int | None, int | None]], finished_now: bool
) -> list[str]:
    reasons: list[str] = []
    if state.last_badge is _UNSET:
        reasons.append("first-sample")
    for idx, (h, a) in enumerate(pairs, start=1):
        if (h is not None or a is not None) and idx not in state.seen_sets:
            if not state.seen_sets:
                reasons.append("first-score")
            reasons.append(f"set{idx}")
            state.seen_sets.add(idx)
    if state.last_badge is not _UNSET and parsed.badge != state.last_badge:
        reasons.append("badge-change")
    if finished_now and state.finished_at is None:
        reasons.append("finished")
    return reasons


def _sample_once(
    state: _MatchState, sample_at: datetime, jsonl_path: Path, pages_dir: Path, fetch: Callable[[str], str]
) -> bool:
    """執行單次取樣並更新狀態；回傳 True 表示必須立刻停止整次執行。"""
    key = state.spec.key
    try:
        html = fetch(f"{TVL_BASE_URL}/{key}")
    except requests.RequestException as exc:
        status = getattr(exc.response, "status_code", None)
        if status in BLOCKED_STATUS_CODES:
            exc.response.encoding = "utf-8"
            body = exc.response.text
            saved = _save_page(pages_dir, key, sample_at, ["blocked"], body) if body else None
            _record_sample(jsonl_path, sample_at, key, status=status, saved=saved)
            print(f"停止原因：{key} 回傳狀態碼 {status}")
            return True
        error = None if status is not None else f"{type(exc).__name__}: {exc}"
        _record_sample(jsonl_path, sample_at, key, status=status, error=error)
        state.consecutive_errors += 1
        if state.consecutive_errors >= MAX_CONSECUTIVE_TRANSIENT:
            print(f"停止原因：{key} 連續 {MAX_CONSECUTIVE_TRANSIENT} 次暫時性錯誤")
            return True
        if state.finished_at is not None and sample_at - state.finished_at >= POST_FINISH_WINDOW:
            state.done = True
        return False

    parsed = parse_match_page(html)
    if parsed.cells is None:
        saved = _save_page(pages_dir, key, sample_at, ["blocked"], html) if html else None
        _record_sample(jsonl_path, sample_at, key, status=200, badge=parsed.badge, saved=saved)
        print(f"停止原因：{key} 回傳 200 但沒有比分表")
        return True

    state.consecutive_errors = 0
    extracted = extract_set_cells(parsed.cells)
    pairs = [(parse_int(h), parse_int(a)) for h, a in zip(*extracted)] if extracted else []
    finished_now = is_finished(pairs, parsed.is_golden)
    reasons = _collect_save_reasons(state, parsed, pairs, finished_now)
    saved = _save_page(pages_dir, key, sample_at, reasons, html) if reasons else None
    _record_sample(
        jsonl_path, sample_at, key,
        status=200, badge=parsed.badge, cells=parsed.cells, golden=parsed.is_golden, saved=saved,
    )

    prev_badge = parsed.badge if state.last_badge is _UNSET else state.last_badge
    state.last_badge = parsed.badge
    if finished_now and state.finished_at is None:
        state.finished_at, state.badge_before_finish = sample_at, prev_badge
    if state.finished_at is not None and (
        parsed.badge != state.badge_before_finish or sample_at - state.finished_at >= POST_FINISH_WINDOW
    ):
        state.done = True
    return False


def run_sampling(
    matches: list[MatchSpec], out_dir: Path, *, max_minutes: int = DEFAULT_MAX_MINUTES,
    now: Callable[[], datetime] = taipei_now, sleep: Callable[[float], None] = time.sleep,
    fetch: Callable[[str], str] | None = None,
) -> int:
    fetch = fetch or official_site.fetch_html_unpaced
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, pages_dir = out_dir / "samples.jsonl", out_dir / "pages"
    started_at = now()
    deadline = started_at + timedelta(minutes=max_minutes)
    states = [_MatchState(spec=m, due=max(m.start_at, started_at)) for m in matches]

    while active := [s for s in states if not s.done]:
        current = now()
        state = min(active, key=lambda s: (s.due, s.spec.key))
        if max(state.due, current) >= deadline:
            return 0
        if state.due > current:
            sleep((state.due - current).total_seconds())
            current = now()
            if current >= deadline:
                return 0
        prev_due = state.due
        if _sample_once(state, current, jsonl_path, pages_dir, fetch):
            return 1
        state.due = max(prev_due + timedelta(seconds=state.spec.interval), now())
    return 0


@dataclass(frozen=True)
class MatchSummary:
    match: str
    sample_count: int
    failure_count: int
    first_at: str
    last_at: str
    score_changes: int
    min_interval: float | None
    median_interval: float | None
    max_interval: float | None
    badges: list[str]
    unplayed_cells: dict[str, int]
    finish_to_badge_seconds: float | None
    saved_pages: list[str]


def _summarize_match(match: str, items: list[dict]) -> MatchSummary:
    ok = [r for r in items if r["status"] == 200 and r["cells"] is not None]
    badges = list(dict.fromkeys("沒有徽章" if r["badge"] is None else r["badge"] for r in ok))
    prev_snapshot: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    change_times: list[datetime] = []
    unplayed: Counter[str] = Counter()
    badge_before_finish: str | None | object = _UNSET
    first_finish_at: datetime | None = None
    finish_to_badge_seconds: float | None = None

    for r in ok:
        extracted = extract_set_cells(r["cells"])
        if extracted is None:
            continue
        home, away = extracted
        snapshot = (tuple(home), tuple(away))
        when = datetime.fromisoformat(r["at"])
        if prev_snapshot is not None and snapshot != prev_snapshot:
            change_times.append(when)
        prev_snapshot = snapshot

        pairs = [(parse_int(h), parse_int(a)) for h, a in zip(home, away)]
        last_pos = max((i for i, (h, a) in enumerate(pairs) if (h or 0) > 0 or (a or 0) > 0), default=-1)
        if last_pos >= 0:
            unplayed.update(home[last_pos + 1:] + away[last_pos + 1:])

        finished_now = is_finished(pairs, r["golden"])
        if first_finish_at is None:
            if finished_now:
                first_finish_at = when
                if badge_before_finish is _UNSET:
                    badge_before_finish = r["badge"]
                elif r["badge"] != badge_before_finish:
                    finish_to_badge_seconds = 0.0
            else:
                badge_before_finish = r["badge"]
        elif finish_to_badge_seconds is None and r["badge"] != badge_before_finish:
            finish_to_badge_seconds = (when - first_finish_at).total_seconds()

    deltas = [(b - a).total_seconds() for a, b in zip(change_times, change_times[1:])]
    return MatchSummary(
        match=match, sample_count=len(items), failure_count=len(items) - len(ok),
        first_at=items[0]["at"], last_at=items[-1]["at"], score_changes=len(change_times),
        min_interval=min(deltas) if deltas else None,
        median_interval=statistics.median(deltas) if deltas else None,
        max_interval=max(deltas) if deltas else None,
        badges=badges, unplayed_cells=dict(unplayed),
        finish_to_badge_seconds=finish_to_badge_seconds,
        saved_pages=[r["saved"] for r in items if r["saved"]],
    )


def summarize_samples(records: list[dict]) -> list[MatchSummary]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["match"], []).append(record)
    return [_summarize_match(match, items) for match, items in grouped.items()]


def _format_seconds(value: float) -> str:
    return f"{value:.1f}".removesuffix(".0")


def format_summary_markdown(summaries: list[MatchSummary]) -> str:
    sections: list[str] = []
    for s in summaries:
        interval_text = (
            "不足兩次變動" if s.min_interval is None
            else f"最短 {_format_seconds(s.min_interval)} 秒／中位數 {_format_seconds(s.median_interval)} 秒／最長 {_format_seconds(s.max_interval)} 秒"
        )
        badges_text = "、".join(s.badges) if s.badges else "無"
        unplayed_text = (
            "、".join(f"`{c!r}`（{n} 次）" for c, n in sorted(s.unplayed_cells.items(), key=lambda kv: (-kv[1], kv[0])))
            if s.unplayed_cells else "無"
        )
        finish_text = f"{_format_seconds(s.finish_to_badge_seconds)} 秒" if s.finish_to_badge_seconds is not None else "沒看到徽章改變"
        saved_text = "、".join(f"`{name}`" for name in s.saved_pages) if s.saved_pages else "無"
        sections.append("\n".join([
            f"## {s.match}",
            f"- 取樣筆數：{s.sample_count} 筆（失敗 {s.failure_count} 筆）",
            f"- 時間範圍：{s.first_at} ～ {s.last_at}",
            f"- 比分變動次數：{s.score_changes} 次",
            f"- 相鄰兩次變動間隔：{interval_text}",
            f"- 看過的徽章文字：{badges_text}",
            f"- 還沒打的局原始內容：{unplayed_text}",
            f"- 最後一分出現到徽章變成打完：{finish_text}",
            f"- 存下的完整頁面：{saved_text}",
        ]))
    return "\n\n".join(sections)


def run_summary(out_dir: Path) -> int:
    jsonl_path = out_dir / "samples.jsonl"
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if jsonl_path.exists() else []
    if not lines:
        print("沒有取樣紀錄")
        return 0
    print(format_summary_markdown(summarize_samples([json.loads(line) for line in lines])))
    return 0


def query_matches_on(target_date: str, columns: list[str]) -> list[tuple[str, list]]:
    """當季、目標日期的賽事：賽事鍵配上指定欄位的值，依開賽時間排。"""
    conn = get_connection()
    try:
        rows = conn.execute(
            f"SELECT game_id, gender, {', '.join(columns)} FROM matches "
            "WHERE cup_id = (SELECT MAX(cup_id) FROM seasons) AND match_date = ? "
            "ORDER BY start_time IS NULL, start_time, gender, game_id",
            (target_date,),
        ).fetchall()
    finally:
        conn.close()
    return [(f"{GAME_PAGE_PREFIXES[gender]}/{game_id}", values) for game_id, gender, *values in rows]


def load_matches_for_date(target_date: str) -> list[MatchSpec]:
    matches: list[MatchSpec] = []
    for key, (start_time,) in query_matches_on(target_date, ["start_time"]):
        if not start_time:
            print(f"略過 {key}：沒有表定開賽時間")
            continue
        start_at = datetime.strptime(f"{target_date} {start_time}", "%Y-%m-%d %H:%M").replace(tzinfo=TAIPEI)
        matches.append(MatchSpec(key=key, start_at=start_at))
    return sorted(matches, key=lambda m: (m.start_at, m.key))


def validate_date(raw: str | None, today: str) -> str:
    if raw is None:
        return today
    try:
        date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"--date 格式不對，要 YYYY-MM-DD：{raw}") from exc
    return raw


def validate_max_minutes(value: int) -> int:
    if value <= 0:
        raise ValueError(f"--max-minutes 必須大於 0：{value}")
    return value


def _validate_only(raw: str | None, available: list[MatchSpec], target_date: str) -> list[MatchSpec]:
    if raw is None:
        return list(available)
    keys = [part.strip() for part in raw.split(",") if part.strip()]
    if not keys:
        raise ValueError("--only 不能是空的")
    by_key = {m.key: m for m in available}
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise ValueError(f"--only 指定的賽事不在 {target_date} 的當天賽事裡：{', '.join(missing)}")
    return sorted((by_key[k] for k in keys), key=lambda m: (m.start_at, m.key))


def _validate_fast(raw: str | None, selected: list[MatchSpec], target_date: str) -> str | None:
    if raw is None:
        return selected[0].key if selected else None
    fast_key = raw.strip()
    if fast_key not in {m.key for m in selected}:
        raise ValueError(f"--fast 指定的賽事不在 {target_date} 要取樣的賽事裡：{raw}")
    return fast_key


def main(
    argv=None, now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] = time.sleep, fetch: Callable[[str], str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="量測官網賽事頁（#395）")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="依表定時間取樣官網賽事頁")
    run_cmd.add_argument("--out", required=True, help="輸出目錄")
    run_cmd.add_argument("--date", help="目標日期（YYYY-MM-DD，預設台北今天）")
    run_cmd.add_argument("--fast", help="每 10 秒取樣的賽事（例 game/351，預設當天最早一場）")
    run_cmd.add_argument("--only", help="只量列出的賽事，逗號分隔（例 wgame/293,game/351）")
    run_cmd.add_argument("--max-minutes", type=int, default=DEFAULT_MAX_MINUTES, help=f"最長執行分鐘數（預設 {DEFAULT_MAX_MINUTES}）")
    sum_cmd = commands.add_parser("summary", help="由 samples.jsonl 產生 Markdown 摘要")
    sum_cmd.add_argument("--out", required=True, help="取樣輸出目錄")

    args = parser.parse_args(argv)
    if args.command == "summary":
        return run_summary(Path(args.out))

    now = now or taipei_now
    today = now().strftime("%Y-%m-%d")
    try:
        target_date = validate_date(args.date, today)
        max_minutes = validate_max_minutes(args.max_minutes)
        available = load_matches_for_date(target_date)
        selected = _validate_only(args.only, available, target_date)
        fast_key = _validate_fast(args.fast, selected, target_date)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    if not selected:
        print(f"{target_date} 沒有可取樣的賽事")
        return 0

    configured = [
        MatchSpec(key=m.key, start_at=m.start_at, interval=FAST_INTERVAL if m.key == fast_key else DEFAULT_INTERVAL)
        for m in selected
    ]
    return run_sampling(configured, Path(args.out), max_minutes=max_minutes, now=now, sleep=sleep, fetch=fetch)


if __name__ == "__main__":
    sys.exit(main())
