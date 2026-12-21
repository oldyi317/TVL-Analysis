"""記錄官網賽事頁與比分服務回應的對照（#399，2026-12-19、12-20 用）。"""

import argparse
import json
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import requests

from src.etl import official_site
from src.etl.match_page_sampler import (
    BLOCKED_STATUS_CODES,
    DEFAULT_MAX_MINUTES,
    TAIPEI,
    MatchSpec,
    _extract_set_cells,
    _parse_int,
    load_matches_for_date,
    parse_match_page,
    taipei_now,
)
from src.utils.constants import TVL_BASE_URL
from src.utils.match_status import is_finished

SCORES_URL = "https://score.vstat.tw/scores"
# User-Agent 不要改，日誌統計靠它排除這支程式自己的請求
SCORES_HEADERS = {"Origin": "https://vstat.tw", "User-Agent": "tvl-399-recorder"}
BURST_EVERY = timedelta(minutes=20)
BURST_LENGTH = timedelta(minutes=2)
STEP_SECONDS = 10
FINISH_WAIT = timedelta(minutes=10)
_BLOCKED_ERRORS = {str(code) for code in BLOCKED_STATUS_CODES}


def read_official(key: str, fetch: Callable[[str], str]) -> dict:
    try:
        page = parse_match_page(fetch(f"{TVL_BASE_URL}/{key}"))
    except requests.RequestException as exc:
        return {"error": str(getattr(exc.response, "status_code", None) or type(exc).__name__)}
    cells = _extract_set_cells(page.cells)
    if cells is None:
        return {"error": "沒有比分表"}
    pairs = [(_parse_int(h), _parse_int(a)) for h, a in zip(*cells)]
    return {"badge": page.badge, "sets": [p for p in pairs if None not in p], "finished": is_finished(pairs, page.is_golden)}


def read_scores(get=requests.get) -> dict:
    try:
        res = get(SCORES_URL, headers=SCORES_HEADERS, timeout=15)
        if res.status_code != 200:
            code = re.search(r"\b(1102|1027)\b", res.text)
            return {"error": f"{res.status_code} 錯誤 {code.group() if code else '不明'}"}
        return res.json()
    except (requests.RequestException, ValueError) as exc:
        return {"error": type(exc).__name__}


def _next_burst_at(current: datetime) -> datetime:
    every_minutes = int(BURST_EVERY.total_seconds()) // 60
    slot = (current.minute // every_minutes + 1) * every_minutes
    return current.replace(minute=0, second=0, microsecond=0) + timedelta(minutes=slot)


def _find_service_match(got: dict, key: str) -> dict | None:
    group = "women" if key.startswith("w") else "men"
    game_id = int(key.split("/")[1])
    return next((m for m in got.get("matches", []) if (m["group"], m["game_id"]) == (group, game_id)), None)


def _append_row(jsonl_path: Path, row: dict, page: dict, page_at: datetime, score: dict | None, got: dict) -> None:
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"{page_at:%H:%M:%S} {row['match']} 官網 {page.get('sets', page.get('error'))} 本站 "
        f"{score and score['sets']} {got.get('error') or ''}",
        flush=True,
    )


def run_recording(
    matches: list[MatchSpec],
    out_dir: Path,
    target_date: str,
    until: datetime,
    *,
    max_minutes: int = DEFAULT_MAX_MINUTES,
    now: Callable[[], datetime] = taipei_now,
    sleep: Callable[[float], None] = time.sleep,
    fetch: Callable[[str], str] | None = None,
    scores: Callable[[], dict] | None = None,
) -> int:
    fetch = fetch or official_site.fetch_html_unpaced
    scores = scores or read_scores
    out_dir.mkdir(parents=True, exist_ok=True)

    probe = scores()
    if "error" in probe:
        print(f"比分服務讀不到：{probe['error']}", flush=True)
    else:
        print(f"比分服務：next_read_seconds={probe.get('next_read_seconds')}，賽事 {len(probe.get('matches', []))} 場", flush=True)

    if not matches:
        print("賽事：（無）", flush=True)
        return 0
    print(f"賽事：{', '.join(f'{m.key} {m.start_at:%H:%M}' for m in matches)}", flush=True)

    stop_at = min(until, now() + timedelta(minutes=max_minutes))
    jsonl_path = out_dir / f"record-{target_date}.jsonl"
    done: set[str] = set()
    seen: set[str] = set()
    finished_at: dict[str, datetime] = {}

    while now() < stop_at and len(done) < len(matches):
        active = [m.key for m in matches if now() >= m.start_at and m.key not in done]
        burst_end = min(now() + BURST_LENGTH, stop_at)
        while active and now() < burst_end:
            tick = now()
            got = scores()
            got_at = now()
            for key in list(active):
                page = read_official(key, fetch)
                page_at = now()
                score = _find_service_match(got, key)
                row = {
                    "match": key,
                    "official_at": page_at.isoformat(),
                    "official": page,
                    "service_at": got_at.isoformat(),
                    "service_error": got.get("error"),
                    "service": score,
                    "next": got.get("next_read_seconds"),
                }
                _append_row(jsonl_path, row, page, page_at, score, got)

                if page.get("error") in _BLOCKED_ERRORS:
                    print(f"官網回 {page['error']}，停止取樣；先看每日更新有沒有受影響", file=sys.stderr, flush=True)
                    return 1

                first_observation = key not in seen
                if "error" not in page:
                    seen.add(key)

                if page.get("finished"):
                    # 第二段接續執行時會遇到早早打完的賽事；第一次看到就打完直接結束，不再多等 10 分鐘
                    if first_observation:
                        done.add(key)
                        active.remove(key)
                    else:
                        finished_at.setdefault(key, page_at)
                        if (score and score["status"] == "finished") or page_at - finished_at[key] > FINISH_WAIT:
                            done.add(key)
                            active.remove(key)
                elif page.get("sets") == [] or "error" in page:
                    active.remove(key)

            if not active:
                break
            wait = min(STEP_SECONDS - (now() - tick).total_seconds(), (stop_at - now()).total_seconds())
            if wait > 0:
                sleep(wait)

        if len(done) == len(matches) or now() >= stop_at:
            break
        next_wake = min(_next_burst_at(now()), stop_at)
        wait = (next_wake - now()).total_seconds()
        if wait > 0:
            sleep(wait)

    return 0


def lags(rows: list[dict]) -> list[tuple[str, str, int | None, str | None]]:
    """同一段取樣裡，某個比分在官網與本站各自第一次出現的時間差（秒）。段的第一筆不算，不知道它何時出現。"""
    result: list[tuple[str, str, int | None, str | None]] = []
    burst: list[dict] = []
    for row in [*rows, None]:
        if row and (not burst or datetime.fromisoformat(row["official_at"]) - datetime.fromisoformat(burst[-1]["official_at"]) < timedelta(seconds=90)):
            burst.append(row)
            continue
        seen = [json.dumps(burst[0]["official"].get("sets"))] if burst else []
        for r in burst[1:]:
            sets = json.dumps(r["official"].get("sets"))
            if sets in seen:
                continue
            seen.append(sets)
            hit = next((x for x in burst if x["service"] and json.dumps(x["service"]["sets"]) == sets), None)
            if hit:
                delta = round((datetime.fromisoformat(hit["service_at"]) - datetime.fromisoformat(r["official_at"])).total_seconds())
                result.append((r["official_at"], sets, delta, hit["service"]["fetched_at"]))
            else:
                result.append((r["official_at"], sets, None, None))
        burst = [row] if row else []
    return result


def format_report(rows: list[dict]) -> str:
    sections: list[str] = []
    for key in dict.fromkeys(r["match"] for r in rows):
        mine = [r for r in rows if r["match"] == key]
        found = lags(mine)
        values = sorted(v for _, _, v, _ in found if v is not None)
        lines = [
            f"### {key}",
            "",
            (
                f"對官網取樣 {len(mine)} 次（這些不是比分服務發的），"
                f"官網讀不到 {sum('error' in r['official'] for r in mine)} 次，"
                f"本站讀不到 {sum(r['service_error'] is not None for r in mine)} 次"
            ),
        ]
        if values:
            lines.append(
                f"落後官網：中位數 {values[len(values) // 2]} 秒、最長 {values[-1]} 秒"
                f"（{len(values)} 個比分；精度約 10 秒，負值表示本站先看到；卡片還要再加最多 15 秒的讀取間隔）"
            )
        lines.extend([
            "",
            "| 官網首次出現 | 官網比分 | 本站落後（秒） | 本站取得時間 |",
            "|---|---|---|---|",
        ])
        for t, sets, lag, fetched in found:
            lag_text = "這段取樣內沒出現" if lag is None else str(lag)
            fetched_text = (fetched or "—")[11:19] or "—"
            lines.append(f"| {t[11:19]} | {sets} | {lag_text} | {fetched_text} |")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _validate_date(raw: str | None, today: str) -> str:
    if raw is None:
        return today
    try:
        date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"--date 格式不對，要 YYYY-MM-DD，收到：{raw}") from exc
    return raw


def _validate_until(raw: str, target_date: str) -> datetime:
    try:
        return datetime.strptime(f"{target_date} {raw}", "%Y-%m-%d %H:%M").replace(tzinfo=TAIPEI)
    except ValueError as exc:
        raise ValueError(f"--until 格式不對，要 HH:MM，收到：{raw}") from exc


def _validate_max_minutes(value: int) -> int:
    if value <= 0:
        raise ValueError(f"--max-minutes 格式不對，要正整數，收到：{value}")
    return value


def main(
    argv=None,
    *,
    now: Callable[[], datetime] = taipei_now,
    sleep: Callable[[float], None] = time.sleep,
    fetch: Callable[[str], str] | None = None,
    scores: Callable[[], dict] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="記錄官網比分與比分服務回應的對照（#399）")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="依表定時間記錄官網與比分服務")
    run_cmd.add_argument("--out", required=True, help="輸出目錄")
    run_cmd.add_argument("--date", help="目標日期（YYYY-MM-DD，預設台北今天）")
    run_cmd.add_argument("--until", default="21:40", help="結束時間（HH:MM，預設 21:40）")
    run_cmd.add_argument("--max-minutes", type=int, default=DEFAULT_MAX_MINUTES, help=f"最長執行分鐘數（預設 {DEFAULT_MAX_MINUTES}）")

    rep_cmd = commands.add_parser("report", help="由 record-<date>.jsonl 產生 Markdown 報表")
    rep_cmd.add_argument("--out", required=True, help="紀錄輸出目錄")
    rep_cmd.add_argument("--date", help="目標日期（YYYY-MM-DD，預設台北今天）")

    args = parser.parse_args(argv)
    today = now().strftime("%Y-%m-%d")
    try:
        target_date = _validate_date(args.date, today)
        if args.command == "run":
            until = _validate_until(args.until, target_date)
            max_minutes = _validate_max_minutes(args.max_minutes)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    if args.command == "report":
        jsonl_path = out_dir / f"record-{target_date}.jsonl"
        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if jsonl_path.exists() else []
        if not lines:
            print("沒有紀錄")
            return 0
        print(format_report([json.loads(ln) for ln in lines]))
        return 0

    matches = load_matches_for_date(target_date)
    return run_recording(
        matches,
        out_dir,
        target_date,
        until,
        max_minutes=max_minutes,
        now=now,
        sleep=sleep,
        fetch=fetch,
        scores=scores,
    )


if __name__ == "__main__":
    sys.exit(main())
