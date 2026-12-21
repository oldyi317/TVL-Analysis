import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from src.etl import match_page_sampler
from src.etl.match_page_sampler import (
    DEFAULT_INTERVAL,
    FAST_INTERVAL,
    MatchSpec,
    format_summary_markdown,
    main,
    parse_match_page,
    run_sampling,
    summarize_samples,
)
from src.utils.db_config import get_connection
from tests.conftest import connect_seeded, http_error, match_page_with_sets

TAIPEI = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parents[1]
UNPLAYED_HTML = (ROOT / "tests" / "fixtures" / "match_game_unplayed_sample.html").read_text(encoding="utf-8")


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


def make_page(home_sets: list[int], away_sets: list[int], badge: str | None = None, golden: bool = False) -> str:
    html = match_page_with_sets(home_sets, away_sets, golden=golden)
    if badge is not None:
        html = html.replace("<body>", f'<body><span class="badge">{badge}</span>', 1)
    return html


def make_fetch(
    pages: dict[str, list[str | Exception]],
    clock: FakeClock | None = None,
    cost_seconds: float = 0.0,
):
    queues = {url: list(seq) for url, seq in pages.items()}
    calls: list[tuple[datetime, str]] = []

    def fetch(url: str) -> str:
        if clock is not None and cost_seconds:
            clock.sleep(cost_seconds)
        calls.append((clock.now() if clock is not None else datetime.now(TAIPEI), url))
        seq = queues[url]
        item = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(item, Exception):
            raise item
        return item

    return fetch, calls


def _read_samples(out_dir: Path) -> list[dict]:
    lines = (out_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_default_fetch_is_the_unpaced_one(tmp_path, monkeypatch):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": [make_page([25, 25, 25], [18, 18, 18], badge="已完賽")]})
    monkeypatch.setattr(match_page_sampler.official_site, "fetch_html_unpaced", fetch)

    code = run_sampling([MatchSpec("game/351", start)], tmp_path, max_minutes=5, now=clock.now, sleep=clock.sleep)

    assert code == 0
    assert calls


def test_sampling_intervals_and_scheduled_start(tmp_path):
    start_fast = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    start_slow = datetime(2026, 12, 12, 13, 0, 30, tzinfo=TAIPEI)
    clock = FakeClock(datetime(2026, 12, 12, 12, 59, 45, tzinfo=TAIPEI))
    fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [
                make_page([10], [8], badge="進行中"),
                make_page([25, 25, 25], [20, 20, 20], badge="進行中"),
                make_page([25, 25, 25], [20, 20, 20], badge="已完賽"),
            ],
            "https://tvl.ctvba.org.tw/game/351": [
                UNPLAYED_HTML,
                make_page([25, 25, 25], [18, 18, 18], badge="已完賽"),
            ],
        }
    )
    matches = [
        MatchSpec("wgame/293", start_fast, FAST_INTERVAL),
        MatchSpec("game/351", start_slow, DEFAULT_INTERVAL),
    ]

    code = run_sampling(matches, tmp_path, max_minutes=5, now=clock.now, sleep=clock.sleep, fetch=fetch)

    assert code == 0
    rows = _read_samples(tmp_path)
    fast_times = [r["at"] for r in rows if r["match"] == "wgame/293"]
    slow_times = [r["at"] for r in rows if r["match"] == "game/351"]
    assert fast_times == [
        "2026-12-12T13:00:00+08:00",
        "2026-12-12T13:00:10+08:00",
        "2026-12-12T13:00:20+08:00",
    ]
    assert slow_times == [
        "2026-12-12T13:00:30+08:00",
        "2026-12-12T13:01:30+08:00",
    ]


def test_no_drift_and_no_catchup_when_fetch_slow(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    costs = [3, 25, 0, 0]
    pages = [
        UNPLAYED_HTML,
        make_page([12], [10], badge="進行中"),
        make_page([20], [18], badge="進行中"),
        make_page([25, 25, 25], [15, 15, 15], badge="已完賽"),
    ]

    def fetch(_url: str) -> str:
        clock.sleep(costs.pop(0))
        return pages.pop(0)

    code = run_sampling(
        [MatchSpec("wgame/293", start, FAST_INTERVAL)],
        tmp_path / "slow",
        max_minutes=5,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )

    assert code == 0
    times = [r["at"] for r in _read_samples(tmp_path / "slow")]
    # 13:00:00 取頁花 3 秒 -> 下次仍排 13:00:10（不漂移）；13:00:10 花 25 秒到 13:00:35 -> 立刻取一次、下次 13:00:45（不補跑）
    assert times == [
        "2026-12-12T13:00:00+08:00",
        "2026-12-12T13:00:10+08:00",
        "2026-12-12T13:00:35+08:00",
        "2026-12-12T13:00:45+08:00",
    ]

    # 晚於表定時間才啟動：首筆從啟動時起算，不以過去的表定時間連發補跑
    late_clock = FakeClock(datetime(2026, 12, 12, 13, 5, 0, tzinfo=TAIPEI))
    late_fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [
                make_page([10], [8], badge="進行中"),
                make_page([25, 25, 25], [15, 15, 15], badge="已完賽"),
            ]
        }
    )
    code = run_sampling(
        [MatchSpec("wgame/293", start, FAST_INTERVAL)],
        tmp_path / "late",
        max_minutes=5,
        now=late_clock.now,
        sleep=late_clock.sleep,
        fetch=late_fetch,
    )
    assert code == 0
    assert [r["at"] for r in _read_samples(tmp_path / "late")] == [
        "2026-12-12T13:05:00+08:00",
        "2026-12-12T13:05:10+08:00",
    ]


def test_save_full_page_only_on_specified_triggers(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    p1 = UNPLAYED_HTML
    p2 = make_page([1], [0], badge=None)
    p3 = make_page([1], [0], badge=None)
    p4 = make_page([25, 0], [18, 1], badge=None).replace("<td>25</td><td>0</td>", "<td>25</td><td></td>", 1)
    p5 = make_page([25, 10], [18, 8], badge="進行中")
    p6 = make_page([25, 25, 25], [18, 18, 18], badge="進行中")
    p7 = make_page([25, 25, 25], [18, 18, 18], badge="已完賽")
    fetch, _ = make_fetch({"https://tvl.ctvba.org.tw/game/351": [p1, p2, p3, p4, p5, p6, p7]})

    code = run_sampling(
        [MatchSpec("game/351", start, FAST_INTERVAL)],
        tmp_path,
        max_minutes=5,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )

    assert code == 0
    rows = _read_samples(tmp_path)
    saved = [r["saved"] for r in rows]
    assert saved[2] is None  # 無任何變化時不存檔
    assert all(name is not None for i, name in enumerate(saved) if i != 2)
    assert len(set(name for name in saved if name)) == 6
    pages_dir = tmp_path / "pages"
    actual_files = sorted(p.name for p in pages_dir.iterdir())
    assert actual_files == sorted(name for name in saved if name)
    assert "first-sample" in saved[0] and "badge-change" not in saved[0]
    assert "first-score" in saved[1] and "set1" in saved[1]
    assert "set2" in saved[3] and "first-score" not in saved[3]
    assert "badge-change" in saved[4]
    assert "set3" in saved[5] and "finished" in saved[5]
    assert "badge-change" in saved[6] and "finished" not in saved[6]
    assert rows[4]["badge"] == "進行中" and rows[6]["badge"] == "已完賽"
    assert rows[1]["cells"][1][1] == "1"
    assert (pages_dir / saved[1]).read_text(encoding="utf-8") == p2


def test_stop_immediately_on_403_429_and_missing_table(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)

    # 403 帶含中文的 HTML 內文（且未設 encoding）：補 utf-8 後存 blocked 頁並立刻回 1
    out_403 = tmp_path / "case_403"
    body_403 = "<html>" + "a" * 500 + "封</html>"
    err_403 = http_error(403, "https://tvl.ctvba.org.tw/wgame/293")
    err_403.response._content = body_403.encode("utf-8")
    clock = FakeClock(start)
    fetch, calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [err_403],
            "https://tvl.ctvba.org.tw/game/351": [UNPLAYED_HTML],
        }
    )
    code = run_sampling(
        [
            MatchSpec("wgame/293", start, FAST_INTERVAL),
            MatchSpec("game/351", start + timedelta(seconds=5), DEFAULT_INTERVAL),
        ],
        out_403,
        max_minutes=5,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 1
    assert len(calls) == 1
    rows = _read_samples(out_403)
    assert len(rows) == 1
    assert rows[0]["status"] == 403 and rows[0]["error"] is None
    assert rows[0]["saved"] is not None and "blocked" in rows[0]["saved"]
    assert (out_403 / "pages" / rows[0]["saved"]).read_text(encoding="utf-8") == body_403

    # 429 空內文：不存檔、記紀錄、立刻回 1
    out_429 = tmp_path / "case_429"
    clock = FakeClock(start)
    fetch, _ = make_fetch({"https://tvl.ctvba.org.tw/wgame/293": [http_error(429)]})
    code = run_sampling(
        [MatchSpec("wgame/293", start, FAST_INTERVAL)],
        out_429,
        max_minutes=5,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 1
    rows = _read_samples(out_429)
    assert len(rows) == 1 and rows[0]["status"] == 429 and rows[0]["saved"] is None

    # 200 但沒有 table.match_table：記一筆、存 blocked 頁、立刻回 1
    out_200 = tmp_path / "case_200"
    clock = FakeClock(start)
    fetch, _ = make_fetch({"https://tvl.ctvba.org.tw/wgame/293": ["<html><body>challenge</body></html>"]})
    code = run_sampling(
        [MatchSpec("wgame/293", start, FAST_INTERVAL)],
        out_200,
        max_minutes=5,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 1
    rows = _read_samples(out_200)
    assert len(rows) == 1
    assert rows[0]["status"] == 200 and rows[0]["cells"] is None
    assert rows[0]["saved"] is not None and "blocked" in rows[0]["saved"]


def test_transient_errors_stop_after_three_consecutive_and_reset_on_success(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [
                requests.Timeout("read timed out"),
                http_error(500),
                make_page([12], [10], badge="進行中"),
                requests.ConnectionError("dns failed"),
                http_error(502),
                requests.Timeout("again"),
            ],
            "https://tvl.ctvba.org.tw/game/351": [
                http_error(503),
                http_error(503),
            ],
        }
    )

    code = run_sampling(
        [
            MatchSpec("wgame/293", start, FAST_INTERVAL),
            MatchSpec("game/351", start + timedelta(seconds=5), DEFAULT_INTERVAL),
        ],
        tmp_path,
        max_minutes=10,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )

    assert code == 1
    rows = _read_samples(tmp_path)
    w_rows = [r for r in rows if r["match"] == "wgame/293"]
    assert [r["status"] for r in w_rows] == [None, 500, 200, None, 502, None]
    assert w_rows[0]["error"].startswith("Timeout:")
    assert w_rows[1]["error"] is None
    assert w_rows[2]["error"] is None
    assert w_rows[3]["error"].startswith("ConnectionError:")
    assert w_rows[4]["error"] is None
    assert w_rows[5]["error"].startswith("Timeout:")


def test_match_ends_when_badge_changes_after_finish(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)

    # 打完後隔兩次徽章才改：改完那一刻存頁並結束
    out_later = tmp_path / "later"
    clock = FakeClock(start)
    fetch, calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([25, 25, 20], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
            ]
        }
    )
    code = run_sampling(
        [MatchSpec("game/351", start, FAST_INTERVAL)],
        out_later,
        max_minutes=20,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 0
    assert len(calls) == 4
    rows = _read_samples(out_later)
    assert "badge-change" in rows[-1]["saved"]

    # 打完當筆徽章同時改變：當場結束，不再多取
    out_same = tmp_path / "same"
    clock = FakeClock(start)
    fetch, calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([25, 25, 20], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
            ]
        }
    )
    code = run_sampling(
        [MatchSpec("game/351", start, FAST_INTERVAL)],
        out_same,
        max_minutes=20,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 0
    assert len(calls) == 2


def test_match_ends_ten_minutes_after_finish_if_badge_unchanged(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([25, 25, 20], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="進行中"),
            ]
        }
    )

    code = run_sampling(
        [MatchSpec("game/351", start, DEFAULT_INTERVAL)],
        tmp_path,
        max_minutes=30,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )

    assert code == 0
    rows = _read_samples(tmp_path)
    # 13:00:00 未打完；13:01:00 打完；之後每分鐘取到 13:11:00（打完後滿 10 分鐘）結束
    assert rows[0]["at"] == "2026-12-12T13:00:00+08:00"
    assert rows[-1]["at"] == "2026-12-12T13:11:00+08:00"
    assert len(rows) == 12

    # 打完後第 10 分鐘那次遇到暫時性錯誤，同樣受 10 分鐘上限約束結束
    err_clock = FakeClock(start)
    finished_page = make_page([25, 25, 25], [18, 18, 15], badge="進行中")
    err_fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([25, 25, 20], [18, 18, 15], badge="進行中"),
                *([finished_page] * 10),
                requests.Timeout("timed out"),
                finished_page,
            ]
        }
    )
    code = run_sampling(
        [MatchSpec("game/351", start, DEFAULT_INTERVAL)],
        tmp_path / "err_after_finish",
        max_minutes=30,
        now=err_clock.now,
        sleep=err_clock.sleep,
        fetch=err_fetch,
    )
    assert code == 0
    err_rows = _read_samples(tmp_path / "err_after_finish")
    assert len(err_rows) == 12
    assert err_rows[-1]["at"] == "2026-12-12T13:11:00+08:00"


def test_max_minutes_stops_cleanly_with_exit_zero(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, _ = make_fetch({"https://tvl.ctvba.org.tw/game/351": [UNPLAYED_HTML]})

    code = run_sampling(
        [MatchSpec("game/351", start, DEFAULT_INTERVAL)],
        tmp_path,
        max_minutes=2,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )

    assert code == 0
    rows = _read_samples(tmp_path)
    assert [r["at"] for r in rows] == [
        "2026-12-12T13:00:00+08:00",
        "2026-12-12T13:01:00+08:00",
    ]


def test_golden_set_finish_detection(tmp_path):
    start = datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([15], [13], badge="進行中", golden=True),
                make_page([15], [13], badge="已完賽", golden=True),
            ]
        }
    )

    code = run_sampling(
        [MatchSpec("game/351", start, FAST_INTERVAL)],
        tmp_path,
        max_minutes=10,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )

    assert code == 0
    assert len(calls) == 2
    rows = _read_samples(tmp_path)
    assert "finished" in rows[0]["saved"]


def _sample_row(
    at: str,
    match: str,
    home_sets: list[str] | None,
    away_sets: list[str] | None,
    *,
    status: int | None = 200,
    error: str | None = None,
    badge: str | None = "進行中",
    golden: bool | None = None,
    saved: str | None = None,
) -> dict:
    cells = None
    if home_sets is not None and away_sets is not None:
        cells = [
            ["TEAM", "1", "2", "3", "4", "5", "Total"],
            ["主隊", *home_sets, "0"],
            ["客隊", *away_sets, "0"],
        ]
        if golden is None:
            golden = False
    return {
        "at": at,
        "match": match,
        "status": status,
        "error": error,
        "badge": badge,
        "cells": cells,
        "golden": golden,
        "saved": saved,
    }


def test_summary_computation_and_markdown():
    records = [
        _sample_row(
            "2026-12-12T13:00:00+08:00",
            "wgame/293",
            ["", "", "", "", ""],
            ["", "", "", "", ""],
            badge=None,
            saved="wgame_293_130000_first-sample.html",
        ),
        _sample_row(
            "2026-12-12T13:00:10+08:00",
            "wgame/293",
            ["5", "0", "", "", ""],
            ["3", "0", "", "", ""],
            badge="進行中",
            saved="wgame_293_130010_first-score_set1.html",
        ),
        # 失敗紀錄不應污染徽章清單或切斷比分基準
        _sample_row(
            "2026-12-12T13:00:20+08:00",
            "wgame/293",
            None,
            None,
            status=None,
            error="Timeout: timed out",
            badge=None,
        ),
        _sample_row(
            "2026-12-12T13:00:30+08:00",
            "wgame/293",
            ["5", "0", "", "", ""],
            ["3", "0", "", "", ""],
            badge="進行中",
        ),
        _sample_row(
            "2026-12-12T13:00:50+08:00",
            "wgame/293",
            ["25", "25", "25", "", ""],
            ["20", "18", "19", "", ""],
            badge="進行中",
            saved="wgame_293_130050_set2_set3_finished.html",
        ),
        _sample_row(
            "2026-12-12T13:01:20+08:00",
            "wgame/293",
            ["25", "25", "25", "", ""],
            ["20", "18", "19", "", ""],
            badge="已完賽",
            saved="wgame_293_130120_badge-change.html",
        ),
    ]

    summaries = summarize_samples(records)
    assert len(summaries) == 1
    s = summaries[0]
    assert s.match == "wgame/293"
    assert s.sample_count == 6
    assert s.failure_count == 1
    assert s.first_at == "2026-12-12T13:00:00+08:00"
    assert s.last_at == "2026-12-12T13:01:20+08:00"
    # 比分變動：13:00:10、13:00:50（共 2 次，間隔 40 秒）-> 若要測中位數另加或再一筆
    assert s.score_changes == 2
    assert s.badges == ["沒有徽章", "進行中", "已完賽"]
    assert s.unplayed_cells == {"": 20, "0": 4}
    assert s.finish_to_badge_seconds == 30.0
    assert s.saved_pages == [
        "wgame_293_130000_first-sample.html",
        "wgame_293_130010_first-score_set1.html",
        "wgame_293_130050_set2_set3_finished.html",
        "wgame_293_130120_badge-change.html",
    ]

    # 補測三次以上變動的最短／中位數／最長計算
    more = [
        _sample_row("2026-12-12T15:00:00+08:00", "game/351", ["", "", "", "", ""], ["", "", "", "", ""]),
        _sample_row("2026-12-12T15:00:10+08:00", "game/351", ["1", "", "", "", ""], ["0", "", "", "", ""]),
        _sample_row("2026-12-12T15:00:40+08:00", "game/351", ["2", "", "", "", ""], ["1", "", "", "", ""]),
        _sample_row("2026-12-12T15:01:40+08:00", "game/351", ["3", "", "", "", ""], ["1", "", "", "", ""]),
        _sample_row("2026-12-12T15:02:00+08:00", "game/351", ["4", "", "", "", ""], ["1", "", "", "", ""]),
    ]
    s2 = summarize_samples(more)[0]
    assert s2.score_changes == 4
    # 變動時間：15:00:10 -> 15:00:40 (30s) -> 15:01:40 (60s) -> 15:02:00 (20s)
    assert s2.min_interval == 20.0
    assert s2.median_interval == 30.0
    assert s2.max_interval == 60.0
    assert s2.unplayed_cells == {"": 32}

    md = format_summary_markdown(summaries + [s2])
    assert "## wgame/293" in md
    assert "6 筆（失敗 1 筆）" in md
    assert "沒有徽章、進行中、已完賽" in md
    assert "30 秒" in md
    assert "最短 20 秒／中位數 30 秒／最長 60 秒" in md
    assert "`''`（20 次）、`'0'`（4 次）" in md


def test_summary_edge_cases(tmp_path, capsys):
    # 不足兩次變動、沒看到徽章改變
    records = [
        _sample_row("2026-12-12T13:00:00+08:00", "game/351", ["", "", "", "", ""], ["", "", "", "", ""], badge="進行中"),
        _sample_row("2026-12-12T13:01:00+08:00", "game/351", ["25", "25", "25", "", ""], ["20", "20", "20", "", ""], badge="進行中"),
    ]
    summaries = summarize_samples(records)
    assert summaries[0].score_changes == 1
    assert summaries[0].min_interval is None
    assert summaries[0].finish_to_badge_seconds is None
    md = format_summary_markdown(summaries)
    assert "不足兩次變動" in md
    assert "沒看到徽章改變" in md

    # 不存在或空的 samples.jsonl：印一行「沒有取樣紀錄」，回 0
    assert main(["summary", "--out", str(tmp_path / "missing")]) == 0
    assert capsys.readouterr().out.strip() == "沒有取樣紀錄"

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "samples.jsonl").write_text("", encoding="utf-8")
    assert main(["summary", "--out", str(empty_dir)]) == 0
    assert capsys.readouterr().out.strip() == "沒有取樣紀錄"

    # 打完當筆徽章已變（0 秒）、後續再變取第一次、200 缺比分表算失敗但仍列存檔
    zero_records = [
        _sample_row("2026-12-12T13:00:00+08:00", "game/351", ["25", "25", "20", "", ""], ["20", "20", "18", "", ""], badge="進行中"),
        _sample_row("2026-12-12T13:00:05+08:00", "game/351", None, None, status=200, badge="封鎖", saved="game_351_130005_blocked.html"),
        _sample_row("2026-12-12T13:00:10+08:00", "game/351", ["25", "25", "25", "", ""], ["20", "20", "18", "", ""], badge="已完賽"),
        _sample_row("2026-12-12T13:00:40+08:00", "game/351", ["25", "25", "25", "", ""], ["20", "20", "18", "", ""], badge="已核對"),
    ]
    zero_summary = summarize_samples(zero_records)[0]
    assert zero_summary.failure_count == 1
    assert zero_summary.saved_pages == ["game_351_130005_blocked.html"]
    assert zero_summary.finish_to_badge_seconds == 0.0

    # 第一筆就打完且徽章未再改變：不誤算秒數
    already_done = [
        _sample_row("2026-12-12T13:00:00+08:00", "game/351", ["25", "25", "25", "", ""], ["20", "20", "18", "", ""], badge="已完賽"),
        _sample_row("2026-12-12T13:00:30+08:00", "game/351", ["25", "25", "25", "", ""], ["20", "20", "18", "", ""], badge="已完賽"),
    ]
    assert summarize_samples(already_done)[0].finish_to_badge_seconds is None


def test_cli_db_selection_fast_default_only_null_start_and_validation(tmp_path, tmp_db_path, monkeypatch, capsys):
    conn = connect_seeded(tmp_db_path)
    conn.executemany(
        """
        INSERT INTO matches (game_id, gender, cup_id, match_date, start_time, home_team, away_team)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (100, "M", 21, "2026-12-12", "11:00", "屏東台電", "雲林美津濃"),
            (293, "F", 22, "2026-12-12", "13:00", "高雄台電", "臺北鯨華"),
            (351, "M", 22, "2026-12-12", "15:00", "屏東台電", "雲林美津濃"),
            (352, "M", 22, "2026-12-12", None, "桃園臺產", "連莊"),
        ],
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(match_page_sampler, "get_connection", lambda: get_connection(db_path=tmp_db_path))

    # 預設取樣：只取最新 cup_id=22，wgame/293 為最早一場故預設 10 秒，game/351 為 60 秒，game/352 略過
    out_default = tmp_path / "out_default"
    clock = FakeClock(datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI))
    fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [
                make_page([10], [8], badge="進行中"),
                make_page([25, 25, 25], [20, 20, 20], badge="已完賽"),
            ],
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([12], [11], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 18], badge="已完賽"),
            ],
        }
    )
    code = main(
        ["run", "--out", str(out_default), "--date", "2026-12-12", "--max-minutes", "150"],
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "略過 game/352" in stdout
    rows = _read_samples(out_default)
    assert [r["at"] for r in rows if r["match"] == "wgame/293"] == [
        "2026-12-12T13:00:00+08:00",
        "2026-12-12T13:00:10+08:00",
    ]
    assert [r["at"] for r in rows if r["match"] == "game/351"] == [
        "2026-12-12T15:00:00+08:00",
        "2026-12-12T15:01:00+08:00",
    ]
    assert all(r["match"] != "game/100" for r in rows)

    # --only game/351：只取這一場且預設改以它為 10 秒場
    out_only = tmp_path / "out_only"
    clock_only = FakeClock(datetime(2026, 12, 12, 15, 0, 0, tzinfo=TAIPEI))
    fetch_only, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([12], [11], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 18], badge="已完賽"),
            ]
        }
    )
    code = main(
        ["run", "--out", str(out_only), "--date", "2026-12-12", "--only", "game/351"],
        now=clock_only.now,
        sleep=clock_only.sleep,
        fetch=fetch_only,
    )
    assert code == 0
    assert [r["at"] for r in _read_samples(out_only)] == [
        "2026-12-12T15:00:00+08:00",
        "2026-12-12T15:00:10+08:00",
    ]

    # 當天沒有賽事：印說明回 0
    code = main(
        ["run", "--out", str(tmp_path / "empty_day"), "--date", "2026-12-20"],
        now=lambda: datetime(2026, 12, 20, 12, 0, 0, tzinfo=TAIPEI),
    )
    assert code == 0
    assert "2026-12-20 沒有可取樣的賽事" in capsys.readouterr().out

    # 參數驗證失敗皆回 2 並印錯誤訊息
    invalid_cases = [
        ["run", "--out", str(tmp_path / "bad1"), "--date", "2026/12/12"],
        ["run", "--out", str(tmp_path / "bad2"), "--date", "2026-02-30"],
        ["run", "--out", str(tmp_path / "bad3"), "--date", "2026-12-12", "--only", "game/999"],
        ["run", "--out", str(tmp_path / "bad4"), "--date", "2026-12-12", "--only", ""],
        ["run", "--out", str(tmp_path / "bad5"), "--date", "2026-12-12", "--fast", "game/999"],
        ["run", "--out", str(tmp_path / "bad6"), "--date", "2026-12-12", "--only", "game/351", "--fast", "wgame/293"],
        ["run", "--out", str(tmp_path / "bad7"), "--date", "2026-12-12", "--max-minutes", "0"],
    ]
    for argv in invalid_cases:
        assert main(argv) == 2
        assert capsys.readouterr().err.strip()

    # 不傳 --date（依台北今天）、--only 逗號分隔多場且反序傳入（仍依開賽時間排序，較早的 wgame/293 用 10 秒）
    out_today = tmp_path / "out_today_multi"
    clock_today = FakeClock(datetime(2026, 12, 12, 13, 0, 0, tzinfo=TAIPEI))
    fetch_today, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [
                make_page([10], [8], badge="進行中"),
                make_page([25, 25, 25], [20, 20, 20], badge="已完賽"),
            ],
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([12], [11], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 18], badge="已完賽"),
            ],
        }
    )
    assert (
        main(
            ["run", "--out", str(out_today), "--only", "game/351,wgame/293", "--max-minutes", "150"],
            now=clock_today.now,
            sleep=clock_today.sleep,
            fetch=fetch_today,
        )
        == 0
    )
    today_rows = _read_samples(out_today)
    assert [r["at"] for r in today_rows if r["match"] == "wgame/293"] == [
        "2026-12-12T13:00:00+08:00",
        "2026-12-12T13:00:10+08:00",
    ]
    assert [r["at"] for r in today_rows if r["match"] == "game/351"] == [
        "2026-12-12T15:00:00+08:00",
        "2026-12-12T15:01:00+08:00",
    ]

    # 不帶 --max-minutes 時套用預設 330 分鐘上限（09:40 啟動 -> 15:10 截止）
    out_def_max = tmp_path / "out_default_max"
    clock_def_max = FakeClock(datetime(2026, 12, 12, 9, 40, 0, tzinfo=TAIPEI))
    fetch_def_max, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/wgame/293": [
                make_page([10], [8], badge="進行中"),
                make_page([25, 25, 25], [20, 20, 20], badge="已完賽"),
            ],
            "https://tvl.ctvba.org.tw/game/351": [UNPLAYED_HTML],
        }
    )
    assert (
        main(
            ["run", "--out", str(out_def_max), "--date", "2026-12-12"],
            now=clock_def_max.now,
            sleep=clock_def_max.sleep,
            fetch=fetch_def_max,
        )
        == 0
    )
    g_rows = [r for r in _read_samples(out_def_max) if r["match"] == "game/351"]
    assert len(g_rows) == 10 and g_rows[-1]["at"] == "2026-12-12T15:09:00+08:00"

    # 明確帶 --max-minutes 2 時有傳進 run_sampling（15:00 啟動 -> 15:02 截止，10 秒間隔共 12 筆）
    out_custom_max = tmp_path / "out_custom_max"
    clock_custom = FakeClock(datetime(2026, 12, 12, 15, 0, 0, tzinfo=TAIPEI))
    fetch_custom, _ = make_fetch({"https://tvl.ctvba.org.tw/game/351": [UNPLAYED_HTML]})
    assert (
        main(
            ["run", "--out", str(out_custom_max), "--date", "2026-12-12", "--only", "game/351", "--max-minutes", "2"],
            now=clock_custom.now,
            sleep=clock_custom.sleep,
            fetch=fetch_custom,
        )
        == 0
    )
    custom_rows = _read_samples(out_custom_max)
    assert len(custom_rows) == 12 and custom_rows[-1]["at"] == "2026-12-12T15:01:50+08:00"


def test_summary_golden_set_finish_to_badge(tmp_path):
    # 黃金決勝局 15:13 的取樣紀錄，摘要算得出最後一分到徽章變成打完的秒數
    records = [
        _sample_row("2026-12-12T17:00:00+08:00", "game/352", ["14", "", "", "", ""], ["13", "", "", "", ""], badge="進行中", golden=True),
        _sample_row("2026-12-12T17:00:10+08:00", "game/352", ["15", "", "", "", ""], ["13", "", "", "", ""], badge="進行中", golden=True),
        _sample_row("2026-12-12T17:00:35+08:00", "game/352", ["15", "", "", "", ""], ["13", "", "", "", ""], badge="已完賽", golden=True),
    ]
    summaries = summarize_samples(records)
    assert len(summaries) == 1
    assert summaries[0].finish_to_badge_seconds == 25.0

    # 取樣寫出的紀錄依序帶 golden=None（暫時性錯誤）／False（一般局）／True（黃金決勝局）
    start = datetime(2026, 12, 12, 17, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/352": [
                requests.Timeout("timed out"),
                make_page([14], [13], badge="進行中", golden=True),
                make_page([15], [13], badge="已完賽", golden=True),
            ],
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([25, 25, 20], [20, 20, 15], badge="進行中", golden=False),
                make_page([25, 25, 25], [20, 20, 20], badge="已完賽", golden=False),
            ],
        }
    )
    code = run_sampling(
        [
            MatchSpec("game/352", start, FAST_INTERVAL),
            MatchSpec("game/351", start + timedelta(seconds=5), DEFAULT_INTERVAL),
        ],
        tmp_path,
        max_minutes=5,
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
    )
    assert code == 0
    rows = _read_samples(tmp_path)
    assert [r["golden"] for r in rows] == [None, False, True, True, False]


def test_parse_match_page_edge_cases():
    assert parse_match_page(UNPLAYED_HTML).badge is None
    assert parse_match_page(UNPLAYED_HTML.replace("Game 301", "黃金之戰")).is_golden is False

    two_row_html = (
        '<html><body><table class="match_table">'
        "<tr><th>隊伍</th><th>1</th></tr>"
        "<tr><td>主隊</td><td>25</td></tr>"
        "</table></body></html>"
    )
    parsed = parse_match_page(two_row_html)
    summary = summarize_samples(
        [
            {
                "at": "2026-12-12T13:00:00+08:00",
                "match": "game/351",
                "status": 200,
                "error": None,
                "badge": parsed.badge,
                "cells": parsed.cells,
                "golden": parsed.is_golden,
                "saved": None,
            }
        ]
    )[0]
    assert summary.score_changes == 0








