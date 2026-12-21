import json
from datetime import datetime, timedelta
from pathlib import Path

import requests

from src.etl import score_recorder
from src.etl.match_page_sampler import TAIPEI, MatchSpec
from src.etl.score_recorder import (
    format_report,
    lags,
    main,
    read_scores,
    run_recording,
)
from tests.conftest import http_error, match_page_with_sets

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


def make_fetch(pages: dict[str, list[str | Exception]]):
    queues = {url: list(seq) for url, seq in pages.items()}
    calls: list[str] = []

    def fetch(url: str) -> str:
        calls.append(url)
        seq = queues[url]
        item = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(item, Exception):
            raise item
        return item

    return fetch, calls


def make_scores(responses: list[dict]):
    queue = list(responses)
    calls: list[int] = []

    def scores() -> dict:
        calls.append(len(calls) + 1)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return scores, calls


def _service_payload(
    matches: list[dict] | None = None,
    *,
    next_read_seconds: int = 15,
    error: str | None = None,
) -> dict:
    if error is not None:
        return {"error": error}
    return {"matches": matches or [], "next_read_seconds": next_read_seconds}


def _service_match(
    key: str,
    sets: list[list[int]],
    *,
    status: str = "live",
    fetched_at: str = "2026-12-19T13:00:00+08:00",
) -> dict:
    group = "women" if key.startswith("w") else "men"
    game_id = int(key.split("/")[1])
    return {
        "group": group,
        "game_id": game_id,
        "sets": sets,
        "status": status,
        "fetched_at": fetched_at,
    }


def _read_rows(out_dir: Path, date_str: str = "2026-12-19") -> list[dict]:
    path = out_dir / f"record-{date_str}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _lag_row(
    key: str,
    official_at: str,
    official_sets: list[list[int]],
    service_at: str,
    service_sets: list[list[int]] | None,
    *,
    fetched_at: str | None = None,
) -> dict:
    return {
        "match": key,
        "official_at": official_at,
        "official": {"badge": "進行中", "sets": official_sets, "finished": False},
        "service_at": service_at,
        "service_error": None,
        "service": (
            _service_match(key, service_sets, fetched_at=fetched_at or service_at)
            if service_sets is not None
            else None
        ),
        "next": 15,
    }


def test_lags_每十秒換比分且本站慢二十秒():
    base = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    rows = [
        _lag_row("game/351", (base + timedelta(seconds=0)).isoformat(), [[1, 0]], (base + timedelta(seconds=0)).isoformat(), [[0, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=10)).isoformat(), [[2, 0]], (base + timedelta(seconds=10)).isoformat(), [[0, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=20)).isoformat(), [[3, 0]], (base + timedelta(seconds=20)).isoformat(), [[1, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=30)).isoformat(), [[4, 0]], (base + timedelta(seconds=30)).isoformat(), [[2, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=40)).isoformat(), [[4, 0]], (base + timedelta(seconds=40)).isoformat(), [[3, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=50)).isoformat(), [[4, 0]], (base + timedelta(seconds=50)).isoformat(), [[4, 0]]),
    ]
    result = lags(rows)
    assert [(sets, lag) for _, sets, lag, _ in result] == [
        ("[[2, 0]]", 20),
        ("[[3, 0]]", 20),
        ("[[4, 0]]", 20),
    ]


def test_lags_同段本站始終沒出現回傳None():
    base = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    rows = [
        _lag_row("game/351", base.isoformat(), [[1, 0]], base.isoformat(), [[1, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=10)).isoformat(), [[2, 0]], (base + timedelta(seconds=10)).isoformat(), [[1, 0]]),
    ]
    result = lags(rows)
    assert result == [((base + timedelta(seconds=10)).isoformat(), "[[2, 0]]", None, None)]


def test_lags_相隔九十秒以上算不同段():
    b1 = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    b2 = b1 + timedelta(seconds=100)
    rows = [
        _lag_row("game/351", b1.isoformat(), [[1, 0]], b1.isoformat(), [[1, 0]]),
        _lag_row("game/351", (b1 + timedelta(seconds=10)).isoformat(), [[2, 0]], (b1 + timedelta(seconds=10)).isoformat(), [[1, 0]]),
        # 與上一筆相隔 90 秒（90 >= 90，不滿足 < 90）進入第二段；第二段第一筆出現 [[2, 0]] 不算同段
        _lag_row("game/351", b2.isoformat(), [[10, 8]], b2.isoformat(), [[2, 0]]),
        _lag_row("game/351", (b2 + timedelta(seconds=10)).isoformat(), [[11, 8]], (b2 + timedelta(seconds=10)).isoformat(), [[10, 8]]),
        _lag_row("game/351", (b2 + timedelta(seconds=20)).isoformat(), [[11, 8]], (b2 + timedelta(seconds=20)).isoformat(), [[11, 8]]),
    ]
    result = lags(rows)
    assert result == [
        ((b1 + timedelta(seconds=10)).isoformat(), "[[2, 0]]", None, None),
        ((b2 + timedelta(seconds=10)).isoformat(), "[[11, 8]]", 10, (b2 + timedelta(seconds=20)).isoformat()),
    ]


def test_未到表定開賽時間不請求官網(tmp_path):
    clock = FakeClock(datetime(2026, 12, 19, 12, 0, 0, tzinfo=TAIPEI))
    fetch, fetch_calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": [UNPLAYED_HTML]})
    scores, _ = make_scores([_service_payload()])
    match = MatchSpec("game/351", datetime(2026, 12, 19, 15, 0, 0, tzinfo=TAIPEI))
    until = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    assert fetch_calls == []


def test_每段兩分鐘十二次請求且對齊二十分鐘(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    # 13:00 段打 12 次，接著睡到 13:20:00 再讀第 13 次（已打完）結束
    pages = [make_page([10], [8], badge="進行中")] * 12 + [make_page([25, 25, 25], [18, 18, 18], badge="已完賽")]
    fetch, fetch_calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": pages})
    scores, _ = make_scores(
        [_service_payload([_service_match("game/351", [[10, 8]], status="live")])] * 13
        + [_service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 18]], status="finished")])]
    )
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 14, 0, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    assert len(fetch_calls) == 13
    rows = _read_rows(tmp_path)
    burst1_times = [r["official_at"] for r in rows[:12]]
    assert burst1_times[0] == "2026-12-19T13:00:00+08:00"
    assert burst1_times[-1] == "2026-12-19T13:01:50+08:00"
    assert rows[12]["official_at"] == "2026-12-19T13:20:00+08:00"


def test_沒指定取頁函式時走不隔開不重試的那一支(tmp_path, monkeypatch):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": [make_page([25, 25, 25], [18, 18, 18], badge="已完賽")]})
    monkeypatch.setattr(score_recorder.official_site, "fetch_html_unpaced", fetch)
    scores, _ = make_scores([_service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 18]], status="finished")])])
    until = datetime(2026, 12, 19, 14, 0, 0, tzinfo=TAIPEI)

    code = run_recording([MatchSpec("game/351", start)], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, scores=scores)

    assert code == 0
    assert fetch_calls


def test_官網比分表空白時同段只讀一次下段再試(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                UNPLAYED_HTML,
                make_page([25, 25, 25], [15, 15, 15], badge="已完賽"),
            ]
        }
    )
    scores, _ = make_scores(
        [
            _service_payload(),  # 啟動檢查
            _service_payload(),  # 第一段
            _service_payload([_service_match("game/351", [[25, 15], [25, 15], [25, 15]], status="finished")]),
        ]
    )
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 13, 30, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    assert len(fetch_calls) == 2
    rows = _read_rows(tmp_path)
    assert rows[0]["official_at"] == "2026-12-19T13:00:00+08:00"
    assert rows[1]["official_at"] == "2026-12-19T13:20:00+08:00"


def test_官網與比分服務皆打完時結束記錄(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([25, 25, 20], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
            ]
        }
    )
    scores, _ = make_scores(
        [
            _service_payload(),
            _service_payload([_service_match("game/351", [[25, 18], [25, 18], [20, 15]], status="live")]),
            _service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 15]], status="finished")]),
        ]
    )
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    assert len(fetch_calls) == 2


def test_官網打完但比分服務未完賽需等超過十分鐘(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    pages = [make_page([25, 25, 20], [18, 18, 15], badge="進行中")] + [
        make_page([25, 25, 25], [18, 18, 15], badge="已完賽")
    ] * 20
    fetch, fetch_calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": pages})
    scores, _ = make_scores([_service_payload([_service_match("game/351", [[25, 18], [25, 18], [20, 15]], status="live")])])
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 14, 0, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    # 第一段（13:00:00..13:01:50）12 筆全未超過 10 分鐘；13:20:00 超過 10 分鐘才結束（共 13 次）
    assert len(fetch_calls) == 13
    assert _read_rows(tmp_path)[-1]["official_at"] == "2026-12-19T13:20:00+08:00"


def test_第一次看到就打完只請求官網一次(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch(
        {"https://tvl.ctvba.org.tw/game/351": [make_page([25, 25, 25], [18, 18, 15], badge="已完賽")]}
    )
    # 即使比分服務還是 live，第一次看到打完就應直接結束，不等 10 分鐘
    scores, _ = make_scores([_service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 15]], status="live")])])
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    assert len(fetch_calls) == 1


def test_官網回403立即回一寫入紀錄並停止(tmp_path, capsys):
    for status in (403, 429):
        sub_dir = tmp_path / f"case_{status}"
        start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
        clock = FakeClock(start)
        fetch, fetch_calls = make_fetch(
            {
                "https://tvl.ctvba.org.tw/wgame/293": [http_error(status, "https://tvl.ctvba.org.tw/wgame/293")],
                "https://tvl.ctvba.org.tw/game/351": [make_page([10], [8], badge="進行中")],
            }
        )
        scores, score_calls = make_scores([_service_payload()])
        matches = [MatchSpec("wgame/293", start), MatchSpec("game/351", start)]
        until = datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI)

        code = run_recording(matches, sub_dir, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
        assert code == 1
        assert fetch_calls == ["https://tvl.ctvba.org.tw/wgame/293"]
        assert len(score_calls) == 2  # 啟動一次 + 第一輪一次
        rows = _read_rows(sub_dir)
        assert len(rows) == 1 and rows[0]["official"] == {"error": str(status)}
        assert f"官網回 {status}，停止取樣；先看每日更新有沒有受影響" in capsys.readouterr().err


def test_到達時間上限即停止回零(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": [make_page([10], [8], badge="進行中")]})
    scores, _ = make_scores([_service_payload()])
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI)

    code = run_recording(
        [match], tmp_path, "2026-12-19", until, max_minutes=5, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores
    )
    assert code == 0
    assert len(fetch_calls) == 12
    assert clock.now() == start + timedelta(minutes=5)


def test_超過until即停止回零(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch({"https://tvl.ctvba.org.tw/game/351": [make_page([10], [8], badge="進行中")]})
    scores, _ = make_scores([_service_payload()])
    match = MatchSpec("game/351", start)
    until = datetime(2026, 12, 19, 13, 1, 0, tzinfo=TAIPEI)

    code = run_recording([match], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)
    assert code == 0
    assert len(fetch_calls) == 6
    assert clock.now() == until


def test_比分服務非200含1102回錯誤並繼續取樣(tmp_path):
    class FakeResponse:
        status_code = 503
        text = "Cloudflare error 1102 exceeded"

        def json(self) -> dict:
            raise ValueError("not json")

    got = read_scores(get=lambda *a, **kw: FakeResponse())
    assert got == {"error": "503 錯誤 1102"}

    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, _ = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                make_page([10], [8], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 18], badge="已完賽"),
            ]
        }
    )
    scores, _ = make_scores(
        [
            _service_payload(),
            got,
            _service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 18]], status="finished")]),
        ]
    )
    code = run_recording(
        [MatchSpec("game/351", start)],
        tmp_path,
        "2026-12-19",
        datetime(2026, 12, 19, 14, 0, 0, tzinfo=TAIPEI),
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
        scores=scores,
    )
    assert code == 0
    rows = _read_rows(tmp_path)
    assert rows[0]["service_error"] == "503 錯誤 1102"
    assert rows[1]["service_error"] is None


def test_啟動印出比分服務狀態且無賽事回零(tmp_path, capsys):
    clock = FakeClock(datetime(2026, 12, 19, 12, 0, 0, tzinfo=TAIPEI))
    fetch, fetch_calls = make_fetch({})
    scores, _ = make_scores([_service_payload(matches=[], next_read_seconds=15)])

    code = run_recording(
        [],
        tmp_path,
        "2026-12-19",
        datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI),
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
        scores=scores,
    )
    assert code == 0
    assert fetch_calls == []
    assert not (tmp_path / "record-2026-12-19.jsonl").exists()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "比分服務：next_read_seconds=15，賽事 0 場"
    assert out[1] == "賽事：（無）"

    # 讀不到時印 比分服務讀不到：<error>
    err_scores, _ = make_scores([_service_payload(error="Timeout")])
    code_err = run_recording(
        [],
        tmp_path / "err",
        "2026-12-19",
        datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI),
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
        scores=err_scores,
    )
    assert code_err == 0
    assert capsys.readouterr().out.splitlines()[0] == "比分服務讀不到：Timeout"


def test_命令列參數驗證失敗回一且不發請求(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(score_recorder, "load_matches_for_date", lambda _d: (_ for _ in ()).throw(AssertionError("不應查詢 DB")))
    fetch_calls: list[str] = []
    score_calls: list[int] = []

    def no_fetch(url: str) -> str:
        fetch_calls.append(url)
        return ""

    def no_scores() -> dict:
        score_calls.append(1)
        return {}

    invalid_argvs = [
        ["run", "--out", str(tmp_path), "--date", "2026/12/19"],
        ["run", "--out", str(tmp_path), "--date", "2026-02-30"],
        ["run", "--out", str(tmp_path), "--date", "2026-12-19", "--until", "25:00"],
        ["run", "--out", str(tmp_path), "--date", "2026-12-19", "--max-minutes", "0"],
        ["run", "--out", str(tmp_path), "--date", "2026-12-19", "--max-minutes", "-5"],
        ["report", "--out", str(tmp_path), "--date", "bad-date"],
    ]
    for argv in invalid_argvs:
        code = main(
            argv,
            now=lambda: datetime(2026, 12, 19, 12, 0, 0, tzinfo=TAIPEI),
            fetch=no_fetch,
            scores=no_scores,
        )
        assert code == 1
        assert capsys.readouterr().err.strip()
    assert fetch_calls == []
    assert score_calls == []


def test_報表輸出標題表格與無紀錄訊息(tmp_path, capsys):
    assert main(["report", "--out", str(tmp_path), "--date", "2026-12-19"]) == 0
    assert capsys.readouterr().out.strip() == "沒有紀錄"

    base = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    rows = [
        _lag_row("game/351", base.isoformat(), [[1, 0]], base.isoformat(), [[1, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=10)).isoformat(), [[2, 0]], (base + timedelta(seconds=10)).isoformat(), [[1, 0]]),
        _lag_row("game/351", (base + timedelta(seconds=20)).isoformat(), [[2, 0]], (base + timedelta(seconds=20)).isoformat(), [[2, 0]]),
    ]
    jsonl_path = tmp_path / "record-2026-12-19.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    assert main(["report", "--out", str(tmp_path), "--date", "2026-12-19"]) == 0
    out = capsys.readouterr().out
    assert "### game/351" in out
    assert "| 官網首次出現 | 官網比分 | 本站落後（秒） | 本站取得時間 |" in out
    assert "| 13:00:10 | [[2, 0]] | 10 | 13:00:20 |" in out
    assert format_report(rows).strip() == out.strip()


def test_jsonl列欄位恰好為指定七個(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, _ = make_fetch(
        {"https://tvl.ctvba.org.tw/game/351": [make_page([25, 25, 25], [18, 18, 15], badge="已完賽")]}
    )
    scores, _ = make_scores([_service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 15]], status="finished")])])
    code = run_recording(
        [MatchSpec("game/351", start)],
        tmp_path,
        "2026-12-19",
        datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI),
        now=clock.now,
        sleep=clock.sleep,
        fetch=fetch,
        scores=scores,
    )
    assert code == 0
    rows = _read_rows(tmp_path)
    assert len(rows) == 1
    assert set(rows[0].keys()) == {"match", "official_at", "official", "service_at", "service_error", "service", "next"}


def test_lags_落後秒數用讀到比分服務的時刻算():
    base = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)

    def at(seconds: int) -> str:
        return (base + timedelta(seconds=seconds)).isoformat()

    rows = [
        _lag_row("game/351", at(0), [[1, 0]], at(-3), [[1, 0]]),
        _lag_row("game/351", at(10), [[2, 0]], at(7), [[1, 0]]),
        _lag_row("game/351", at(20), [[2, 0]], at(17), [[2, 0]]),
    ]

    assert [lag for _, _, lag, _ in lags(rows)] == [7]


def test_報表的中位數與最長取自各比分的落後秒數():
    base = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    official = [1, 2, 3, 4, 4, 4, 4]
    service = [1, 2, 2, 3, 3, 3, 4]
    rows = [
        _lag_row(
            "game/351",
            (base + timedelta(seconds=10 * i)).isoformat(),
            [[home, 0]],
            (base + timedelta(seconds=10 * i)).isoformat(),
            [[service[i], 0]],
        )
        for i, home in enumerate(official)
    ]

    assert [lag for _, _, lag, _ in lags(rows)] == [0, 10, 30]
    assert "落後官網：中位數 10 秒、最長 30 秒（3 個比分" in format_report(rows)


def test_結束記錄的賽事下一段也不再讀_另一場照常對到比分服務的女子組(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    men, women = "https://tvl.ctvba.org.tw/game/351", "https://tvl.ctvba.org.tw/wgame/295"
    fetch, fetch_calls = make_fetch(
        {
            men: [
                make_page([25, 25, 20], [18, 18, 15], badge="進行中"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
            ],
            women: [make_page([25, 20], [18, 15], badge="進行中")],
        }
    )
    women_score = _service_match("wgame/295", [[25, 18], [20, 15]])
    scores, _ = make_scores(
        [
            _service_payload(),
            _service_payload([_service_match("game/351", [[25, 18], [25, 18], [20, 15]]), women_score]),
            _service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 15]], status="finished"), women_score]),
        ]
    )
    matches = [MatchSpec("game/351", start), MatchSpec("wgame/295", start)]
    until = datetime(2026, 12, 19, 13, 22, 0, tzinfo=TAIPEI)

    code = run_recording(matches, tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores)

    assert code == 0
    assert fetch_calls.count(men) == 2
    assert fetch_calls.count(women) == 24
    women_rows = [r for r in _read_rows(tmp_path) if r["match"] == "wgame/295"]
    assert all(r["service"] == women_score and r["next"] == 15 for r in women_rows)


def test_官網逾時的那一場這一段不再讀_下一段第一次讀到就打完直接結束(tmp_path):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    fetch, fetch_calls = make_fetch(
        {
            "https://tvl.ctvba.org.tw/game/351": [
                requests.Timeout("逾時"),
                make_page([25, 25, 25], [18, 18, 15], badge="已完賽"),
            ]
        }
    )
    scores, _ = make_scores([_service_payload([_service_match("game/351", [[25, 18], [25, 18], [25, 15]])])])
    until = datetime(2026, 12, 19, 21, 40, 0, tzinfo=TAIPEI)

    code = run_recording(
        [MatchSpec("game/351", start)], tmp_path, "2026-12-19", until, now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores
    )

    assert code == 0
    assert len(fetch_calls) == 2
    rows = _read_rows(tmp_path)
    assert rows[0]["official"] == {"error": "Timeout"}
    assert rows[1]["official_at"] == "2026-12-19T13:20:00+08:00"


def test_main_run_沒給日期用台北今天_賽事與結束時間傳到取樣(tmp_path, monkeypatch):
    start = datetime(2026, 12, 19, 13, 0, 0, tzinfo=TAIPEI)
    clock = FakeClock(start)
    asked: list[str] = []

    def load(target_date: str) -> list[MatchSpec]:
        asked.append(target_date)
        return [MatchSpec("game/351", start)]

    monkeypatch.setattr(score_recorder, "load_matches_for_date", load)
    fetch, fetch_calls = make_fetch(
        {"https://tvl.ctvba.org.tw/game/351": [make_page([25, 20], [18, 15], badge="進行中")]}
    )
    scores, _ = make_scores([_service_payload()])

    code = main(
        ["run", "--out", str(tmp_path / "out"), "--until", "13:01", "--max-minutes", "30"],
        now=clock.now, sleep=clock.sleep, fetch=fetch, scores=scores,
    )

    assert code == 0
    assert asked == ["2026-12-19"]
    assert len(fetch_calls) == 6
    assert len(_read_rows(tmp_path / "out")) == 6
