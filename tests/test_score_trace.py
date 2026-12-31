import json
import subprocess
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests

from src.etl import match_page_sampler, score_trace
from src.etl.score_trace import (
    MatchState,
    Reading,
    compare_with_db,
    decide,
    main,
    publish,
    run_recording,
    should_relay,
    summarize_records,
)
from src.etl.match_page_sampler import MatchSpec
from src.utils.db_config import get_connection
from src.utils.match_status import SET_COLS
from tests.conftest import FakeClock, connect_seeded, http_error, match_page_with_sets

TAIPEI = timezone(timedelta(hours=8))
DATE = "2027-01-02"
START = datetime(2027, 1, 2, 14, 0, 0, tzinfo=TAIPEI)
URL = "https://tvl.ctvba.org.tw/game/351"
MATCH = MatchSpec("game/351", START)
DONE = match_page_with_sets([25, 25, 25], [18, 18, 18])


def make_fetch(pages: dict[str, list[str | Exception]], clock: FakeClock):
    queues = {url: list(seq) for url, seq in pages.items()}
    calls: list[tuple[str, str]] = []

    def fetch(url: str) -> str:
        calls.append((f"{clock.now():%H:%M:%S}", url))
        seq = queues[url]
        item = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(item, Exception):
            raise item
        return item

    return fetch, calls


def recording_publish(published: list[str]):
    def send(message: str) -> bool:
        published.append(message)
        return True

    return send


def read_records(out_dir, name="game_351.jsonl") -> list[dict]:
    return [json.loads(line) for line in (out_dir / DATE / name).read_text(encoding="utf-8").splitlines()]


def record(tmp_path, pages, *, matches=(MATCH,), start=START, max_minutes=30):
    clock = FakeClock(start)
    fetch, calls = make_fetch(pages, clock)
    published: list[str] = []
    states, _ = run_recording(
        list(matches), tmp_path, DATE, max_minutes=max_minutes,
        now=clock.now, sleep=clock.sleep, fetch=fetch, publish=recording_publish(published),
    )
    return states, calls, published


def test_unchanged_score_is_written_once_and_a_change_adds_one_record(tmp_path):
    first = match_page_with_sets([12], [10])
    _, calls, _ = record(tmp_path, {URL: [first, first, DONE]})

    rows = read_records(tmp_path)
    assert rows[0] == {
        "at": "2027-01-02T14:00:00+08:00", "match": "game/351", "game_id": 351, "golden": False,
        "kind": "score", "set": 1, "home": 12, "away": 10,
        "sets": [[12, 10], [None, None], [None, None], [None, None], [None, None]],
    }
    assert [(r["at"][11:19], r["set"], r["home"], r["away"]) for r in rows] == [
        ("14:00:00", 1, 12, 10), ("14:00:30", 3, 25, 18),
    ]
    assert [at for at, _ in calls] == ["14:00:00", "14:00:15", "14:00:30"]


def test_failures_are_recorded_and_the_match_pauses_60_seconds(tmp_path):
    first = match_page_with_sets([12], [10])
    no_table = "<html><body>封鎖</body></html>"
    short_table = '<table class="match_table"><tr><th>x</th></tr></table>'
    pages = [
        first, http_error(403), http_error(429), no_table,
        requests.ConnectionError("斷線"), http_error(502), short_table, first, DONE,
    ]
    _, calls, _ = record(tmp_path, {URL: pages})

    rows = read_records(tmp_path)
    assert [(r["at"][11:19], r["kind"], r.get("status")) for r in rows] == [
        ("14:00:00", "score", None),
        ("14:00:15", "blocked", 403),
        ("14:01:15", "blocked", 429),
        ("14:02:15", "blocked", 200),
        ("14:03:15", "error", None),
        ("14:04:15", "error", 502),
        ("14:05:15", "error", 200),
        ("14:06:30", "score", None),
    ]
    assert rows[1] == {
        "at": "2027-01-02T14:00:15+08:00", "match": "game/351", "game_id": 351, "golden": False,
        "kind": "blocked", "status": 403,
    }
    assert rows[4]["error"] == "ConnectionError: 斷線"
    assert [at for at, _ in calls][-3:] == ["14:05:15", "14:06:15", "14:06:30"]


def test_ten_consecutive_failures_abandon_only_that_match(tmp_path, capsys):
    other_url = "https://tvl.ctvba.org.tw/wgame/293"
    live = match_page_with_sets([1], [0])
    pages = {URL: [http_error(429)], other_url: [live]}
    states, calls, _ = record(tmp_path, pages, matches=(MATCH, MatchSpec("wgame/293", START)), max_minutes=15)

    assert len([at for at, url in calls if url == URL]) == 10
    assert len(read_records(tmp_path)) == 10
    assert states["game/351"].abandoned
    assert not states["wgame/293"].abandoned
    assert [at for at, url in calls if url == other_url][-1] == "14:14:45"
    assert "停錄 game/351：連續 10 次" in capsys.readouterr().out


def test_golden_set_ends_at_15(tmp_path):
    pages = [match_page_with_sets([14], [13], golden=True), match_page_with_sets([15], [13], golden=True)]
    states, calls, published = record(tmp_path, {URL: pages})

    rows = read_records(tmp_path)
    assert [(r["golden"], r["home"], r["away"]) for r in rows] == [(True, 14, 13), (True, 15, 13)]
    assert len(calls) == 2
    assert states["game/351"].finished


def test_publishes_after_each_finished_match_and_once_more_for_leftovers(tmp_path):
    other_url = "https://tvl.ctvba.org.tw/wgame/293"
    pages = {URL: [DONE], other_url: [match_page_with_sets([1], [0])]}
    _, _, published = record(tmp_path, pages, matches=(MATCH, MatchSpec("wgame/293", START)), max_minutes=1)

    assert published == ["score-trace: 2027-01-02 game/351", "score-trace: 2027-01-02"]


def test_leftovers_are_published_even_when_the_run_crashes(tmp_path):
    pages = {URL: [match_page_with_sets([1], [0]), RuntimeError("壞了")]}
    clock = FakeClock(START)
    fetch, _ = make_fetch(pages, clock)
    published: list[str] = []

    with pytest.raises(RuntimeError):
        run_recording([MATCH], tmp_path, DATE, max_minutes=30, now=clock.now, sleep=clock.sleep,
                      fetch=fetch, publish=recording_publish(published))

    assert published == ["score-trace: 2027-01-02"]


def test_stops_at_the_earlier_of_max_minutes_and_midnight(tmp_path):
    live = match_page_with_sets([1], [0])
    _, calls, _ = record(tmp_path / "a", {URL: [live]}, max_minutes=1)
    assert [at for at, _ in calls] == ["14:00:00", "14:00:15", "14:00:30", "14:00:45"]

    late = datetime(2027, 1, 2, 23, 59, 30, tzinfo=TAIPEI)
    _, calls, _ = record(tmp_path / "b", {URL: [live]}, start=late, max_minutes=320)
    assert [at for at, _ in calls] == ["23:59:30", "23:59:45"]


def test_match_is_not_read_before_its_start_time(tmp_path):
    early = datetime(2027, 1, 2, 13, 50, 0, tzinfo=TAIPEI)
    _, calls, _ = record(tmp_path, {URL: [DONE]}, start=early)

    assert [at for at, _ in calls] == ["14:00:00"]


def test_resumes_from_existing_files_without_rewriting_or_reading_finished_matches(tmp_path):
    other = MatchSpec("wgame/293", START)
    other_url = "https://tvl.ctvba.org.tw/wgame/293"
    live = match_page_with_sets([12], [10])
    record(tmp_path, {URL: [live], other_url: [DONE]}, matches=(MATCH, other), max_minutes=1)
    with (tmp_path / DATE / "game_351.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"kind": "blocked", "golden": false, "status": 429}\n')

    _, calls, published = record(tmp_path, {URL: [live]}, matches=(MATCH, other), max_minutes=1)

    assert {url for _, url in calls} == {URL}
    assert len(read_records(tmp_path)) == 2
    assert len(read_records(tmp_path, "wgame_293.jsonl")) == 1
    assert published == []


def test_failure_after_resume_keeps_the_last_golden_value(tmp_path):
    record(tmp_path, {URL: [match_page_with_sets([3], [2], golden=True)]}, max_minutes=1)

    record(tmp_path, {URL: [http_error(403)]}, max_minutes=1)

    assert read_records(tmp_path)[-1]["golden"] is True


@pytest.mark.parametrize(
    ("states", "clock", "expected"),
    [
        ([MatchState("game/351")], START, True),
        ([], START, False),
        ([MatchState("game/351", finished=True)], START, False),
        ([MatchState("game/351", failures=10), MatchState("wgame/293", finished=True)], START, False),
        ([MatchState("game/351")], datetime(2027, 1, 3, 0, 0, tzinfo=TAIPEI), False),
    ],
)
def test_should_relay_only_while_matches_remain_before_midnight(states, clock, expected):
    assert should_relay({s.match: s for s in states}, DATE, clock) is expected


def git(cwd, *args) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def clone(tmp_path):
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True, capture_output=True)
    return origin, work


def test_publish_commits_and_pushes_as_the_bot(clone):
    origin, work = clone
    (work / "a.jsonl").write_text("{}\n", encoding="utf-8")

    publish(work, "score-trace: 2027-01-02 game/351")

    assert git(origin, "log", "--all", "--format=%s|%an|%ae") == (
        "score-trace: 2027-01-02 game/351|github-actions[bot]|41898282+github-actions[bot]@users.noreply.github.com"
    )


def test_publish_without_changes_does_not_commit(clone):
    origin, work = clone
    (work / "a.jsonl").write_text("{}\n", encoding="utf-8")
    publish(work, "first")

    publish(work, "second")

    assert git(work, "log", "--format=%s") == "first"


def test_publish_keeps_the_commit_and_does_not_raise_when_push_fails(clone, capsys):
    origin, work = clone
    git(work, "remote", "set-url", "origin", str(origin.parent / "missing.git"))
    (work / "a.jsonl").write_text("{}\n", encoding="utf-8")

    publish(work, "first", sleep=lambda seconds: None)

    assert git(work, "log", "--format=%s") == "first"
    assert "push 失敗" in capsys.readouterr().out


def test_default_publish_and_fetch_commit_records_to_the_out_repo(clone, monkeypatch):
    origin, work = clone
    clock = FakeClock(START)
    fetch, calls = make_fetch({URL: [DONE]}, clock)
    monkeypatch.setattr(score_trace.official_site, "fetch_html_unpaced", fetch)

    run_recording([MATCH], work, DATE, max_minutes=5, now=clock.now, sleep=clock.sleep)

    assert calls
    assert git(origin, "log", "--all", "--format=%s") == "score-trace: 2027-01-02 game/351"


def score_row(*sets, kind="score"):
    cells = [list(s) for s in sets] + [[None, None]] * (5 - len(sets))
    return {"kind": kind, "match": "game/351", "golden": False, "sets": cells}


def test_summary_counts_jumps_rollbacks_and_failures():
    records = [
        score_row((10, 8)),
        score_row((11, 8)),
        {"kind": "error", "status": None},
        score_row((12, 9)),
        {"kind": "blocked", "status": 429},
        score_row((11, 9)),
        score_row((25, 9), (0, 0)),
        {"kind": "blocked", "status": 403},
    ]

    stats = summarize_records(records)

    assert (stats.score_count, stats.jumps, stats.rollbacks, stats.errors, stats.blocked) == (5, 2, 1, 1, 2)
    assert stats.finished is False
    assert stats.last_sets == [[25, 9], [0, 0], [None, None], [None, None], [None, None]]


@pytest.mark.parametrize(
    ("db_scores", "expected"),
    [
        ([25, 25, 25, None, None, 18, 18, 18, None, None], "相同"),
        ([25, 25, 25, 0, 0, 18, 18, 18, 0, 0], "相同"),
        ([25, 25, 25, None, None, 18, 18, 19, None, None], "不同"),
        ([25, 25, None, None, None, 18, 18, None, None, None], "不同"),
        ([None] * 10, "資料庫還沒有比分"),
        (None, "資料庫還沒有比分"),
    ],
)
def test_compare_with_db(db_scores, expected):
    last_sets = [[25, 18], [25, 18], [25, 18], [0, 0], [None, None]]

    assert compare_with_db(last_sets, db_scores) == expected


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "tvl.db"
    conn = connect_seeded(path)
    monkeypatch.setattr(match_page_sampler, "get_connection", lambda: get_connection(db_path=path))
    yield conn
    conn.close()


TEAMS = {"M": ["屏東台電", "雲林美津濃"], "F": ["高雄台電", "臺北鯨華"]}


def add_match(conn, game_id, gender, start_time="14:00", scores=(None,) * 10):
    columns = ["game_id", "gender", "cup_id", "match_date", "start_time", "home_team", "away_team", *SET_COLS]
    values = [game_id, gender, 22, DATE, start_time, *TEAMS[gender], *scores]
    conn.execute(
        f"INSERT INTO matches ({', '.join(columns)}) VALUES ({', '.join('?' * len(values))})", values
    )
    conn.commit()


def run_main(args, *, start=START, pages=None):
    clock = FakeClock(start)
    fetch, calls = make_fetch(pages or {URL: [DONE]}, clock)
    published: list[str] = []
    code = main(args, now=clock.now, sleep=clock.sleep, fetch=fetch, publish=recording_publish(published))
    return code, calls, published


@pytest.mark.parametrize(("max_minutes", "relay", "page"), [
    ("30", "false", DONE),
    ("1", "true", match_page_with_sets([1], [0])),
])
def test_run_writes_relay_and_date_to_github_output(tmp_path, db, monkeypatch, max_minutes, relay, page):
    add_match(db, 351, "M")
    output = tmp_path / "gh_output"
    output.write_text("before=1\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    code, _, published = run_main(
        ["run", "--out", str(tmp_path / "out"), "--max-minutes", max_minutes], pages={URL: [page]}
    )

    assert code == 0
    assert published
    assert output.read_text(encoding="utf-8") == f"before=1\nrelay={relay}\ndate=2027-01-02\n"


def test_dry_run_never_publishes_or_relays(tmp_path, db, monkeypatch):
    add_match(db, 351, "M")
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    code, calls, published = run_main(
        ["run", "--out", str(tmp_path / "out"), "--max-minutes", "1", "--dry-run"],
        pages={URL: [match_page_with_sets([1], [0])]},
    )

    assert code == 0
    assert calls
    assert published == []
    assert output.read_text(encoding="utf-8") == "relay=false\ndate=2027-01-02\n"


def test_run_on_a_day_without_matches(tmp_path, db, monkeypatch, capsys):
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    code, calls, published = run_main(
        ["run", "--out", str(tmp_path / "out"), "--date", "2027-01-09"], start=datetime(2027, 1, 9, 9, 0, tzinfo=TAIPEI)
    )

    assert (code, calls, published) == (0, [], [])
    assert capsys.readouterr().out == "2027-01-09 沒有賽事\n"
    assert output.read_text(encoding="utf-8") == "relay=false\ndate=2027-01-09\n"


@pytest.mark.parametrize("command", ["run", "summary"])
def test_bad_date_returns_2(tmp_path, command):
    assert main([command, "--out", str(tmp_path), "--date", "1/2"]) == 2


def test_summary_command_reports_each_match_against_the_db(tmp_path, db, capsys):
    add_match(db, 351, "M", scores=(25, 25, 25, None, None, 18, 18, 18, None, None))
    add_match(db, 293, "F")
    out = tmp_path / "out"
    pages = {URL: [match_page_with_sets([12], [10]), http_error(403), DONE],
             "https://tvl.ctvba.org.tw/wgame/293": [match_page_with_sets([1], [0])]}
    run_main(["run", "--out", str(out), "--max-minutes", "3"], pages=pages)
    capsys.readouterr()

    assert main(["summary", "--out", str(out), "--date", DATE]) == 0

    assert capsys.readouterr().out == """# 比分紀錄統計 2027-01-02

## game/351
- 比分紀錄：2 筆
- 一次跳超過 1 分：1 次
- 比分倒退：0 次
- 讀取失敗：0 次
- 被擋：1 次
- 打完：是
- 最後一筆各局比分：25:18、25:18、25:18
- 與資料庫比對：相同

## wgame/293
- 比分紀錄：1 筆
- 一次跳超過 1 分：0 次
- 比分倒退：0 次
- 讀取失敗：0 次
- 被擋：0 次
- 打完：否
- 最後一筆各局比分：1:0
- 與資料庫比對：資料庫還沒有比分
"""


def test_summary_command_without_records(tmp_path, capsys):
    assert main(["summary", "--out", str(tmp_path), "--date", DATE]) == 0
    assert capsys.readouterr().out == "2027-01-02 沒有比分紀錄\n"


def test_waits_out_the_run_when_the_next_match_is_beyond_the_end(tmp_path):
    clock = FakeClock(datetime(2027, 1, 2, 10, 30, tzinfo=TAIPEI))
    fetch, calls = make_fetch({URL: [DONE]}, clock)
    evening = MatchSpec("game/351", datetime(2027, 1, 2, 18, 30, tzinfo=TAIPEI))

    states, _ = run_recording([evening], tmp_path, DATE, max_minutes=320, now=clock.now, sleep=clock.sleep,
                           fetch=fetch, publish=lambda message: True)

    assert calls == []
    assert clock.now() == datetime(2027, 1, 2, 15, 50, tzinfo=TAIPEI)
    assert should_relay(states, DATE, clock.now()) is True


def test_match_starting_before_the_end_is_read_from_its_start(tmp_path):
    later = MatchSpec("game/351", datetime(2027, 1, 2, 15, 0, tzinfo=TAIPEI))
    start = datetime(2027, 1, 2, 10, 30, tzinfo=TAIPEI)
    _, calls, _ = record(tmp_path, {URL: [DONE]}, matches=(later,), start=start, max_minutes=320)

    assert [at for at, _ in calls] == ["15:00:00"]


def test_publish_pushes_an_earlier_commit_even_without_new_changes(clone):
    origin, work = clone
    git(work, "remote", "set-url", "origin", str(origin.parent / "missing.git"))
    (work / "a.jsonl").write_text("{}\n", encoding="utf-8")

    assert publish(work, "first", sleep=lambda seconds: None) is False
    git(work, "remote", "set-url", "origin", str(origin))

    assert publish(work, "second", sleep=lambda seconds: None) is True
    assert git(origin, "log", "--all", "--format=%s") == "first"


def test_publish_on_a_branch_without_commits_does_nothing(clone):
    origin, work = clone

    assert publish(work, "empty") is True
    assert git(origin, "log", "--all", "--format=%s") == ""


def test_publish_retries_the_push_until_the_third_attempt(clone):
    origin, work = clone
    git(work, "remote", "set-url", "origin", str(origin.parent / "missing.git"))
    (work / "a.jsonl").write_text("{}\n", encoding="utf-8")
    waits: list[float] = []

    def repair_on_second_wait(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 2:
            git(work, "remote", "set-url", "origin", str(origin))

    assert publish(work, "first", sleep=repair_on_second_wait) is True
    assert waits == [5, 5]
    assert git(origin, "log", "--all", "--format=%s") == "first"


def test_publish_gives_up_on_a_push_that_hangs(clone, monkeypatch):
    origin, work = clone
    hook = origin / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nsleep 3\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    monkeypatch.setattr(score_trace, "PUSH_TIMEOUT_SECONDS", 0.3, raising=False)
    (work / "a.jsonl").write_text("{}\n", encoding="utf-8")
    started = time.monotonic()

    assert publish(work, "first", sleep=lambda seconds: None) is False

    assert time.monotonic() - started < 2.5


def test_failed_publish_of_a_finished_match_is_retried_at_the_end(tmp_path):
    clock = FakeClock(START)
    fetch, _ = make_fetch({URL: [DONE]}, clock)
    published: list[str] = []

    def failing_publish(message: str) -> bool:
        published.append(message)
        return False

    _, unpublished = run_recording([MATCH], tmp_path, DATE, max_minutes=5, now=clock.now, sleep=clock.sleep,
                                   fetch=fetch, publish=failing_publish)

    assert published == ["score-trace: 2027-01-02 game/351", "score-trace: 2027-01-02"]
    assert unpublished is True


def test_run_fails_when_records_are_still_unpublished(tmp_path, db, monkeypatch, capsys):
    add_match(db, 351, "M")
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    clock = FakeClock(START)
    fetch, _ = make_fetch({URL: [DONE]}, clock)

    code = main(["run", "--out", str(tmp_path / "out")], now=clock.now, sleep=clock.sleep,
                fetch=fetch, publish=lambda message: False)

    assert code == 1
    assert output.read_text(encoding="utf-8") == "relay=false\ndate=2027-01-02\n"
    assert "沒有推上去" in capsys.readouterr().err


def test_run_rejects_a_future_date_without_waiting(tmp_path, db, monkeypatch, capsys):
    add_match(db, 351, "M")
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    clock = FakeClock(datetime(2026, 12, 31, 10, 0, tzinfo=TAIPEI))
    fetch, calls = make_fetch({URL: [DONE]}, clock)

    code = main(["run", "--out", str(tmp_path / "out"), "--date", DATE], now=clock.now, sleep=clock.sleep,
                fetch=fetch, publish=lambda message: True)

    assert code == 2
    assert calls == []
    assert clock.now() == datetime(2026, 12, 31, 10, 0, tzinfo=TAIPEI)
    assert not output.exists()
    assert "還沒到" in capsys.readouterr().err


def test_run_for_a_past_date_records_nothing(tmp_path, db, monkeypatch, capsys):
    add_match(db, 351, "M")
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    code, calls, published = run_main(
        ["run", "--out", str(tmp_path / "out"), "--date", DATE], start=datetime(2027, 1, 3, 9, 0, tzinfo=TAIPEI)
    )

    assert (code, calls, published) == (0, [], [])
    assert output.read_text(encoding="utf-8") == "relay=false\ndate=2027-01-02\n"
    assert "已過那一天的午夜，不錄" in capsys.readouterr().out


@pytest.mark.parametrize(("before", "after", "jumps"), [
    ([(10, 8)], [(12, 8)], 1),
    ([(24, 20)], [(25, 20), (0, 1)], 1),
    ([(25, 20), (10, 10)], [(24, 20), (12, 10)], 1),
    ([(12, 10)], [(10, 12)], 0),
    ([(10, 8)], [(11, 8)], 0),
    ([(10, 10)], [(11, 11)], 1),
], ids=[
    "same_set_two_points", "missed_point_across_sets", "not_cancelled_by_correction", "swapped_is_not_a_jump",
    "one_point_is_not_a_jump", "one_point_each_side",
])
def test_jump_counts_points_added_set_by_set(before, after, jumps):
    assert summarize_records([score_row(*before), score_row(*after)]).jumps == jumps


AT = datetime(2027, 1, 2, 14, 0, 5, tzinfo=TAIPEI)


def reading(*sets, golden=False):
    cells = [list(s) for s in sets] + [[None, None]] * (5 - len(sets))
    return Reading("score", sets=cells, golden=golden)


def decide_all(*readings):
    state, records = MatchState("game/351"), []
    for item in readings:
        state, written = decide(state, item, AT)
        records.append(written)
    return state, records


def test_decide_writes_the_first_reading_with_every_field():
    state, records = decide_all(reading((0, 0)))

    assert records == [{
        "at": "2027-01-02T14:00:05+08:00", "match": "game/351", "game_id": 351, "golden": False,
        "kind": "score", "set": 1, "home": 0, "away": 0,
        "sets": [[0, 0], [None, None], [None, None], [None, None], [None, None]],
    }]
    assert not state.done


def test_decide_writes_only_when_the_score_differs():
    _, records = decide_all(reading((12, 10)), reading((12, 10)), reading((13, 10)))

    assert records[1] is None
    assert records[2] == {
        "at": "2027-01-02T14:00:05+08:00", "match": "game/351", "game_id": 351, "golden": False,
        "kind": "score", "set": 1, "home": 13, "away": 10,
        "sets": [[13, 10], [None, None], [None, None], [None, None], [None, None]],
    }


def test_decide_moves_to_the_next_set():
    _, records = decide_all(reading((25, 20)), reading((25, 20), (0, 1)))

    assert [(r["set"], r["home"], r["away"]) for r in records] == [(1, 25, 20), (2, 0, 1)]


def test_decide_writes_a_rollback_as_read():
    _, records = decide_all(reading((12, 10)), reading((11, 10)))

    assert (records[1]["home"], records[1]["away"]) == (11, 10)


def test_decide_ignores_a_swap_between_null_and_zero():
    _, records = decide_all(reading((25, 20)), reading((25, 20), (0, 0)), reading((25, 20)))

    assert records[1:] == [None, None]


def test_decide_finishes_a_golden_set_at_15():
    state, records = decide_all(reading((15, 13), golden=True))

    assert records[0]["golden"] is True
    assert state.finished and state.done


def test_decide_finishes_the_fifth_set_at_15():
    four = [(25, 20), (20, 25), (25, 20), (20, 25)]
    before, _ = decide_all(reading(*four, (14, 13)))
    after, records = decide_all(reading(*four, (15, 13)))

    assert not before.finished
    assert after.finished
    assert records[0]["set"] == 5


def test_decide_records_failures_and_counts_them():
    state, records = decide_all(
        reading((1, 0), golden=True), Reading("blocked", status=429), Reading("error", error="Timeout: 逾時"),
    )

    base = {"at": "2027-01-02T14:00:05+08:00", "match": "game/351", "game_id": 351, "golden": True}
    assert records[1:] == [
        base | {"kind": "blocked", "status": 429},
        base | {"kind": "error", "status": None, "error": "Timeout: 逾時"},
    ]
    assert state.failures == 2


def test_decide_resets_failures_after_a_successful_reading():
    state, records = decide_all(reading((1, 0)), Reading("blocked", status=403), reading((1, 0)))

    assert records[2] is None
    assert state.failures == 0


def test_decide_abandons_after_the_tenth_failure():
    blocked = Reading("blocked", status=429)
    ninth, _ = decide_all(*[blocked] * 9)
    tenth, records = decide_all(*[blocked] * 10)

    assert not ninth.abandoned
    assert tenth.abandoned and tenth.done
    assert records[-1]["golden"] is None
