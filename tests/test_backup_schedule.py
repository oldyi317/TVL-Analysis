from datetime import datetime, timedelta, timezone

from src.utils.backup_schedule import RUNS_ENDPOINT, main, should_backfill
from tests.conftest import setup_fake_gh

NOW = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)


def _run(event: str, conclusion: str | None, age: timedelta) -> dict:
    return {
        "event": event,
        "conclusion": conclusion,
        "created_at": (NOW - age).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def test_判斷_1小時前成功的_workflow_dispatch_不補跑():
    runs = [_run("workflow_dispatch", "success", timedelta(hours=1))]
    assert should_backfill(runs, NOW) is False


def test_判斷_空清單_補跑():
    assert should_backfill([], NOW) is True


def test_判斷_只有1小時前失敗的_workflow_dispatch_補跑():
    runs = [_run("workflow_dispatch", "failure", timedelta(hours=1))]
    assert should_backfill(runs, NOW) is True


def test_判斷_只有1小時前成功的_schedule_補跑():
    runs = [_run("schedule", "success", timedelta(hours=1))]
    assert should_backfill(runs, NOW) is True


def test_判斷_還在跑的_workflow_dispatch_conclusion為None_補跑():
    runs = [_run("workflow_dispatch", None, timedelta(hours=1))]
    assert should_backfill(runs, NOW) is True


def test_判斷_剛好24小時前成功的_workflow_dispatch_不補跑():
    runs = [_run("workflow_dispatch", "success", timedelta(hours=24))]
    assert should_backfill(runs, NOW) is False


def test_判斷_24小時又1秒前成功的_workflow_dispatch_補跑():
    runs = [_run("workflow_dispatch", "success", timedelta(hours=24, seconds=1))]
    assert should_backfill(runs, NOW) is True


def test_判斷_混合多種_run_有5小時前成功dispatch才不補跑():
    base_runs = [
        _run("workflow_dispatch", "success", timedelta(hours=30)),
        _run("workflow_dispatch", "failure", timedelta(hours=2)),
        _run("schedule", "success", timedelta(hours=3)),
    ]
    assert should_backfill(base_runs, NOW) is True
    assert should_backfill([*base_runs, _run("workflow_dispatch", "success", timedelta(hours=5))], NOW) is False


def test_main_過去24小時有成功dispatch_回0且stdout含略過(tmp_path, monkeypatch, capsys):
    routes = {
        RUNS_ENDPOINT: {
            "body": {"workflow_runs": [_run("workflow_dispatch", "success", timedelta(hours=1))]}
        }
    }
    setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(now=NOW)
    captured = capsys.readouterr()

    assert rc == 0
    assert "略過" in captured.out


def test_main_沒有符合的run_回1且stdout含補跑(tmp_path, monkeypatch, capsys):
    routes = {
        RUNS_ENDPOINT: {
            "body": {"workflow_runs": [_run("schedule", "success", timedelta(hours=1))]}
        }
    }
    setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(now=NOW)
    captured = capsys.readouterr()

    assert rc == 1
    assert "補跑" in captured.out


def test_main_gh非0結束_回1且stdout含警告訊息(tmp_path, monkeypatch, capsys):
    routes = {RUNS_ENDPOINT: {"exit_code": 1, "stderr": "boom\n"}}
    setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(now=NOW)
    captured = capsys.readouterr()

    assert rc == 1
    assert "取不到每日更新的 run 清單" in captured.out


def test_main_回傳JSON缺少workflow_runs_回1且stdout含警告訊息(tmp_path, monkeypatch, capsys):
    routes = {RUNS_ENDPOINT: {"body": {"message": "Not Found"}}}
    setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(now=NOW)
    captured = capsys.readouterr()

    assert rc == 1
    assert "取不到每日更新的 run 清單" in captured.out
