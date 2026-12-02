from datetime import datetime, timedelta, timezone
import json
import os
import sys

import pytest

from src.utils.delivery_metrics import main

TAIPEI = timezone(timedelta(hours=8))
REPO = "oldyi317/TVL-Analysis"
PULLS_URL = f"repos/{REPO}/pulls?state=closed&base=main"
COMMITS_URL = f"repos/{REPO}/commits?sha=main&since=2026-09-30T16:00:00Z"

FAKE_GH = f"""#!{sys.executable}
import json
import os
import sys

with open(os.environ["GH_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")

with open(os.environ["GH_ROUTES"], encoding="utf-8") as f:
    routes = json.load(f)

args = sys.argv[1:]
if len(args) < 2 or args[0] != "api":
    sys.stderr.write(f"unexpected gh command: {{args}}\\n")
    sys.exit(1)

route = routes.get(args[1])
if route is None:
    sys.stderr.write(f"unmocked endpoint: {{args[1]}}\\n")
    sys.exit(1)

if route.get("stderr"):
    sys.stderr.write(route["stderr"])
if "raw" in route:
    sys.stdout.write(route["raw"])
elif "body" in route:
    sys.stdout.write(json.dumps(route["body"]))
sys.exit(route.get("exit_code", 0))
"""


def _setup_fake_gh(tmp_path, monkeypatch, routes):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh_path = bin_dir / "gh"
    gh_path.write_text(FAKE_GH, encoding="utf-8")
    gh_path.chmod(0o755)

    log_path = tmp_path / "gh.log"
    log_path.write_text("", encoding="utf-8")
    routes_path = tmp_path / "routes.json"
    routes_path.write_text(json.dumps(routes), encoding="utf-8")

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("GH_LOG", str(log_path))
    monkeypatch.setenv("GH_ROUTES", str(routes_path))
    return log_path


def _read_gh_calls(log_path):
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    return [json.loads(line) for line in lines]


def _parse_table(stdout):
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    assert len(lines) >= 2
    headers = lines[0].split()
    assert headers == [
        "月份",
        "交付",
        "每日更新",
        "前置時間中位數（小時）",
        "前置時間件數",
        "PR",
        "大小中位數",
        "PR",
        "大小最大值",
    ]
    rows = {}
    for line in lines[1:]:
        parts = line.split()
        rows[parts[0]] = parts
    return rows


def _pr_item(number, merged_at, base_ref="main"):
    return {"number": number, "merged_at": merged_at, "base": {"ref": base_ref}}


def _commit_item(author_date):
    return {"commit": {"author": {"date": author_date}}}


def _main_commit(login, committer_date):
    return {
        "author": None if login is None else {"login": login},
        "commit": {"committer": {"date": committer_date}},
    }


def _assert_rest_only_calls(calls):
    assert calls
    for args in calls:
        assert len(args) == 2
        assert args[0] == "api"
        assert args[1].startswith(f"repos/{REPO}/")
        joined = " ".join(args)
        assert "graphql" not in joined
        assert "--jq" not in joined
        assert "--paginate" not in joined


def test_report_分頁_台北跨月_排除非main與未合併_每日更新分欄_空月印破折號(
    tmp_path, monkeypatch, capsys
):
    page1 = [
        _pr_item(101, "2026-10-21T10:00:00Z", "main"),
        _pr_item(102, "2026-10-25T15:00:00Z", "main"),
        _pr_item(103, "2026-10-22T10:00:00Z", "integration"),
        _pr_item(104, None, "main"),
        *[_pr_item(200 + i, None, "main") for i in range(96)],
    ]
    page2 = [
        _pr_item(105, "2026-10-31T16:30:00Z", "main"),  # 台北 2026-11-01 00:30
        _pr_item(106, "2026-11-10T08:00:00Z", "main"),
    ]
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {"body": page1},
        f"{PULLS_URL}&per_page=100&page=2": {"body": page2},
        f"repos/{REPO}/pulls/101": {"body": {"additions": 10, "deletions": 5}},
        f"repos/{REPO}/pulls/101/commits?per_page=100&page=1": {
            "body": [
                _commit_item("2026-10-21T08:00:00Z"),
                _commit_item("2026-10-21T09:00:00Z"),
            ]
        },
        f"repos/{REPO}/pulls/102": {"body": {"additions": 30, "deletions": 10}},
        f"repos/{REPO}/pulls/102/commits?per_page=100&page=1": {
            "body": [_commit_item("2026-10-25T11:00:00Z")]
        },
        f"repos/{REPO}/pulls/105": {"body": {"additions": 8, "deletions": 2}},
        f"repos/{REPO}/pulls/105/commits?per_page=100&page=1": {
            "body": [_commit_item("2026-10-31T14:30:00Z")]
        },
        f"repos/{REPO}/pulls/106": {"body": {"additions": 40, "deletions": 20}},
        f"repos/{REPO}/pulls/106/commits?per_page=100&page=1": {
            "body": [
                _commit_item("2026-11-10T06:00:00Z"),
                _commit_item("2026-11-10T02:00:00Z"),
            ]
        },
        f"{COMMITS_URL}&per_page=100&page=1": {
            "body": [
                _main_commit("github-actions[bot]", "2026-10-20T01:00:00Z"),
                _main_commit("github-actions[bot]", "2026-10-31T16:05:00Z"),
                _main_commit("oldyi317", "2026-11-05T03:00:00Z"),
                _main_commit(None, "2026-11-06T03:00:00Z"),
                _main_commit("github-actions[bot]", "2026-12-01T01:00:00Z"),
            ]
        },
    }
    log_path = _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    assert captured.err == ""

    rows = _parse_table(captured.out)
    assert list(rows) == ["2026-10", "2026-11", "2026-12"]
    assert rows["2026-10"] == ["2026-10", "2", "1", "3.0", "2", "27.5", "40"]
    assert rows["2026-11"] == ["2026-11", "2", "1", "4.0", "2", "35", "60"]
    assert rows["2026-12"] == ["2026-12", "0", "1", "—", "—", "—", "—"]

    calls = _read_gh_calls(log_path)
    _assert_rest_only_calls(calls)
    endpoints = [args[1] for args in calls]
    assert f"{PULLS_URL}&per_page=100&page=3" not in endpoints
    assert all("/pulls/103" not in ep and "/pulls/104" not in ep for ep in endpoints)


def test_report_沒有交付的中間月份照列且印破折號(tmp_path, monkeypatch, capsys):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {
            "body": [
                _pr_item(1, "2026-10-21T10:00:00Z"),
                _pr_item(2, "2026-12-02T10:00:00Z"),
            ]
        },
        f"repos/{REPO}/pulls/1": {"body": {"additions": 12, "deletions": 8}},
        f"repos/{REPO}/pulls/1/commits?per_page=100&page=1": {
            "body": [_commit_item("2026-10-21T09:00:00Z")]
        },
        f"repos/{REPO}/pulls/2": {"body": {"additions": 5, "deletions": 5}},
        f"repos/{REPO}/pulls/2/commits?per_page=100&page=1": {
            "body": [_commit_item("2026-12-02T07:00:00Z")]
        },
        f"{COMMITS_URL}&per_page=100&page=1": {"body": []},
    }
    log_path = _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 12, 5, 10, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert list(rows) == ["2026-10", "2026-11", "2026-12"]
    assert rows["2026-11"] == ["2026-11", "0", "0", "—", "—", "—", "—"]
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_pr_commits_多頁分頁取最早_author_date(tmp_path, monkeypatch, capsys):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {
            "body": [_pr_item(201, "2026-10-15T12:00:00Z")]
        },
        f"repos/{REPO}/pulls/201": {"body": {"additions": 20, "deletions": 4}},
        f"repos/{REPO}/pulls/201/commits?per_page=100&page=1": {
            "body": [_commit_item("2026-10-15T10:00:00Z") for _ in range(100)]
        },
        f"repos/{REPO}/pulls/201/commits?per_page=100&page=2": {
            "body": [_commit_item("2026-10-15T06:00:00Z")]
        },
        f"{COMMITS_URL}&per_page=100&page=1": {"body": []},
    }
    _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 10, 20, 10, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-10"] == ["2026-10", "1", "0", "6.0", "1", "24", "24"]


def test_report_PR_大小中位數是半數時印一位小數_大數也不四捨五入(tmp_path, monkeypatch, capsys):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {
            "body": [_pr_item(301, "2026-10-21T10:00:00Z"), _pr_item(302, "2026-10-22T10:00:00Z")]
        },
        f"repos/{REPO}/pulls/301": {"body": {"additions": 100000, "deletions": 1}},
        f"repos/{REPO}/pulls/301/commits?per_page=100&page=1": {"body": [_commit_item("2026-10-21T09:00:00Z")]},
        f"repos/{REPO}/pulls/302": {"body": {"additions": 100000, "deletions": 2}},
        f"repos/{REPO}/pulls/302/commits?per_page=100&page=1": {"body": [_commit_item("2026-10-22T08:00:00Z")]},
        f"{COMMITS_URL}&per_page=100&page=1": {"body": []},
    }
    _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 10, 25, 10, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    assert _parse_table(captured.out)["2026-10"] == ["2026-10", "2", "0", "1.5", "2", "100001.5", "100002"]


def test_report_now_傳入_utc_跨台北月底時納入下個月(tmp_path, monkeypatch, capsys):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {"body": []},
        f"{COMMITS_URL}&per_page=100&page=1": {"body": []},
    }
    _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 11, 30, 16, 30, tzinfo=timezone.utc))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert list(rows) == ["2026-10", "2026-11", "2026-12"]


@pytest.mark.parametrize(
    "failing_endpoint",
    [
        f"{PULLS_URL}&per_page=100&page=1",
        f"repos/{REPO}/pulls/101",
        f"repos/{REPO}/pulls/101/commits?per_page=100&page=1",
        f"{COMMITS_URL}&per_page=100&page=1",
    ],
    ids=["pulls列表失敗", "pull詳細失敗", "pull_commits失敗", "main_commits失敗"],
)
def test_report_gh_非零退出不印表格(tmp_path, monkeypatch, capsys, failing_endpoint):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {
            "body": [_pr_item(101, "2026-10-21T10:00:00Z")]
        },
        f"repos/{REPO}/pulls/101": {"body": {"additions": 10, "deletions": 5}},
        f"repos/{REPO}/pulls/101/commits?per_page=100&page=1": {
            "body": [_commit_item("2026-10-21T08:00:00Z")]
        },
        f"{COMMITS_URL}&per_page=100&page=1": {"body": []},
    }
    routes[failing_endpoint] = {"exit_code": 1, "stderr": "gh simulated error\n"}
    _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 10, 31, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc != 0
    assert captured.out == ""
    assert "gh simulated error" in captured.err


@pytest.mark.parametrize("bad_raw", ["<html>502</html>", ""], ids=["HTML", "空字串"])
def test_report_gh_回傳非_json_不印表格(tmp_path, monkeypatch, capsys, bad_raw):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {"raw": bad_raw},
    }
    _setup_fake_gh(tmp_path, monkeypatch, routes)

    rc = main(["report"], now=datetime(2026, 10, 31, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc != 0
    assert captured.out == ""
    assert "不是 JSON" in captured.err
