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
    lines = [line.strip() for line in stdout.strip().split("\n\n")[0].splitlines()]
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
        "變更失敗率",
        "重工率",
        "恢復時間中位數（小時）",
    ]
    rows = {}
    for line in lines[1:]:
        parts = line.split()
        assert len(parts) == 10
        rows[parts[0]] = parts
    return rows


def _parse_sections(stdout):
    blocks = [block.splitlines() for block in stdout.strip().split("\n\n")]
    return {block[0].strip(): [line.strip() for line in block[1:]] for block in blocks[1:]}


def _pr_item(number, merged_at, base_ref="main", labels=None, body=None):
    return {
        "number": number,
        "merged_at": merged_at,
        "base": {"ref": base_ref},
        "labels": [] if labels is None else labels,
        "body": body,
    }


def _build_routes(prs):
    routes = {
        f"{PULLS_URL}&per_page=100&page=1": {"body": prs},
        f"{COMMITS_URL}&per_page=100&page=1": {"body": []},
    }
    for pr in prs:
        if pr["merged_at"] and pr["base"]["ref"] == "main":
            n = pr["number"]
            routes[f"repos/{REPO}/pulls/{n}"] = {"body": {"additions": 10, "deletions": 5}}
            routes[f"repos/{REPO}/pulls/{n}/commits?per_page=100&page=1"] = {
                "body": [_commit_item(pr["merged_at"])]
            }
    return routes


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
    assert rows["2026-10"] == ["2026-10", "2", "1", "3.0", "2", "27.5", "40", "沒有資料", "沒有資料", "沒有資料"]
    assert rows["2026-11"] == ["2026-11", "2", "1", "4.0", "2", "35", "60", "沒有資料", "沒有資料", "沒有資料"]
    assert rows["2026-12"] == ["2026-12", "0", "1", "—", "—", "—", "—", "—", "—", "—"]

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
    assert rows["2026-11"] == ["2026-11", "0", "0", "—", "—", "—", "—", "沒有資料", "沒有資料", "沒有資料"]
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
    assert rows["2026-10"] == ["2026-10", "1", "0", "6.0", "1", "24", "24", "沒有資料", "沒有資料", "沒有資料"]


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
    assert _parse_table(captured.out)["2026-10"] == [
        "2026-10", "2", "0", "1.5", "2", "100001.5", "100002", "沒有資料", "沒有資料", "沒有資料",
    ]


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


def test_report_穩定度切線_2026_11以前沒有資料_12_02起計分母(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-01T15:59:00Z"),
        _pr_item(302, "2026-12-01T16:00:00Z"),
        _pr_item(
            303,
            "2026-12-03T02:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #302\nDetected: 2026-12-03 08:30",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report"], now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-10"][-3:] == ["沒有資料", "沒有資料", "沒有資料"]
    assert rows["2026-11"][-3:] == ["沒有資料", "沒有資料", "沒有資料"]
    assert rows["2026-12"][1] == "3"
    assert rows["2026-12"][-3:] == ["50%（1/2）", "50%（1/2）", "1.5"]
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == ["#303（失敗交付 #302）：1.5 小時"]
    assert sections["標記異常"] == ["（無）"]
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_失敗交付算在它自己的月份_跨月救火算在救火合併月(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-05T04:00:00Z"),
        _pr_item(302, "2026-12-10T04:00:00Z"),
        _pr_item(
            303,
            "2027-01-02T05:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nDetected: 2027-01-02 10:00",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report"], now=datetime(2027, 1, 10, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-12"][-3:] == ["50%（1/2）", "0%（0/2）", "—"]
    assert rows["2027-01"][-3:] == ["0%（0/1）", "100%（1/1）", "3.0"]
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == ["#303（失敗交付 #301）：3.0 小時"]
    assert sections["標記異常"] == ["（無）"]
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_同一交付被兩個救火_PR_指到_失敗一次重工兩次恢復兩筆(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-03T04:00:00Z"),
        _pr_item(302, "2026-12-04T04:00:00Z"),
        _pr_item(
            304,
            "2026-12-06T06:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nDetected: 2026-12-06 10:00",
        ),
        _pr_item(
            303,
            "2026-12-05T03:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nDetected: 2026-12-05 10:00",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report"], now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-12"][-3:] == ["25%（1/4）", "50%（2/4）", "2.5"]
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == [
        "#303（失敗交付 #301）：1.0 小時",
        "#304（失敗交付 #301）：4.0 小時",
    ]
    assert sections["標記異常"] == ["（無）"]
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_單一救火_PR_多行_Fixes_deploy(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-03T04:00:00Z"),
        _pr_item(302, "2026-12-04T04:00:00Z"),
        _pr_item(303, "2026-12-05T04:00:00Z"),
        _pr_item(
            304,
            "2026-12-06T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nFixes-deploy: #302\nDetected: 2026-12-06 10:00",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report"], now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-12"][-3:] == ["50%（2/4）", "25%（1/4）", "2.0"]
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == ["#304（失敗交付 #301、#302）：2.0 小時"]
    assert sections["標記異常"] == ["（無）"]
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_三種標記異常各自列出且不算進對應數字(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-03T04:00:00Z"),
        _pr_item(302, "2026-12-04T04:00:00Z"),
        _pr_item(303, "2026-12-05T04:00:00Z", base_ref="integration"),
        _pr_item(307, None),
        _pr_item(
            304,
            "2026-12-06T04:00:00Z",
            labels=[{"name": "incident"}],
            body="只寫了說明",
        ),
        _pr_item(
            305,
            "2026-12-07T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nFixes-deploy: #303\nFixes-deploy: #307\nFixes-deploy: #999\nDetected: 2026-12-07 10:00",
        ),
        _pr_item(
            306,
            "2026-12-08T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #302\nDetected: 2026-12-08 13:00",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report"], now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-12"][1] == "5"
    assert rows["2026-12"][-3:] == ["40%（2/5）", "60%（3/5）", "2.0"]
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == ["#305（失敗交付 #301）：2.0 小時"]
    anomalies = sections["標記異常"]
    assert len(anomalies) == 5
    assert anomalies[0].startswith("#304：") and "缺 `Fixes-deploy`" in anomalies[0] and "缺 `Detected`" in anomalies[0]
    assert anomalies[1] == "#305：#303 不是合併進 main 的 PR"
    assert anomalies[2] == "#305：#307 不是合併進 main 的 PR"
    assert anomalies[3] == "#305：#999 不是合併進 main 的 PR"
    assert anomalies[4] == "#306：Detected（2026-12-08 13:00）晚於合併時間（2026-12-08 12:00）"
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_分母為零印破折號_有交付無救火印零百分比(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-01T15:59:00Z"),
        _pr_item(302, "2027-01-05T04:00:00Z"),
        _pr_item(303, "2027-01-06T04:00:00Z"),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report"], now=datetime(2027, 1, 10, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert rows["2026-12"][1] == "1"
    assert rows["2026-12"][-3:] == ["—", "—", "—"]
    assert rows["2027-01"][1] == "2"
    assert rows["2027-01"][-3:] == ["0%（0/2）", "0%（0/2）", "—"]
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == ["（無）"]
    assert sections["標記異常"] == ["（無）"]
    _assert_rest_only_calls(_read_gh_calls(log_path))


def test_report_指定_since_與_until_只列該範圍且不撈範圍外PR詳細(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(101, "2026-10-21T10:00:00Z"),
        _pr_item(102, "2026-11-10T10:00:00Z"),
        _pr_item(103, "2026-12-05T10:00:00Z"),
        _pr_item(104, "2027-01-05T10:00:00Z"),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(
        ["report", "--since", "2026-11", "--until", "2026-12"],
        now=datetime(2027, 1, 15, 12, 0, tzinfo=TAIPEI),
    )
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    rows = _parse_table(captured.out)
    assert list(rows) == ["2026-11", "2026-12"]
    assert "2026-10" not in rows

    calls = _read_gh_calls(log_path)
    _assert_rest_only_calls(calls)
    endpoints = [args[1] for args in calls]
    for out_of_range in (101, 104):
        assert f"repos/{REPO}/pulls/{out_of_range}" not in endpoints
        assert all(
            not ep.startswith(f"repos/{REPO}/pulls/{out_of_range}/commits")
            for ep in endpoints
        )
    for in_range in (102, 103):
        assert f"repos/{REPO}/pulls/{in_range}" in endpoints
        assert any(
            ep.startswith(f"repos/{REPO}/pulls/{in_range}/commits?")
            for ep in endpoints
        )


@pytest.mark.parametrize(
    ("extra_args", "expected_months"),
    [
        (["--since", "2026-11"], ["2026-11", "2026-12", "2027-01"]),
        (["--until", "2026-11"], ["2026-10", "2026-11"]),
    ],
    ids=["只給since", "只給until"],
)
def test_report_只給單邊參數時另一端用預設值(
    tmp_path, monkeypatch, capsys, extra_args, expected_months
):
    prs = [
        _pr_item(101, "2026-10-21T10:00:00Z"),
        _pr_item(102, "2026-11-10T10:00:00Z"),
        _pr_item(103, "2026-12-05T10:00:00Z"),
        _pr_item(104, "2027-01-05T10:00:00Z"),
    ]
    _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(["report", *extra_args], now=datetime(2027, 1, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    assert list(_parse_table(captured.out)) == expected_months


@pytest.mark.parametrize(
    ("extra_args", "expected_err_parts"),
    [
        (["--since", "2026-1"], ["--since 格式不對", "YYYY-MM", "2026-1"]),
        (["--since", "2026-13"], ["--since 格式不對", "YYYY-MM", "2026-13"]),
        (["--until", "abc"], ["--until 格式不對", "YYYY-MM", "abc"]),
        (["--since", "2026-09"], ["2026-10", "2026-09"]),
        (["--until", "2027-01"], ["當月", "2026-12", "2027-01"]),
        (["--since", "2026-12", "--until", "2026-11"], ["2026-12", "2026-11"]),
    ],
    ids=["格式缺補零", "月份超過12", "非數字格式", "早於2026-10", "晚於當月", "since晚於until"],
)
def test_report_無效月份參數以非零退出且不呼叫_gh(
    tmp_path, monkeypatch, capsys, extra_args, expected_err_parts
):
    log_path = _setup_fake_gh(tmp_path, monkeypatch, {})

    rc = main(["report", *extra_args], now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI))
    captured = capsys.readouterr()

    assert rc != 0
    assert captured.out == ""
    for part in expected_err_parts:
        assert part in captured.err
    assert _read_gh_calls(log_path) == []


def test_report_範圍內救火PR指到範圍外交付不算標記異常(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(101, "2026-10-21T10:00:00Z"),
        _pr_item(301, "2026-12-03T04:00:00Z"),
        _pr_item(
            302,
            "2026-12-06T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #101\nDetected: 2026-12-06 10:00",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(
        ["report", "--since", "2026-12", "--until", "2026-12"],
        now=datetime(2026, 12, 15, 12, 0, tzinfo=TAIPEI),
    )
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    sections = _parse_sections(captured.out)
    assert sections["標記異常"] == ["（無）"]
    assert sections["恢復時間"] == ["#302（失敗交付 #101）：2.0 小時"]
    endpoints = [args[1] for args in _read_gh_calls(log_path)]
    assert f"repos/{REPO}/pulls/101" not in endpoints


def test_report_範圍外救火PR指到範圍內交付仍計入變更失敗率(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(301, "2026-12-05T04:00:00Z"),
        _pr_item(
            302,
            "2027-01-05T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nDetected: 2027-01-05 10:00",
        ),
    ]
    log_path = _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))
    now = datetime(2027, 1, 15, 12, 0, tzinfo=TAIPEI)

    rc_full = main(["report"], now=now)
    full_out = capsys.readouterr()
    assert rc_full == 0, full_out.err
    full_dec = _parse_table(full_out.out)["2026-12"]

    log_path.write_text("", encoding="utf-8")
    rc_filtered = main(["report", "--until", "2026-12"], now=now)
    filtered_out = capsys.readouterr()
    assert rc_filtered == 0, filtered_out.err
    filtered_rows = _parse_table(filtered_out.out)

    assert filtered_rows["2026-12"] == full_dec
    assert filtered_rows["2026-12"][7] == "100%（1/1）"
    endpoints = [args[1] for args in _read_gh_calls(log_path)]
    assert f"repos/{REPO}/pulls/302" not in endpoints


def test_report_恢復時間與標記異常只列範圍內的救火PR(tmp_path, monkeypatch, capsys):
    prs = [
        _pr_item(
            203,
            "2026-11-20T04:00:00Z",
            labels=[{"name": "incident"}],
            body="標記缺失",
        ),
        _pr_item(301, "2026-12-03T04:00:00Z"),
        _pr_item(
            302,
            "2026-12-06T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #301\nDetected: 2026-12-06 10:00",
        ),
        _pr_item(
            303,
            "2026-12-07T04:00:00Z",
            labels=[{"name": "incident"}],
            body="標記缺失",
        ),
        _pr_item(401, "2027-01-03T04:00:00Z"),
        _pr_item(
            402,
            "2027-01-06T04:00:00Z",
            labels=[{"name": "incident"}],
            body="Fixes-deploy: #401\nDetected: 2027-01-06 10:00",
        ),
        _pr_item(
            403,
            "2027-01-07T04:00:00Z",
            labels=[{"name": "incident"}],
            body="標記缺失",
        ),
    ]
    _setup_fake_gh(tmp_path, monkeypatch, _build_routes(prs))

    rc = main(
        ["report", "--since", "2026-12", "--until", "2026-12"],
        now=datetime(2027, 1, 15, 12, 0, tzinfo=TAIPEI),
    )
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    sections = _parse_sections(captured.out)
    assert sections["恢復時間"] == ["#302（失敗交付 #301）：2.0 小時"]
    assert len(sections["標記異常"]) == 1
    assert sections["標記異常"][0].startswith("#303：")
