import re
import subprocess
from pathlib import Path

import pytest

from tests.conftest import run_issue_script

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "expiry-issue.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "domain-expiry.yml"

KINDS = {
    "domain": {
        "title": "vstat.tw 網域快到期了，請到 PChome 續約",
        "partial": "vstat.tw 網域快到期了",
        "body_snippets": ["PChome"],
    },
    "security-txt": {
        "title": "vstat.tw 的 security.txt 快到期了，請更新 Expires",
        "partial": "vstat.tw 的 security.txt 快到期了",
        "body_snippets": ["`web/static/.well-known/security.txt`", "`Expires`"],
    },
}


def _run(
    tmp_path: Path,
    kind: str,
    open_titles: list[str],
    list_exit: int = 0,
) -> tuple[subprocess.CompletedProcess, list[str], str, list[str]]:
    return run_issue_script(tmp_path, ["bash", str(SCRIPT), kind, "2027-02-01", "75"], open_titles, list_exit)


@pytest.mark.parametrize("kind", KINDS)
def test_opens_issue_with_expiry_date_and_days_left_when_no_same_title_issue_is_open(tmp_path, kind):
    spec = KINDS[kind]
    result, args, body, _ = _run(tmp_path, kind, ["別的 issue"])

    assert result.returncode == 0, result.stderr
    assert args[args.index("--title") + 1] == spec["title"]
    assert args[args.index("--label") + 1] == "ready-for-human"
    assert "**2027-02-01**" in body
    assert "**75 天**" in body
    assert "https://github.com/oldyi317/TVL-Analysis/actions/runs/123" in body
    for snippet in spec["body_snippets"]:
        assert snippet in body


@pytest.mark.parametrize("kind", KINDS)
def test_does_not_open_issue_when_same_title_issue_is_still_open(tmp_path, kind):
    result, args, _, _ = _run(tmp_path, kind, ["別的 issue", KINDS[kind]["title"]])

    assert result.returncode == 0, result.stderr
    assert args == []


@pytest.mark.parametrize("kind", KINDS)
def test_opens_issue_when_open_titles_only_partly_match(tmp_path, kind):
    spec = KINDS[kind]
    result, args, _, _ = _run(tmp_path, kind, [spec["title"] + "（舊）", spec["partial"]])

    assert result.returncode == 0, result.stderr
    assert args[args.index("--title") + 1] == spec["title"]


@pytest.mark.parametrize("kind", KINDS)
def test_exits_non_zero_without_opening_issue_when_issue_list_fails(tmp_path, kind):
    result, args, _, _ = _run(tmp_path, kind, [], list_exit=1)

    assert result.returncode != 0
    assert args == []


def test_不認得的種類以非零結束且不呼叫_gh(tmp_path):
    result, args, _, called = _run(tmp_path, "certificate", [])

    assert result.returncode != 0
    assert args == []
    assert called == []


def test_workflow_傳給腳本的種類都在這裡測過():
    text = WORKFLOW.read_text(encoding="utf-8")
    used_kinds = re.findall(r"scripts/expiry-issue\.sh\s+(\S+)", text)

    assert len(used_kinds) == 2
    assert set(used_kinds) == set(KINDS)
