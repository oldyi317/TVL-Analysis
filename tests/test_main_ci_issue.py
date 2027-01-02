import json
import re
import subprocess
from pathlib import Path

import pytest

from tests.conftest import run_issue_script

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "main-ci-issue.sh"
TITLE = "main 的 CI 失敗"


def _needs(**results: str) -> str:
    return json.dumps({job: {"result": result, "outputs": {}} for job, result in results.items()})


def _run(
    tmp_path: Path,
    needs: str,
    open_titles: tuple[str, ...] = (),
) -> tuple[subprocess.CompletedProcess, list[str], str, list[str]]:
    return run_issue_script(tmp_path, ["bash", str(SCRIPT)], open_titles, extra_env={"NEEDS_JSON": needs})


def test_opens_one_issue_naming_failed_jobs_and_the_run(tmp_path):
    needs = _needs(python="success", web="failure", actionlint="cancelled", push="skipped", score="failure")
    result, args, body, called = _run(tmp_path, needs, ("別的 issue",))

    assert result.returncode == 0, result.stderr
    assert sum(call.startswith("issue create ") for call in called) == 1
    assert args[args.index("--title") + 1] == TITLE
    assert args[args.index("--label") + 1] == "ready-for-human"
    assert [line for line in body.splitlines() if line.startswith("- `")] == ["- `web`", "- `score`"]
    assert "https://github.com/oldyi317/TVL-Analysis/actions/runs/123" in body


def test_skips_create_when_same_title_is_open(tmp_path):
    result, _, _, called = _run(tmp_path, _needs(web="failure"), (TITLE,))

    assert result.returncode == 0, result.stderr
    assert not any(call.startswith("issue create") for call in called)
    assert "同標題的 issue 還開著，不重開" in result.stdout


@pytest.mark.parametrize(
    "needs",
    [
        _needs(python="success", web="success"),
        _needs(python="cancelled", web="skipped"),
        "[]",
        '"failure"',
        "null",
        "壞掉",
        "",
    ],
)
def test_without_a_failed_job_skips_gh(tmp_path, needs):
    result, _, _, called = _run(tmp_path, needs)

    assert result.returncode == 0, result.stderr
    assert "沒有失敗的 job，不開 issue" in result.stdout
    assert called == []


def _ci_parts() -> tuple[list[str], dict[str, list[str]]]:
    """ci.yml 切成 jobs 之前的各行與各 job 的各行（去掉縮排、註解與空行）；requirements.txt 沒有 yaml 解析器，照縮排切。"""
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    top: list[str] = []
    jobs: dict[str, list[str]] = {}
    current = top
    in_jobs = False
    for raw in text.splitlines():
        line = re.sub(r"(^|\s+)#.*$", "", raw).rstrip()
        if not line:
            continue
        if line == "jobs:":
            in_jobs = True
        elif in_jobs and (match := re.fullmatch(r"  ([\w-]+):", line)):
            current = jobs[match[1]] = []
        else:
            current.append(line.strip())
    return top, jobs


def _main_alert_value(pattern: str, hint: str) -> str:
    matches = [m for line in _ci_parts()[1]["main-alert"] if (m := re.fullmatch(pattern, line))]
    assert len(matches) == 1, hint
    return matches[0][1]


def test_ci_workflow_calls_main_ci_issue_script():
    assert "run: bash scripts/main-ci-issue.sh" in _ci_parts()[1]["main-alert"]


def test_main_alert_runs_only_for_a_failed_manual_run_on_main():
    condition = _main_alert_value(r"if: \$\{\{(.*)\}\}", "main-alert 的 if 要寫成單行 ${{ a && b }}")

    assert sorted(part.strip() for part in condition.split("&&")) == [
        "failure()",
        "github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main'",
    ]


def test_main_alert_needs_every_other_job():
    needs = _main_alert_value(r"needs: \[(.*)\]", "main-alert 的 needs 要寫成單行 [a, b]")

    assert sorted(job.strip() for job in needs.split(",")) == sorted(_ci_parts()[1].keys() - {"main-alert"})


def test_only_main_alert_may_write_issues():
    top, jobs = _ci_parts()
    grants = re.compile(r"issues: write|write-all")

    assert "issues: write" in jobs.pop("main-alert")
    assert [line for lines in (top, *jobs.values()) for line in lines if grants.search(line)] == []
