import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci-failed.sh"

# 假 gh：回傳準備好的 JSON 或 log；--jq 交給本機的 jq，腳本的過濾條件一起測
GH = r"""#!/usr/bin/env bash
args=("$@")
filter=. job=
for ((i = 0; i < $#; i++)); do
	[ "${args[i]}" = --jq ] && filter=${args[i + 1]}
	[ "${args[i]}" = --job ] && job=${args[i + 1]}
done
case "$*" in
	*--log-failed*) cat "$FIX/$job.log" ;;
	"pr view "*) jq -r "$filter" "$FIX/pr.json" ;;
	"run view "*) jq -r "$filter" "$FIX/run-$3.json" ;;
	*) echo "gh failed: $*" >&2; exit 1 ;;
esac
"""

PLAYWRIGHT = """\
Running 425 tests using 2 workers
  ✓  1 e2e/shell.e2e.ts:51:3 › 手機頂部列 (1.2s)
  1) e2e/shell.e2e.ts:208:2 › 手機頂部列 › 320px 寬時頂部列不橫向溢出 ──────

    Error: expect(received).toBeLessThanOrEqual(expected)

    Expected: <= 320
    Received:    322

      210 | 	await page.goto('./');

  2) e2e/venue-weeks.e2e.ts:932:2 › 手機寬度 320x700 逐週切換與選整季皆無橫向溢位 ──────

    Error: expect(received).toBeLessThanOrEqual(expected)

    Expected: <= 0
    Received:    2

  2 failed
    e2e/shell.e2e.ts:208:2 › 手機頂部列 › 320px 寬時頂部列不橫向溢出
  423 passed (2.9m)
##[error]Process completed with exit code 1."""


def _log(body: str, job: str = "web", step: str = "e2e（先 build）") -> str:
    return "".join(f"{job}\t{step}\t2027-01-02T08:10:00.0000000Z {line}\n" for line in body.splitlines())


def _check(name: str, job: int, conclusion: str = "FAILURE", status: str = "COMPLETED") -> dict:
    return {"name": name, "status": status, "conclusion": conclusion,
            "detailsUrl": f"https://github.com/o/r/actions/runs/111/job/{job}"}


def _job(name: str, job: int, step: str, conclusion: str = "failure", status: str = "completed") -> dict:
    return {"name": name, "databaseId": job, "conclusion": conclusion, "status": status,
            "steps": [{"name": "Set up job", "conclusion": "success"},
                      {"name": step, "conclusion": conclusion}]}


def _run(tmp_path: Path, *args: str, checks=(), jobs=(), logs=None) -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(GH, encoding="utf-8")
    gh.chmod(0o755)
    (tmp_path / "pr.json").write_text(json.dumps({"statusCheckRollup": list(checks)}), encoding="utf-8")
    (tmp_path / "run-111.json").write_text(json.dumps({"jobs": list(jobs)}), encoding="utf-8")
    for job, text in (logs or {}).items():
        (tmp_path / f"{job}.log").write_text(text, encoding="utf-8")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FIX": str(tmp_path),
           "TMPDIR": str(tmp_path)}
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=30)


def _one_failed(tmp_path: Path, log: str) -> subprocess.CompletedProcess:
    return _run(tmp_path, "508", checks=[_check("web", 9001)],
                jobs=[_job("web", 9001, "e2e（先 build）")], logs={9001: log})


def _saved(stdout: str) -> list[Path]:
    return [Path(p) for p in re.findall(r"完整 log：(\S+)", stdout)]


def test_playwright_failure_prints_titles_values_and_counts(tmp_path):
    log = _log(PLAYWRIGHT)

    out = _one_failed(tmp_path, log)

    assert out.returncode == 0, out.stdout + out.stderr
    for expected in (
        "web", "失敗的步驟：e2e（先 build）",
        "1) e2e/shell.e2e.ts:208:2 › 手機頂部列 › 320px 寬時頂部列不橫向溢出",
        "2) e2e/venue-weeks.e2e.ts:932:2 › 手機寬度 320x700",
        "Error: expect(received).toBeLessThanOrEqual(expected)",
        "Expected: <= 320", "Received:    322", "Expected: <= 0", "Received:    2",
        "2 failed", "423 passed (2.9m)",
    ):
        assert expected in out.stdout
    assert "2027-01-02T" not in out.stdout
    assert "page.goto" not in out.stdout and "✓" not in out.stdout
    [saved] = _saved(out.stdout)
    assert saved.read_text(encoding="utf-8") == log


def test_pytest_failure(tmp_path):
    out = _one_failed(tmp_path, _log(
        "collected 3 items\n"
        "E       assert 1 == 2\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_a.py::test_x - assert 1 == 2\n"
        "\x1b[31m=================== \x1b[1m1 failed\x1b[0m, 2 passed in 3.21s ===================\x1b[0m\n"
        "##[error]Process completed with exit code 1."))

    assert out.returncode == 0, out.stdout + out.stderr
    assert "FAILED tests/test_a.py::test_x - assert 1 == 2" in out.stdout
    assert "1 failed, 2 passed in 3.21s" in out.stdout
    assert "collected" not in out.stdout


def test_vitest_failure(tmp_path):
    out = _one_failed(tmp_path, _log(
        " ✓ src/lib/a.test.ts (3 tests)\n"
        " \x1b[41m FAIL \x1b[49m src/lib/b.test.ts > 名稱 > 會壞\n"
        "AssertionError: expected 1 to be 2\n"
        " Test Files  1 failed | 1 passed (2)\n"
        "      Tests  1 failed | 5 passed (6)\n"
        "##[error]Process completed with exit code 1."))

    assert out.returncode == 0, out.stdout + out.stderr
    assert "FAIL  src/lib/b.test.ts > 名稱 > 會壞" in out.stdout
    assert "Tests  1 failed | 5 passed (6)" in out.stdout
    assert "a.test.ts" not in out.stdout


def test_unknown_log_prints_the_last_15_lines(tmp_path):
    out = _one_failed(tmp_path, _log("\n".join(f"line-{i:02d}" for i in range(1, 31))))

    assert out.returncode == 0, out.stdout + out.stderr
    assert "line-16" in out.stdout and "line-30" in out.stdout
    assert "line-15" not in out.stdout


def test_two_failed_jobs_are_both_printed(tmp_path):
    out = _run(tmp_path, "508",
               checks=[_check("web", 9001), _check("push", 9002), _check("score", 9003, "SUCCESS")],
               jobs=[_job("web", 9001, "e2e"), _job("push", 9002, "npm test"),
                     _job("score", 9003, "npm test", "success")],
               logs={9001: _log("web-broke"), 9002: _log("push-broke", "push")})

    assert out.returncode == 0, out.stdout + out.stderr
    assert "web-broke" in out.stdout and "push-broke" in out.stdout
    assert "失敗的步驟：npm test" in out.stdout
    assert "score" not in out.stdout
    assert len(set(_saved(out.stdout))) == 2


def test_no_failed_check(tmp_path):
    out = _run(tmp_path, "508",
               checks=[_check("web", 9001, "SUCCESS"), _check("push", 9002, "", "IN_PROGRESS")])

    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout == "PR #508 沒有失敗的檢查，還在跑的有 1 項\n"


def test_run_mode(tmp_path):
    out = _run(tmp_path, "--run", "111",
               jobs=[_job("web", 9001, "e2e"), _job("push", 9002, "npm test", "success"),
                     _job("score", 9003, "npm test", "", "in_progress")],
               logs={9001: _log("web-broke")})

    assert out.returncode == 0, out.stdout + out.stderr
    assert "web-broke" in out.stdout and "失敗的步驟：e2e" in out.stdout
    assert "push" not in out.stdout


@pytest.mark.parametrize("args", [(), ("--run",), ("abc",), ("--run", "abc"), ("1", "2")])
def test_usage_error(tmp_path, args):
    out = _run(tmp_path, *args)

    assert out.returncode == 2
    assert "用法" in out.stderr and out.stdout == ""


def test_long_summary_is_cut(tmp_path):
    out = _one_failed(tmp_path, _log("\n".join(f"FAILED tests/test_a.py::t{i:02d}" for i in range(1, 46))))

    assert out.returncode == 0, out.stdout + out.stderr
    assert "t40" in out.stdout and "t41" not in out.stdout
    [saved] = _saved(out.stdout)
    assert f"還有 5 行，看 {saved}" in out.stdout


def test_gh_failure_is_an_error(tmp_path):
    out = _run(tmp_path, "508", checks=[_check("web", 9001)], jobs=[_job("web", 9001, "e2e")])

    assert out.returncode == 1
    assert "9001" in out.stderr


def test_timed_out_check_counts_as_failed(tmp_path):
    out = _run(tmp_path, "508", checks=[_check("web", 9001, "TIMED_OUT")],
               jobs=[_job("web", 9001, "e2e", "timed_out")], logs={9001: _log("web-slow")})

    assert out.returncode == 0, out.stdout + out.stderr
    assert "web-slow" in out.stdout and "失敗的步驟：e2e" in out.stdout


def test_run_mode_timed_out_job_counts_as_failed(tmp_path):
    out = _run(tmp_path, "--run", "111", jobs=[_job("web", 9001, "e2e", "timed_out")],
               logs={9001: _log("web-slow")})

    assert out.returncode == 0, out.stdout + out.stderr
    assert "web-slow" in out.stdout and "失敗的步驟：e2e" in out.stdout


def test_failed_check_outside_actions_prints_its_url(tmp_path):
    check = {"name": "外部檢查", "status": "COMPLETED", "conclusion": "FAILURE",
             "detailsUrl": "https://example.com/check/7"}

    out = _run(tmp_path, "508", checks=[check])

    assert out.returncode == 0, out.stdout + out.stderr
    assert "外部檢查" in out.stdout and "https://example.com/check/7" in out.stdout


def test_unreadable_log_does_not_stop_the_other_items(tmp_path):
    outside = {"name": "外部檢查", "status": "COMPLETED", "conclusion": "FAILURE",
               "detailsUrl": "https://example.com/check/7"}

    out = _run(tmp_path, "508", checks=[_check("web", 9001), _check("push", 9002), outside],
               jobs=[_job("web", 9001, "e2e"), _job("push", 9002, "npm test")],
               logs={9002: _log("push-broke", "push")})

    assert out.returncode == 1
    assert "== web（run 111、job 9001）\n失敗的步驟：e2e\n" in out.stdout
    assert "抓不到 job 9001 的 log" in out.stderr
    assert "push-broke" in out.stdout and "https://example.com/check/7" in out.stdout
    assert len(_saved(out.stdout)) == 1


def test_playwright_counts_survive_the_cut(tmp_path):
    failures = "".join(
        f"  {i}) e2e/a.e2e.ts:{i}:2 › t{i:02d} ───\n    Error: x\n    Expected: 1\n    Received: 2\n"
        for i in range(1, 16))
    out = _one_failed(tmp_path, _log(failures + "  15 failed\n  3 flaky\n  2 skipped\n  400 passed (2.9m)"))

    for count in ("15 failed", "3 flaky", "2 skipped", "400 passed (2.9m)"):
        assert count in out.stdout
    # 60 行明細、4 行計數：明細印 36 行
    assert "t09" in out.stdout and "t10" not in out.stdout
    assert "還有 24 行" in out.stdout


def test_pytest_stats_survive_the_cut(tmp_path):
    failures = "".join(f"FAILED tests/test_a.py::t{i:02d}\n" for i in range(1, 46))

    out = _one_failed(tmp_path, _log(failures + "==== 45 failed in 1.00s ===="))

    assert "45 failed in 1.00s" in out.stdout
    assert "t39" in out.stdout and "t40" not in out.stdout
    assert "還有 6 行" in out.stdout


def test_playwright_timeout_shows_the_reason(tmp_path):
    out = _one_failed(tmp_path, _log(
        "  1) e2e/a.e2e.ts:1:2 › 慢 ───\n\n"
        "    Test timeout of 30000ms exceeded.\n\n"
        "    TimeoutError: locator.click: Timeout 5000ms exceeded.\n"
        "    TypeError: x is not a function\n"
        "  1 failed"))

    for reason in ("Test timeout of 30000ms exceeded.", "TimeoutError: locator.click", "TypeError: x is not"):
        assert reason in out.stdout


def test_bom_on_the_first_line_is_removed(tmp_path):
    log = _log("first-line\nsecond-line").replace("\t2027", "\t\ufeff2027", 1)

    out = _one_failed(tmp_path, log)

    assert "first-line" in out.stdout.splitlines()
    assert "\ufeff" not in out.stdout
