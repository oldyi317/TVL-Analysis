from datetime import datetime
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "daily_update.sh"
BACKUP_SCRIPT = ROOT / "scripts" / "backup_update.sh"
DB = "data/db/tvl_database.db"
BACKFILLED = "::error::過去 24 小時沒有被準時觸發：資料已由這次備援排程補上"

# 替身 Python：帶 -m 的呼叫記下模組名、參數與當下的 UTC 偏移；不帶參數的呼叫是腳本在算資料庫雜湊
FAKE_PYTHON = """#!/usr/bin/env bash
if [ $# -eq 0 ]; then
    sha256sum data/db/tvl_database.db | cut -d' ' -f1
    exit 0
fi
module=$2
shift
echo "$(date +%z) $*" >> "$CALLS"
if [ "$module" = "${FAKE_CHANGES_DB_ON:-}" ]; then echo changed >> data/db/tvl_database.db; fi
case " ${FAKE_FAILS_ON:-} " in *" $module "*) exit 1 ;; esac
"""

# 替身 gh：記下參數；參數含 FAKE_GH_FAILS_ON 的那次呼叫回失敗
FAKE_GH = """#!/usr/bin/env bash
echo "$*" >> {log}
if [ -n "${{FAKE_GH_FAILS_ON:-}}" ] && [[ "$*" == *"$FAKE_GH_FAILS_ON"* ]]; then exit 1; fi
"""

DEPLOY_THEN_CI = ["workflow run pages.yml --ref main", "workflow run ci.yml --ref main"]

FULL_UPDATE_STEPS = [
    "src.etl.schedule_crawler",
    "src.etl.crawler",
    "src.etl.db_loader",
    "src.etl.match_crawler",
    "src.etl.match_stats_writer",
    "src.models.predict",
]


def _executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def repo(tmp_path):
    """臨時 git repo（含 bare origin）裡放一份腳本與假資料庫，git 是真的，Python 與 gh 是替身。"""
    work = tmp_path / "work"
    origin = tmp_path / "origin.git"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(bin_dir / "python", FAKE_PYTHON)
    _executable(bin_dir / "gh", FAKE_GH.format(log=tmp_path / "gh.log"))

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GH_TOKEN", "DRY_RUN", "TZ", "MODE", "TARGET_DATE"}
    }
    env.update(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        PYTHON=str(bin_dir / "python"),
        CALLS=str(tmp_path / "calls.log"),
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_SYSTEM=os.devnull,
    )

    def git(*args, cwd=work):
        result = subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True)
        return result.stdout.strip()

    (work / "scripts").mkdir(parents=True)
    (work / "scripts" / "daily_update.sh").write_bytes(SCRIPT.read_bytes())
    (work / "scripts" / "backup_update.sh").write_bytes(BACKUP_SCRIPT.read_bytes())
    (work / DB).parent.mkdir(parents=True)
    (work / DB).write_text("original\n", encoding="utf-8")
    git("init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    git("init", "-b", "main")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-m", "init")
    git("remote", "add", "origin", str(origin))
    git("push", "-u", "origin", "main")

    def _run(script: str, **extra_env):
        return subprocess.run(
            ["bash", script],
            cwd=work, env={**env, **extra_env}, capture_output=True, text=True, timeout=60,
        )

    def run(**extra_env):
        return _run("scripts/daily_update.sh", **extra_env)

    def run_backup(**extra_env):
        return _run("scripts/backup_update.sh", **extra_env)

    def calls():
        log = tmp_path / "calls.log"
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return [tuple(line.split(" ", 1)) for line in lines]

    return SimpleNamespace(
        work=work, origin=origin, git=git, run=run, run_backup=run_backup, calls=calls, gh_log=tmp_path / "gh.log"
    )


@pytest.mark.parametrize("extra_env", [{}, {"MODE": "full"}])
def test_full_update_runs_schedule_roster_scores_box_scores_predictions_in_order(repo, extra_env):
    result = repo.run(**extra_env)

    assert result.returncode == 0, result.stderr
    assert [module for _, module in repo.calls()] == FULL_UPDATE_STEPS


def test_steps_see_taipei_time_when_system_timezone_is_utc(repo):
    result = repo.run(TZ="UTC")

    assert result.returncode == 0, result.stderr
    assert [offset for offset, _ in repo.calls()] == ["+0800"] * len(FULL_UPDATE_STEPS)


def test_changed_db_is_committed_pushed_and_triggers_site_build_then_ci(repo):
    result = repo.run(FAKE_CHANGES_DB_ON="src.etl.match_crawler", GH_TOKEN="token")

    assert result.returncode == 0, result.stderr
    assert repo.git("rev-list", "--count", "HEAD") == "2"
    assert repo.git("show", "--name-only", "--format=", "HEAD") == DB
    assert repo.git("rev-parse", "main", cwd=repo.origin) == repo.git("rev-parse", "HEAD")
    assert repo.gh_log.read_text(encoding="utf-8").splitlines() == DEPLOY_THEN_CI


def test_ci_start_failure_does_not_fail_the_update(repo):
    result = repo.run(FAKE_CHANGES_DB_ON="src.etl.match_crawler", GH_TOKEN="token", FAKE_GH_FAILS_ON="ci.yml")

    assert result.returncode == 0, result.stderr
    assert repo.gh_log.read_text(encoding="utf-8").splitlines() == DEPLOY_THEN_CI
    assert "啟動 ci.yml 失敗" in result.stderr


def test_site_build_start_failure_still_fails_the_update(repo):
    result = repo.run(FAKE_CHANGES_DB_ON="src.etl.match_crawler", GH_TOKEN="token", FAKE_GH_FAILS_ON="pages.yml")

    assert result.returncode != 0
    assert repo.gh_log.read_text(encoding="utf-8").splitlines() == DEPLOY_THEN_CI[:1]


def test_changed_db_without_token_starts_no_workflow(repo):
    result = repo.run(FAKE_CHANGES_DB_ON="src.etl.match_crawler")

    assert result.returncode == 0, result.stderr
    assert repo.git("rev-list", "--count", "main", cwd=repo.origin) == "2"
    assert not repo.gh_log.exists()


def _assert_nothing_committed(repo):
    assert repo.git("rev-list", "--count", "HEAD") == "1"
    assert repo.git("rev-list", "--count", "main", cwd=repo.origin) == "1"
    assert not repo.gh_log.exists()


def test_score_step_failure_fails_the_run_without_commit(repo):
    # 前面的步驟已經改了資料庫：少了「失敗就停」，這些變更會被 commit
    result = repo.run(
        FAKE_CHANGES_DB_ON="src.etl.schedule_crawler", FAKE_FAILS_ON="src.etl.match_crawler", GH_TOKEN="token"
    )

    assert result.returncode != 0
    _assert_nothing_committed(repo)


def test_dry_run_with_changes_restores_db_without_commit(repo):
    result = repo.run(FAKE_CHANGES_DB_ON="src.etl.match_crawler", DRY_RUN="1", GH_TOKEN="token")

    assert result.returncode == 0, result.stderr
    _assert_nothing_committed(repo)
    assert (repo.work / DB).read_text(encoding="utf-8") == "original\n"
    assert repo.git("status", "--porcelain") == ""


def test_unchanged_db_ends_without_commit(repo):
    result = repo.run(GH_TOKEN="token")

    assert result.returncode == 0, result.stderr
    _assert_nothing_committed(repo)


def _tz_with_different_date_from_taipei() -> str:
    taipei_today = datetime.now(ZoneInfo("Asia/Taipei")).date()
    return next(
        tz for tz in ("Etc/GMT+12", "Etc/GMT-14")
        if datetime.now(ZoneInfo(tz)).date() != taipei_today
    )


def test_slim_mode_runs_three_steps_with_taipei_today(repo):
    before = datetime.now(ZoneInfo("Asia/Taipei")).date().isoformat()
    result = repo.run(MODE="slim", TZ=_tz_with_different_date_from_taipei())
    after = datetime.now(ZoneInfo("Asia/Taipei")).date().isoformat()

    assert result.returncode == 0, result.stderr
    calls = repo.calls()
    assert [offset for offset, _ in calls] == ["+0800", "+0800", "+0800"]
    assert [cmd for _, cmd in calls[1:]] == [
        "src.etl.match_stats_writer",
        "src.models.predict",
    ]
    assert calls[0][1] in {
        f"src.etl.match_crawler --date {before}",
        f"src.etl.match_crawler --date {after}",
    }


def test_slim_mode_uses_explicit_target_date(repo):
    result = repo.run(MODE="slim", TARGET_DATE="2026-11-15", TZ="UTC")

    assert result.returncode == 0, result.stderr
    assert [cmd for _, cmd in repo.calls()] == [
        "src.etl.match_crawler --date 2026-11-15",
        "src.etl.match_stats_writer",
        "src.models.predict",
    ]


def test_slim_mode_score_step_failure_fails_without_commit(repo):
    result = repo.run(
        MODE="slim",
        TARGET_DATE="2026-11-15",
        FAKE_CHANGES_DB_ON="src.etl.match_crawler",
        FAKE_FAILS_ON="src.etl.match_crawler",
        GH_TOKEN="token",
    )

    assert result.returncode != 0
    assert [cmd for _, cmd in repo.calls()] == ["src.etl.match_crawler --date 2026-11-15"]
    _assert_nothing_committed(repo)


def test_slim_mode_dry_run_restores_db_without_commit(repo):
    result = repo.run(
        MODE="slim",
        TARGET_DATE="2026-11-15",
        FAKE_CHANGES_DB_ON="src.etl.match_crawler",
        DRY_RUN="1",
        GH_TOKEN="token",
    )

    assert result.returncode == 0, result.stderr
    _assert_nothing_committed(repo)
    assert (repo.work / DB).read_text(encoding="utf-8") == "original\n"
    assert repo.git("status", "--porcelain") == ""


def test_unknown_mode_fails_without_running_steps(repo):
    result = repo.run(MODE="invalid")

    assert result.returncode != 0
    assert repo.calls() == []
    _assert_nothing_committed(repo)


def test_backup_skips_update_when_already_triggered_in_window(repo):
    result = repo.run_backup()

    assert result.returncode == 0, result.stderr
    assert [module for _, module in repo.calls()] == ["src.utils.backup_schedule"]
    _assert_nothing_committed(repo)


def test_backup_backfills_commits_deploys_and_fails_when_db_changed(repo):
    result = repo.run_backup(
        FAKE_FAILS_ON="src.utils.backup_schedule",
        FAKE_CHANGES_DB_ON="src.etl.match_crawler",
        GH_TOKEN="token",
    )

    assert result.returncode == 1
    assert BACKFILLED in result.stdout
    assert [module for _, module in repo.calls()] == ["src.utils.backup_schedule", *FULL_UPDATE_STEPS]
    assert repo.git("rev-list", "--count", "HEAD") == "2"
    assert repo.git("show", "--name-only", "--format=", "HEAD") == DB
    assert repo.git("rev-parse", "main", cwd=repo.origin) == repo.git("rev-parse", "HEAD")
    assert repo.gh_log.read_text(encoding="utf-8").splitlines() == DEPLOY_THEN_CI


def test_backup_backfills_and_fails_without_commit_when_db_unchanged(repo):
    result = repo.run_backup(FAKE_FAILS_ON="src.utils.backup_schedule", GH_TOKEN="token")

    assert result.returncode == 1
    assert BACKFILLED in result.stdout
    _assert_nothing_committed(repo)


def test_backup_update_failure_reports_missed_trigger_and_failed_backfill_without_commit(repo):
    result = repo.run_backup(
        FAKE_FAILS_ON="src.utils.backup_schedule src.etl.match_crawler",
        FAKE_CHANGES_DB_ON="src.etl.schedule_crawler",
    )

    assert result.returncode == 1
    assert "::error::過去 24 小時沒有被準時觸發，這次備援排程的補跑也失敗，資料沒有補上" in result.stdout
    assert BACKFILLED not in result.stdout
    _assert_nothing_committed(repo)


def test_backup_runs_full_update_even_when_mode_is_slim(repo):
    result = repo.run_backup(MODE="slim", FAKE_FAILS_ON="src.utils.backup_schedule")

    assert result.returncode == 1
    assert [module for _, module in repo.calls()] == ["src.utils.backup_schedule", *FULL_UPDATE_STEPS]
