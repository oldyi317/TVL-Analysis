import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from tests.test_machine_lock import _free, _held, _running, _wait_until

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "a=1\nb=2\n"
# 檔案裡還有 a=1 就過；被改壞成 a=9 時先把 mutate.py 中斷掉（給中斷那條測試用）
CHECK = (
    "import os, signal, sys; s = open(sys.argv[1]).read(); "
    "'KILL' in sys.argv and 'a=9' in s and os.kill(os.getppid(), signal.SIGTERM); "
    "sys.exit(0 if 'a=1' in s else 1)"
)
CAUGHT = {"name": "改 a", "file": "value.txt", "old": "a=1", "new": "a=9"}
SURVIVES = {"name": "改 b", "file": "value.txt", "old": "b=2", "new": "b=3"}


def _prepare(
    tmp_path: Path, mutations: list, *command: str, cwd_option: str | None = None, copy: bool = False
) -> list[str]:
    (tmp_path / "value.txt").write_text(ORIGINAL, encoding="utf-8")
    (tmp_path / "list.json").write_text(json.dumps(mutations, ensure_ascii=False), encoding="utf-8")
    args = [sys.executable, str(ROOT / "scripts" / "mutate.py"), "list.json"]
    if cwd_option:
        args += ["--cwd", cwd_option]
    if copy:
        args.append("--copy")
    args += ["--", *(command or (sys.executable, "-c", CHECK, "value.txt"))]
    return args


def _run(tmp_path: Path, mutations: list, *command: str, **options):
    args = _prepare(tmp_path, mutations, *command, **options)
    return subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=60)


def test_reports_caught_and_survived_and_restores_file(tmp_path):
    result = _run(tmp_path, [CAUGHT, SURVIVES])
    assert result.returncode == 1
    assert "✓ 抓到 改 a" in result.stdout
    assert "✗ 沒抓到 改 b" in result.stdout
    assert "1/2 抓到" in result.stdout
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_all_caught_exits_zero(tmp_path):
    result = _run(tmp_path, [CAUGHT])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1/1 抓到" in result.stdout


def test_runs_command_in_given_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    result = _run(tmp_path, [CAUGHT, SURVIVES], sys.executable, "-c", CHECK, "../value.txt", cwd_option="sub")
    assert "✗ 沒抓到 改 b" in result.stdout, result.stdout + result.stderr
    assert "1/2 抓到" in result.stdout


def test_replacement_point_must_be_unique(tmp_path):
    missing = {"name": "找不到", "file": "value.txt", "old": "c=3", "new": "c=4"}
    twice = {"name": "兩處", "file": "value.txt", "old": "=", "new": "=="}
    result = _run(tmp_path, [missing, twice, CAUGHT])
    assert result.returncode == 1
    assert "? 找不到：替換點 0 處" in result.stdout
    assert "? 兩處：替換點 2 處" in result.stdout
    assert "1/3 抓到" in result.stdout
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_stops_when_command_fails_before_any_mutation(tmp_path):
    result = _run(tmp_path, [CAUGHT], sys.executable, "-c", "import sys; sys.exit(3)")
    assert result.returncode == 2
    assert "沒改壞之前測試命令就不過" in result.stdout
    assert "抓到 改 a" not in result.stdout
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_restores_file_when_interrupted(tmp_path):
    result = _run(tmp_path, [CAUGHT], sys.executable, "-c", CHECK, "value.txt", "KILL")
    assert result.returncode not in (0, 1)
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_copy_reports_like_in_place(tmp_path):
    result = _run(tmp_path, [CAUGHT, SURVIVES], copy=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "✓ 抓到 改 a" in result.stdout
    assert "✗ 沒抓到 改 b" in result.stdout
    assert "1/2 抓到" in result.stdout


def test_copy_runs_command_in_sibling_directory(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "extra.txt").write_text("沒進版控", encoding="utf-8")
    log = tmp_path / "cwd.log"
    record = (
        "import os, sys; open(sys.argv[1], 'a').write(os.getcwd() + '\\n'); "
        "assert open('extra.txt', encoding='utf-8').read() == '沒進版控'; "
        "sys.exit(0 if 'a=1' in open('value.txt').read() else 1)"
    )
    result = _run(work, [CAUGHT], sys.executable, "-c", record, str(log), copy=True)
    assert result.returncode == 0, result.stdout + result.stderr
    ran_in = [Path(line) for line in log.read_text().splitlines()]
    assert len(ran_in) == 2
    for directory in ran_in:
        assert directory != work
        assert directory.parent == tmp_path
        assert directory.name.startswith("work-mutate-")
    assert f"在複本 {ran_in[0]} 裡跑" in result.stdout


def test_copy_leaves_original_untouched_while_mutated(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    # 在複本裡看到改壞的內容時去讀原目錄的檔：還是原文就結束碼 1（算抓到），被動過就回 0
    peek = (
        "import sys; "
        "sys.exit(0) if 'a=1' in open('value.txt').read() else "
        "sys.exit(1 if open(sys.argv[1]).read() == 'a=1\\nb=2\\n' else 0)"
    )
    result = _run(work, [CAUGHT], sys.executable, "-c", peek, str(work / "value.txt"), copy=True)
    assert "✓ 抓到 改 a" in result.stdout, result.stdout + result.stderr


def test_copy_resolves_given_directory_inside_the_copy(tmp_path):
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    check = "import os, sys; assert '-mutate-' in os.getcwd(); " + CHECK
    result = _run(work, [CAUGHT], sys.executable, "-c", check, "../value.txt", cwd_option="sub", copy=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1/1 抓到" in result.stdout


@pytest.mark.parametrize(
    ("mutations", "command", "returncode"),
    [
        ([CAUGHT], (CHECK, "value.txt"), 0),
        ([SURVIVES], (CHECK, "value.txt"), 1),
        ([CAUGHT], ("import sys; sys.exit(3)",), 2),
        ([CAUGHT], (CHECK, "value.txt", "KILL"), 143),
    ],
    ids=["全部抓到", "有沒抓到", "改壞前就不過", "被 SIGTERM 中斷"],
)
def test_copy_is_removed_afterwards(tmp_path, mutations, command, returncode):
    work = tmp_path / "work"
    work.mkdir()
    result = _run(work, mutations, sys.executable, "-c", *command, copy=True)
    assert result.returncode == returncode, result.stdout + result.stderr
    assert "在複本 " in result.stdout
    assert list(tmp_path.glob("work-mutate-*")) == []
    assert (work / "value.txt").read_text(encoding="utf-8") == ORIGINAL


# 檔案裡還有 a=1 就過；被改壞時照 argv[1] 結束（負數表示用訊號結束自己）
EXIT_WHEN_BROKEN = (
    "import os, sys; 'a=1' in open('value.txt').read() and sys.exit(0); "
    "n = int(sys.argv[1]); print('最後一行', flush=True); "
    "os.kill(os.getpid(), -n) if n < 0 else sys.exit(n)"
)


@pytest.mark.parametrize(
    ("code", "shown"),
    [(2, "結束碼 2"), (124, "結束碼 124"), (137, "結束碼 137"), (-9, "被訊號 9 結束")],
)
def test_other_exit_codes_are_not_counted_as_caught(tmp_path, code, shown):
    result = _run(tmp_path, [CAUGHT], sys.executable, "-c", EXIT_WHEN_BROKEN, str(code))
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"! 沒跑完 改 a（{shown}）：最後一行" in result.stdout
    assert "✓ 抓到" not in result.stdout
    assert "0/1 抓到，1 項沒跑完" in result.stdout
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_exit_code_one_is_caught(tmp_path):
    result = _run(tmp_path, [CAUGHT], sys.executable, "-c", EXIT_WHEN_BROKEN, "1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "✓ 抓到 改 a：最後一行" in result.stdout
    assert "沒跑完" not in result.stdout


def test_one_unfinished_mutation_fails_the_whole_run(tmp_path):
    unfinished = {"name": "跑不完", "file": "value.txt", "old": "b=2", "new": "b=9"}
    command = (
        "import sys; s = open('value.txt').read(); "
        "sys.exit(5 if 'b=9' in s else 0 if 'a=1' in s else 1)"
    )
    result = _run(tmp_path, [CAUGHT, unfinished], sys.executable, "-c", command)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "1/2 抓到，1 項沒跑完" in result.stdout


# 每跑一次就記一筆、順便抄下當下的 holder 檔，然後照 CHECK 判定
RECORD = (
    "import os, sys; from pathlib import Path; "
    "holder = Path(os.environ['MACHINE_HEAVY_LOCK'] + '.holder'); "
    "open(sys.argv[2], 'a', encoding='utf-8').write(holder.read_text(encoding='utf-8') if holder.exists() else '沒有\\n'); "
)


def _recording(tmp_path: Path, *extra: str) -> tuple[str, ...]:
    return sys.executable, "-c", RECORD + CHECK, "value.txt", str(tmp_path / "ran"), *extra


def _lock_env(**extra: str) -> dict:
    return {**os.environ, "MACHINE_HEAVY_LOCK_REPORT_SECONDS": "1", **extra}


@pytest.mark.parametrize("copy", [False, True], ids=["原地", "複本"])
def test_waits_for_the_lock_before_touching_anything(tmp_path, copy):
    env = _lock_env()
    work = tmp_path / "work"
    work.mkdir()
    args = _prepare(work, [CAUGHT], *_recording(tmp_path), copy=copy)
    with _held(env) as release, _running(tmp_path, env, *args, cwd=work) as proc:
        assert _wait_until(lambda: "在等" in proc.err()), proc.out()
        assert "在等 scripts/other.sh（目錄 /somewhere" in proc.err()
        assert _wait_until(lambda: "已經等了" in proc.err()), proc.err()
        assert not (tmp_path / "ran").exists()
        assert (work / "value.txt").read_text(encoding="utf-8") == ORIGINAL
        assert list(tmp_path.glob("work-mutate-*")) == []
        release()
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    assert "1/1 抓到" in proc.out()
    assert (tmp_path / "ran").exists()


def test_gives_up_at_the_limit_without_changing_any_file(tmp_path):
    env = _lock_env(MACHINE_HEAVY_LOCK_WAIT_SECONDS="1")
    args = _prepare(tmp_path, [CAUGHT], *_recording(tmp_path))
    before = (tmp_path / "value.txt").stat().st_mtime_ns
    with _held(env), _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == 1, proc.out() + proc.err()
    assert "等了 1 秒還拿不到機器鎖" in proc.err()
    assert not (tmp_path / "ran").exists()
    assert (tmp_path / "value.txt").stat().st_mtime_ns == before
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_holder_file_names_this_run(tmp_path):
    env = _lock_env()
    args = _prepare(tmp_path, [CAUGHT], *_recording(tmp_path))
    with _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    seen = (tmp_path / "ran").read_text(encoding="utf-8").splitlines()
    assert len(seen) == 8 and seen[:4] == seen[4:], seen
    script, directory, started, pid = seen[:4]
    assert script == "script=scripts/mutate.py"
    assert directory == f"dir={tmp_path}"
    assert datetime.fromisoformat(started.removeprefix("started=")).tzinfo
    assert pid == f"pid={proc.pid}"
    assert "機器鎖" not in proc.err()


@pytest.mark.parametrize(
    ("mutation", "extra", "returncode"),
    [(CAUGHT, (), 0), (SURVIVES, (), 1), (CAUGHT, ("KILL",), 143)],
    ids=["正常結束", "有沒抓到", "被 SIGTERM 中斷"],
)
def test_releases_the_lock_however_the_run_ends(tmp_path, mutation, extra, returncode):
    env = _lock_env()
    lock = env["MACHINE_HEAVY_LOCK"]
    args = _prepare(tmp_path, [mutation], *_recording(tmp_path, *extra))
    with _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == returncode, proc.out() + proc.err()
    assert f"pid={proc.pid}\n" in (tmp_path / "ran").read_text(encoding="utf-8")
    assert _wait_until(lambda: _free(lock) and not Path(f"{lock}.holder").exists())
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == ORIGINAL


def test_skip_variable_runs_without_queueing(tmp_path):
    env = _lock_env(MACHINE_HEAVY_LOCK_SKIP="1", MACHINE_HEAVY_LOCK_WAIT_SECONDS="1")
    args = _prepare(tmp_path, [CAUGHT])
    with _held(env), _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    assert "設了 MACHINE_HEAVY_LOCK_SKIP，這一輪沒有排隊拿機器鎖" in proc.err()


def test_does_not_wait_for_a_flock_wrapped_around_it(tmp_path):
    env = _lock_env(MACHINE_HEAVY_LOCK_WAIT_SECONDS="3")
    args = _prepare(tmp_path, [CAUGHT])
    with _running(tmp_path, env, "flock", env["MACHINE_HEAVY_LOCK"], *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    assert "外面包的 flock 已經拿著機器鎖，不再排隊" in proc.err()


def test_does_not_wait_for_the_script_that_already_holds_the_lock(tmp_path):
    env = _lock_env(MACHINE_HEAVY_LOCK_WAIT_SECONDS="3")
    outer = tmp_path / "outer.sh"
    outer.write_text(
        f'set -euo pipefail\n. "{ROOT}/scripts/machine-lock.sh"\nmachine_lock scripts/outer.sh "$PWD"\n'
        'rc=0\n"$@" || rc=$?\nexit "$rc"\n',
        encoding="utf-8",
    )
    args = _prepare(tmp_path, [CAUGHT])
    with _running(tmp_path, env, "bash", str(outer), *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    assert "上層已經拿著機器鎖，不再排隊" in proc.err()


def test_a_run_inside_the_test_command_still_goes_through_the_queue_logic(tmp_path):
    env = _lock_env(MACHINE_HEAVY_LOCK_WAIT_SECONDS="3")
    inner = tmp_path / "inner"
    inner.mkdir()
    inner_args = _prepare(inner, [CAUGHT])
    nest = (
        "import subprocess, sys; "
        f"r = subprocess.run({inner_args!r}, cwd={str(inner)!r}, capture_output=True, text=True); "
        f"open({str(tmp_path / 'inner.err')!r}, 'a', encoding='utf-8').write(r.stderr); "
        "r.returncode and sys.exit(7); "
    )
    args = _prepare(tmp_path, [CAUGHT], sys.executable, "-c", nest + CHECK, "value.txt")
    with _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=60) == 0, proc.out() + proc.err()
    assert (tmp_path / "inner.err").read_text(encoding="utf-8").count("上層已經拿著機器鎖，不再排隊") == 2


def test_a_marker_left_by_another_process_does_not_skip_the_queue(tmp_path):
    env = _lock_env(MACHINE_HEAVY_LOCK_WAIT_SECONDS="1", MUTATE_MACHINE_LOCK_PID="1")
    args = _prepare(tmp_path, [CAUGHT], *_recording(tmp_path))
    with _held(env), _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=30) == 1, proc.out() + proc.err()
    assert "等了 1 秒還拿不到機器鎖" in proc.err()
    assert not (tmp_path / "ran").exists()


def test_a_bad_list_fails_without_queueing(tmp_path):
    env = _lock_env()
    args = _prepare(tmp_path, [CAUGHT])
    (tmp_path / "list.json").write_text("[", encoding="utf-8")
    with _held(env), _running(tmp_path, env, *args, cwd=tmp_path) as proc:
        assert proc.wait(timeout=10) == 1, proc.out() + proc.err()
    assert "JSONDecodeError" in proc.err()
    assert "機器鎖" not in proc.err()


def test_stops_if_the_lock_library_cannot_be_loaded(tmp_path):
    alone = tmp_path / "mutate.py"
    alone.write_text((ROOT / "scripts" / "mutate.py").read_text(encoding="utf-8"), encoding="utf-8")
    args = _prepare(tmp_path, [CAUGHT], *_recording(tmp_path))
    args[1] = str(alone)
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (tmp_path / "ran").exists()
