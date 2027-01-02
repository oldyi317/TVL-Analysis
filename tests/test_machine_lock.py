import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest

from tests.test_e2e_script import _stub

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("verify.sh", "e2e.sh", "isolated-net.sh", "machine-lock.sh")


def _setup(tmp_path: Path) -> dict:
    """把腳本複製到假 repo，外部工具全換成記一筆就成功的假執行檔。回傳環境。"""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in SCRIPTS:
        shutil.copy(ROOT / "scripts" / name, scripts / name)
    # 真的那支每次量 1 秒 CPU，和鎖無關
    _stub(scripts / "busy-warning.sh", "exit 0")
    for directory in ("web/build", "push/node_modules", "score/node_modules"):
        (tmp_path / directory).mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("actionlint", "shellcheck", "npm", "npx", "python"):
        _stub(bin_dir / name, f'echo "{name} $*" >> {tmp_path}/calls')
    return {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PW_PORT": "4999",
        "TMPDIR": str(tmp_path),
        "TVL_PYTHON": str(bin_dir / "python"),
    }


def _free(lock: str) -> bool:
    return subprocess.run(["flock", "-n", lock, "true"]).returncode == 0


def _wait_until(condition, within: float = 10) -> bool:
    deadline = time.monotonic() + within
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@contextmanager
def _held(env: dict, holder: str | None = "scripts/other.sh"):
    """別的程序拿著鎖；holder 給腳本名就寫一份合法的 holder 檔。yield 的函式放開鎖。"""
    lock = env["MACHINE_HEAVY_LOCK"]
    proc = subprocess.Popen(["flock", lock, "cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)

    def release() -> None:
        proc.stdin.close()
        proc.wait(timeout=10)

    try:
        assert _wait_until(lambda: not _free(lock))
        if holder:
            Path(f"{lock}.holder").write_text(
                f"script={holder}\ndir=/somewhere\nstarted=2026-12-28T16:40:12+08:00\npid={proc.pid}\n",
                encoding="utf-8",
            )
        yield release
    finally:
        release()


@contextmanager
def _running(tmp_path: Path, env: dict, *command: str, **popen):
    """背景跑一條命令，stdout 與 stderr 寫到檔；離開時還沒結束就收掉。"""
    out, err = tmp_path / "out", tmp_path / "err"
    with out.open("w") as o, err.open("w") as e:
        proc = subprocess.Popen(command, env=env, stdout=o, stderr=e, start_new_session=True, **popen)
    proc.out = lambda: out.read_text(encoding="utf-8")
    proc.err = lambda: err.read_text(encoding="utf-8")
    try:
        yield proc
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
            proc.wait()


def _script(tmp_path: Path, name: str) -> tuple[str, str]:
    return "bash", str(tmp_path / "scripts" / name)


def test_verify_waits_for_the_lock_before_any_check(tmp_path):
    env = _setup(tmp_path)
    with _held(env) as release, _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        assert _wait_until(lambda: "在等" in proc.err()), proc.out()
        assert "在等 scripts/other.sh（目錄 /somewhere，2026-12-28T16:40:12+08:00 開始，pid " in proc.err()
        assert not (tmp_path / "calls").exists()
        release()
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    assert "收工全過" in proc.out()
    assert (tmp_path / "calls").exists()


# 預設的 60 秒間隔沒有測試釘住：要真的等一分鐘才測得到
def test_waiting_reports_how_long_at_every_interval(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_REPORT_SECONDS": "1"}
    with _held(env) as release, _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        assert _wait_until(lambda: proc.err().count("已經等了") >= 2), proc.err()
        assert "已經等了 1 秒，還在等 scripts/other.sh（目錄 /somewhere" in proc.err()
        release()
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
        assert "秒拿到機器鎖" in proc.err()


def test_default_wait_limit_is_thirty_minutes(tmp_path):
    env = _setup(tmp_path)
    with _held(env), _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        assert _wait_until(lambda: "在等" in proc.err()), proc.out()
        assert "最多等 1800 秒（MACHINE_HEAVY_LOCK_WAIT_SECONDS 可調）" in proc.err()


def test_gives_up_at_the_limit_without_running_any_check(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_WAIT_SECONDS": "2", "MACHINE_HEAVY_LOCK_REPORT_SECONDS": "1"}
    with _held(env), _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        began = time.monotonic()
        assert proc.wait(timeout=10) == 1, proc.out() + proc.err()
        assert time.monotonic() - began >= 1.5
    assert f"等了 2 秒還拿不到機器鎖 {env['MACHINE_HEAVY_LOCK']}，沒有開始。還在等 scripts/other.sh（" in proc.err()
    assert "上限用 MACHINE_HEAVY_LOCK_WAIT_SECONDS 調" in proc.err()
    assert proc.err().count("已經等了") == 1
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("value", ["abc", "-1", "1.5", "a[$(touch pwned)]"])
def test_a_limit_that_is_not_a_non_negative_integer_stops_the_run(tmp_path, value):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_WAIT_SECONDS": value}
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "MACHINE_HEAVY_LOCK_WAIT_SECONDS 要是非負整數" in out.stderr and "沒有開始" in out.stderr
    assert not (tmp_path / "calls").exists()
    assert not (tmp_path / "pwned").exists()


def test_a_report_interval_of_zero_stops_the_run(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_REPORT_SECONDS": "0"}
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "MACHINE_HEAVY_LOCK_REPORT_SECONDS 要是正整數" in out.stderr
    assert not (tmp_path / "calls").exists()


def test_holder_file_names_this_run(tmp_path):
    env = _setup(tmp_path)
    _stub(tmp_path / "bin" / "actionlint", f"cat {env['MACHINE_HEAVY_LOCK']}.holder > {tmp_path}/seen")
    with _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    script, directory, started, pid = (tmp_path / "seen").read_text(encoding="utf-8").splitlines()
    assert script == "script=scripts/verify.sh"
    assert directory == f"dir={tmp_path}"
    assert datetime.fromisoformat(started.removeprefix("started=")).tzinfo
    assert pid == f"pid={proc.pid}"
    assert "機器鎖" not in proc.err()


@pytest.mark.parametrize("how", ["ok", "fail", signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_lock_is_released_and_holder_removed_however_the_run_ends(tmp_path, how):
    env = _setup(tmp_path)
    lock = env["MACHINE_HEAVY_LOCK"]
    interrupted = how not in ("ok", "fail")
    body = f"touch {tmp_path}/ready\n" + ("exec sleep 30" if interrupted else f"exit {int(how == 'fail')}")
    _stub(tmp_path / "bin" / "actionlint", body)
    # 背景跑的 pytest 一路繼承「忽略 SIGINT」，這裡還原才送得到
    restore = lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)  # noqa: E731
    with _running(tmp_path, env, *_script(tmp_path, "verify.sh"), preexec_fn=restore) as proc:
        if interrupted:
            assert _wait_until((tmp_path / "ready").exists), proc.err()
            assert not _free(lock)
            # Ctrl-C 與 timeout 送整個 process group；SIGKILL 只殺腳本本身
            (os.kill if how == signal.SIGKILL else os.killpg)(proc.pid, how)
        code = proc.wait(timeout=30)
        assert (code == 0) == (how == "ok"), proc.out() + proc.err()
        assert _wait_until(lambda: _free(lock) and not Path(f"{lock}.holder").exists(), within=3)
        if how == signal.SIGKILL:
            os.killpg(proc.pid, signal.SIGKILL)


def test_a_leftover_child_does_not_keep_the_lock(tmp_path):
    env = _setup(tmp_path)
    lock = env["MACHINE_HEAVY_LOCK"]
    # 當作沒被收掉的 preview：腳本結束後還活著，開著它繼承到的每個 fd
    _stub(tmp_path / "bin" / "actionlint", f"sleep 30 > /dev/null 2>&1 &\necho $! > {tmp_path}/leftover")
    with _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        try:
            assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
            assert _wait_until(lambda: _free(lock), within=3)
            os.kill(int((tmp_path / "leftover").read_text()), 0)
        finally:
            os.kill(int((tmp_path / "leftover").read_text()), signal.SIGKILL)


def test_total_seconds_leave_out_the_time_spent_waiting(tmp_path):
    env = _setup(tmp_path)
    with _held(env) as release, _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        assert _wait_until(lambda: "在等" in proc.err()), proc.out()
        time.sleep(6)
        release()
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    waited = int(re.search(r"等了 (\d+) 秒拿到機器鎖", proc.err())[1])
    assert waited >= 5
    assert int(re.search(r"共 (\d+)s", proc.out())[1]) < waited


@pytest.mark.parametrize(
    ("args", "takes_it"),
    [
        ((), True),
        (("--workers=4",), True),
        (("--workers", "4"), True),
        (("--retries", "0"), True),
        (("--project", "chromium"), True),
        (("--profile",), True),
        (("--repeat", "1"), True),
        (("--repeat", "1", "e2e/x.e2e.ts"), True),
        (("smoke",), True),
        (("e2e/smoke.e2e.ts",), False),
        (("e2e/offline",), False),
        (("smoke.e2e.ts",), False),
        (("smoke.e2e.ts:42",), False),
        (("-g", "名稱"), False),
        (("--grep", "名稱"), False),
        (("--grep=名稱",), False),
        (("--profile", "e2e/x.e2e.ts"), False),
    ],
)
def test_e2e_takes_the_lock_only_for_a_whole_suite_or_repeat(tmp_path, args, takes_it):
    env = _setup(tmp_path)
    _stub(tmp_path / "bin" / "npx", f"cat {env['MACHINE_HEAVY_LOCK']}.holder > {tmp_path}/seen\necho '  1 passed'")
    # e2e_profile.py 換掉：這裡只看拿不拿鎖
    (tmp_path / "scripts" / "e2e_profile.py").write_text("", encoding="utf-8")
    out = subprocess.run([*_script(tmp_path, "e2e.sh"), *args], env={**env, "TVL_PYTHON": sys.executable},
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    seen = (tmp_path / "seen").read_text(encoding="utf-8")
    assert ("script=scripts/e2e.sh\n" in seen) is takes_it, seen


def test_the_e2e_inside_verify_does_not_wait_again(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_WAIT_SECONDS": "1"}
    with _running(tmp_path, env, *_script(tmp_path, "verify.sh")) as proc:
        assert proc.wait(timeout=30) == 0, proc.out() + proc.err()
    (log,) = tmp_path.glob("tvl-verify.*/e2e.log")
    assert "上層已經拿著機器鎖，不再排隊" in log.read_text(encoding="utf-8")


def test_a_caller_that_reads_to_the_end_before_reaping_is_not_stuck(tmp_path):
    # subprocess.run 先讀到輸出結束才回收子程序，這段期間腳本是殭屍
    env = _setup(tmp_path)
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert _free(env["MACHINE_HEAVY_LOCK"])
    assert not Path(f"{env['MACHINE_HEAVY_LOCK']}.holder").exists()


def test_verify_wrapped_in_flock_on_the_same_lock_still_runs(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_WAIT_SECONDS": "1"}
    lock = env["MACHINE_HEAVY_LOCK"]
    out = subprocess.run(["flock", lock, *_script(tmp_path, "verify.sh")], env=env,
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "外面包的 flock 已經拿著機器鎖，不再排隊" in out.stderr
    assert "被拿著" not in out.stderr
    assert _wait_until(lambda: _free(lock) and not Path(f"{lock}.holder").exists(), within=3)


def test_holding_the_lock_file_open_without_the_lock_still_waits(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_WAIT_SECONDS": "1"}
    with _held(env):
        out = subprocess.run(["bash", "-c", 'exec 9>>"$MACHINE_HEAVY_LOCK"; exec bash "$0"',
                              str(tmp_path / "scripts" / "verify.sh")], env=env,
                             capture_output=True, text=True, timeout=30)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "等了 1 秒還拿不到機器鎖" in out.stderr


def test_skip_runs_straight_through_a_held_lock_and_says_so(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_SKIP": "1", "MACHINE_HEAVY_LOCK_WAIT_SECONDS": "1"}
    with _held(env):
        out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "設了 MACHINE_HEAVY_LOCK_SKIP，這一輪沒有排隊拿機器鎖" in out.stderr
    assert "被拿著" not in out.stderr


def test_missing_lock_directory_is_created(tmp_path):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK": str(tmp_path / "not" / "yet" / "heavy.lock")}
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (tmp_path / "not" / "yet" / "heavy.lock").exists()


def _without_flock(tmp_path: Path, env: dict) -> dict:
    """PATH 上什麼都有，就是沒有 flock。"""
    only = tmp_path / "only"
    only.mkdir()
    for name in ("bash", "dirname", "mkdir", "mktemp", "date", "grep", "sed", "tail", "cat", "env", "rm", "sleep"):
        (only / name).symlink_to(shutil.which(name))
    return {**env, "PATH": f"{tmp_path / 'bin'}:{only}"}


def test_no_flock_on_path_stops_the_run(tmp_path):
    env = _without_flock(tmp_path, _setup(tmp_path))
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "找不到 flock" in out.stderr and "沒有開始" in out.stderr
    assert not (tmp_path / "calls").exists()


def test_a_lock_that_cannot_be_opened_stops_the_run(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK": str(locked / "heavy.lock")}
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "拿不到機器鎖，沒有開始" in out.stderr and "flock: " in out.stderr
    assert not (tmp_path / "calls").exists()


def test_a_lock_directory_that_cannot_be_made_stops_the_run(tmp_path):
    (tmp_path / "file").write_text("", encoding="utf-8")
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK": str(tmp_path / "file" / "heavy.lock")}
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "建不出鎖檔的目錄" in out.stderr and "沒有開始" in out.stderr
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize(
    "text",
    [
        "script=scripts/old.sh\ndir=/x\nstarted=2026-12-28T16:40:12+08:00\npid=999999999\n",
        "no equals sign\n$(touch pwned)\npid=$(touch pwned)\nscript=`touch pwned`\n",
        "pid=a[$(touch pwned)]\n=nokey\n",
        "",
        None,
    ],
)
def test_a_holder_file_that_cannot_be_trusted_is_reported_as_unknown(tmp_path, text):
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_WAIT_SECONDS": "0"}
    with _held(env, holder=None):
        if text is not None:
            Path(f"{env['MACHINE_HEAVY_LOCK']}.holder").write_text(text, encoding="utf-8")
        out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, cwd=tmp_path,
                             capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "被拿著，拿著的程序沒有留下是誰；最多等 0 秒" in out.stderr, out.stderr
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_interrupting_the_wait_leaves_nothing_queued(tmp_path, sig):
    env = _setup(tmp_path)
    restore = lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)  # noqa: E731
    with _held(env), _running(tmp_path, env, *_script(tmp_path, "verify.sh"), preexec_fn=restore) as proc:
        assert _wait_until(lambda: "在等" in proc.err()), proc.out()
        os.killpg(proc.pid, sig)
        assert proc.wait(timeout=10) != 0
        left = lambda: subprocess.run(["pgrep", "-s", str(proc.pid)], capture_output=True, text=True).stdout.split()
        gone = _wait_until(lambda: not left(), within=3)
        if not gone:
            os.killpg(proc.pid, signal.SIGKILL)
        assert gone, "被中斷後還有程序在排隊"
        assert not (tmp_path / "calls").exists()


def test_a_holder_file_that_cannot_be_written_stops_the_run(tmp_path):
    env = _setup(tmp_path)
    Path(f"{env['MACHINE_HEAVY_LOCK']}.holder").mkdir()
    out = subprocess.run(_script(tmp_path, "verify.sh"), env=env, capture_output=True, text=True, timeout=10)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "寫不了" in out.stderr and "沒有開始" in out.stderr
    assert not (tmp_path / "calls").exists()


def test_verify_sw_removal_queues_and_holds_the_lock_while_building(tmp_path):
    # 這支開著 set -e，排隊的每一步都不能讓它半路退出
    env = {**_setup(tmp_path), "MACHINE_HEAVY_LOCK_REPORT_SECONDS": "1"}
    shutil.copy(ROOT / "scripts" / "verify-sw-removal.sh", tmp_path / "scripts")
    _stub(tmp_path / "bin" / "npm", f"cat {env['MACHINE_HEAVY_LOCK']}.holder > {tmp_path}/seen\nexit 1")
    command = _script(tmp_path, "verify-sw-removal.sh")
    with _held(env) as release, _running(tmp_path, env, *command) as proc:
        assert _wait_until(lambda: "已經等了" in proc.err()), proc.err()
        assert not (tmp_path / "seen").exists()
        release()
        assert proc.wait(timeout=30) == 1, proc.out() + proc.err()
    assert "秒拿到機器鎖" in proc.err()
    seen = (tmp_path / "seen").read_text(encoding="utf-8")
    assert f"script=scripts/verify-sw-removal.sh\ndir={tmp_path}\n" in seen


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_the_lock_stays_while_the_script_carries_on_after_a_signal(tmp_path, sig):
    env = _setup(tmp_path)
    lock = env["MACHINE_HEAVY_LOCK"]
    carries_on = tmp_path / "carries_on.sh"
    carries_on.write_text(
        '. "$(dirname "$0")/scripts/machine-lock.sh"\n'
        'machine_lock scripts/carries_on.sh /somewhere\n'
        'trap \'touch "$1/caught"\' INT TERM HUP\n'
        'touch "$1/ready"\n'
        'while [ ! -e "$1/go" ]; do sleep 0.1; done\n',
        encoding="utf-8",
    )
    restore = lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)  # noqa: E731
    with _running(tmp_path, env, "bash", str(carries_on), str(tmp_path), preexec_fn=restore) as proc:
        assert _wait_until((tmp_path / "ready").exists), proc.err()
        os.killpg(proc.pid, sig)
        assert _wait_until((tmp_path / "caught").exists), proc.err()
        time.sleep(0.5)
        assert proc.poll() is None
        assert not _free(lock) and Path(f"{lock}.holder").exists()
        (tmp_path / "go").touch()
        assert proc.wait(timeout=30) == 0, proc.err()
    assert _wait_until(lambda: _free(lock) and not Path(f"{lock}.holder").exists(), within=3)


def test_a_finished_run_does_not_remove_the_next_runs_holder_file(tmp_path):
    env = _setup(tmp_path)
    lock = env["MACHINE_HEAVY_LOCK"]
    once = tmp_path / "once.sh"
    once.write_text(
        '. "$(dirname "$0")/scripts/machine-lock.sh"\n'
        'machine_lock "$1" /somewhere\n'
        'echo "$$" > "$2.pid"\n'
        'sleep "$3"\n'
        'cat "$MACHINE_HEAVY_LOCK.holder" > "$2"\n',
        encoding="utf-8",
    )
    both = f'bash {once} scripts/a.sh {tmp_path}/a 0; bash {once} scripts/b.sh {tmp_path}/b 1'
    out = subprocess.run(["flock", lock, "bash", "-c", both], env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stderr.count("外面包的 flock 已經拿著機器鎖") == 2
    script, directory, _, pid = (tmp_path / "b").read_text(encoding="utf-8").splitlines()
    assert (script, directory) == ("script=scripts/b.sh", "dir=/somewhere")
    assert pid == f"pid={(tmp_path / 'b.pid').read_text().strip()}"
