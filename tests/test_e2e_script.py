import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_A = "  跳過：甲測試 -- 原因一"
SKIP_B = "  跳過：乙測試 -- 原因二"


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


def _setup_e2e(tmp_path: Path, npx_body: str) -> tuple[list[str], dict]:
    """把 e2e.sh 與它呼叫的檔案複製到 tmp_path，npx 換成假的。回傳命令與環境。"""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("e2e.sh", "busy-warning.sh", "e2e_profile.py", "isolated-net.sh", "machine-lock.sh"):
        shutil.copy(ROOT / "scripts" / name, scripts / name)
    (tmp_path / "web" / "build").mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stub(bin_dir / "npx", npx_body)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PW_PORT": "4999",
        "TMPDIR": str(tmp_path),
        "TVL_PYTHON": sys.executable,
    }
    return ["bash", str(scripts / "e2e.sh")], env


def _run_e2e(tmp_path: Path, npx_body: str, *args: str) -> subprocess.CompletedProcess:
    command, env = _setup_e2e(tmp_path, npx_body)
    return subprocess.run([*command, *args], env=env, capture_output=True, text=True, timeout=60)


def test_repeat_prints_skip_reasons_once_then_only_differences(tmp_path):
    # 第 2 輪順序不同但內容相同，不重印；第 3 輪少了乙，只印差異
    npx = f"""
n=$(( $(cat {tmp_path}/n 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/n
case $n in
	1) printf '%s\\n' '{SKIP_A}' '{SKIP_B}' ;;
	2) printf '%s\\n' '{SKIP_B}' '{SKIP_A}' ;;
	3) printf '%s\\n' '{SKIP_A}' ;;
esac
echo
echo "  2 skipped"
echo "  5 passed (1.0s)"
"""
    out = _run_e2e(tmp_path, npx, "--repeat", "3")

    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("跳過：甲測試") == 1
    assert out.stdout.count("跳過：乙測試") == 2
    assert "少了：跳過：乙測試 -- 原因二" in out.stdout
    assert "3 輪全過" in out.stdout


REPORT = {
    "config": {"metadata": {"actualWorkers": 8}},
    "stats": {"duration": 106401.6, "expected": 2, "skipped": 1, "unexpected": 0, "flaky": 0},
    "suites": [
        {"file": "leaders.e2e.ts", "specs": [], "suites": [
            {"file": "leaders.e2e.ts", "specs": [
                {"line": 8, "title": "七項跳轉", "tests": [{"results": [{"duration": 8400}]}]},
            ]},
        ]},
        {"file": "teams.e2e.ts", "specs": [
            {"line": 140, "title": "隊徽載入成功", "tests": [{"results": [{"duration": 13000}]}]},
            {"line": 330, "title": "空狀態", "tests": [{"results": [{"duration": 0}]}]},
        ]},
    ],
}


def _profile_npx(exit_code: int) -> str:
    return f"""
[[ "$*" == *--reporter=*json* ]] || exit 3
cat > "$PLAYWRIGHT_JSON_OUTPUT_FILE" <<'JSON'
{json.dumps(REPORT, ensure_ascii=False)}
JSON
exit {exit_code}
"""


def test_profile_prints_workers_counts_slowest_and_per_file(tmp_path):
    out = _run_e2e(tmp_path, _profile_npx(0), "--profile")

    assert out.returncode == 0, out.stdout + out.stderr
    assert "實際 worker 數：8" in out.stdout
    assert "測試 3 個：2 過、1 略過、0 失敗、0 flaky" in out.stdout
    slowest = out.stdout.split("最慢的測試")[1]
    assert slowest.index("teams.e2e.ts:140 隊徽載入成功") < slowest.index("leaders.e2e.ts:8 七項跳轉")
    per_file = out.stdout.split("逐檔")[1].split("最慢的測試")[0]
    assert per_file.index("teams.e2e.ts") < per_file.index("leaders.e2e.ts")


def test_profile_still_summarises_and_fails_when_tests_fail(tmp_path):
    out = _run_e2e(tmp_path, _profile_npx(1), "--profile")

    assert out.returncode == 1
    assert "實際 worker 數：8" in out.stdout


@pytest.mark.parametrize("playwright_code, exit_code", [(0, 2), (1, 1), (137, 137)])
def test_profile_without_a_report_exits_2_only_when_playwright_passed(tmp_path, playwright_code, exit_code):
    # 假 npx 不寫報表，報表腳本讀不到檔而失敗
    out = _run_e2e(tmp_path, f"exit {playwright_code}", "--profile")

    assert out.returncode == exit_code, out.stdout + out.stderr


def test_repeat_and_profile_together_is_a_usage_error(tmp_path):
    out = _run_e2e(tmp_path, "exit 0", "--repeat", "2", "--profile")

    assert out.returncode == 2


@pytest.mark.parametrize("args", [[], ["--repeat", "2"], ["--profile"]])
def test_no_free_port_exits_2_without_running_tests(tmp_path, args):
    command, env = _setup_e2e(tmp_path, f"touch {tmp_path}/ran")
    del env["PW_PORT"]

    out = subprocess.run([*command, *args], env={**env, "TVL_PYTHON": "false"},
                         capture_output=True, text=True, timeout=60)

    assert out.returncode == 2, out.stdout + out.stderr
    assert "挑不到空的 port（false）" in out.stderr
    assert not (tmp_path / "ran").exists()


def test_missing_build_exits_2_without_running_tests(tmp_path):
    command, env = _setup_e2e(tmp_path, f"touch {tmp_path}/ran")
    (tmp_path / "web" / "build").rmdir()

    out = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)

    assert out.returncode == 2, out.stdout + out.stderr
    assert "找不到 web/build/" in out.stderr
    assert not (tmp_path / "ran").exists()


def test_repeat_exits_2_without_running_tests_when_it_cannot_keep_logs(tmp_path):
    command, env = _setup_e2e(tmp_path, f"touch {tmp_path}/ran")

    out = subprocess.run([*command, "--repeat", "1"], env={**env, "TMPDIR": str(tmp_path / "missing")},
                         capture_output=True, text=True, timeout=60)

    assert out.returncode == 2, out.stdout + out.stderr
    assert not (tmp_path / "ran").exists()


# --profile 的在 test_profile_still_summarises_and_fails_when_tests_fail
@pytest.mark.parametrize("args", [[], ["--repeat", "2"]])
def test_failing_tests_exit_1(tmp_path, args):
    out = _run_e2e(tmp_path, "echo '  1 failed'\nexit 1", *args)

    assert out.returncode == 1, out.stdout + out.stderr


def test_repeat_exits_with_the_largest_code_that_is_not_a_test_failure(tmp_path):
    # 第 1 輪測試失敗、第 2 輪被強制結束（137）、第 3 輪逾時（124）、第 4 輪全過
    npx = f"""
n=$(( $(cat {tmp_path}/n 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/n
case $n in
	1) echo '  1 failed'; exit 1 ;;
	2) kill -KILL $$ ;;
	3) exit 124 ;;
esac
echo '  1 passed'
"""
    out = _run_e2e(tmp_path, npx, "--repeat", "4")

    assert out.returncode == 137, out.stdout + out.stderr
    rounds = [line for line in out.stdout.splitlines() if "/4 輪 " in line]
    assert [line[0] for line in rounds] == ["✗", "✗", "✗", "✓"], out.stdout
    assert "結束碼 137" in rounds[1] and "結束碼 124" in rounds[2]
    assert "結束碼" not in rounds[0] + rounds[3]
    assert "3/4 輪失敗" in out.stdout


def _interfaces(text: str) -> set[str]:
    return {line.split()[1].rstrip(":") for line in text.splitlines() if line[:1].isdigit()}


def test_playwright_runs_where_host_address_changes_cannot_reach_it(tmp_path):
    # #304：主機網卡的位址一變（Wi-Fi 重連），Chromium 會中斷進行中的請求，連 localhost 也是。
    # Playwright 要跑在看不到主機網卡的 network namespace 裡，且裡面要有一張有位址的非 loopback 網卡，否則瀏覽器判成離線
    probe = "ip link set lo up && ip link add probe0 type dummy"
    if subprocess.run(["unshare", "-Urn", "sh", "-c", probe], capture_output=True).returncode != 0:
        pytest.skip("這個環境開不了 network namespace，e2e.sh 會照原樣跑")
    host = _interfaces(subprocess.run(["ip", "-o", "-4", "addr"], capture_output=True, text=True).stdout) - {"lo"}

    out = _run_e2e(tmp_path, 'ip -o -4 addr\necho "  1 passed (1.0s)"')

    assert out.returncode == 0, out.stdout + out.stderr
    seen = _interfaces(out.stdout) - {"lo"}
    assert seen, out.stdout
    assert not seen & host, out.stdout


def _record_spinners(tmp_path: Path) -> str:
    """假 npx 的片段：$PPID 是 e2e.sh，把它起的空轉程序（timeout 與底下的 bash）記下來。"""
    return f"""
for p in $(ps -o pid= --ppid $PPID); do
	args=$(ps -o args= -p $p)
	case $args in timeout*'while :'*) ;; *) continue ;; esac
	for _ in $(seq 50); do c=$(ps -o pid= --ppid $p); [ -n "$c" ] && break; sleep 0.1; done
	echo "$p ${{c//[[:space:]]/}} $args" >> {tmp_path}/spinners
done
"""


def _spinners(tmp_path: Path) -> tuple[list[str], list[int]]:
    path = tmp_path / "spinners"
    rows = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    pids = [int(pid) for row in rows for pid in row.split()[:2]]
    return rows, pids


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _assert_gone(pids: list[int], within: float) -> None:
    """等這幾個 PID 消失；沒消失就由測試收掉再失敗，不留空轉程序。"""
    deadline = time.monotonic() + within
    while any(map(_alive, pids)) and time.monotonic() < deadline:
        time.sleep(0.05)
    left = [pid for pid in pids if _alive(pid)]
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    assert not left, f"空轉程序還在：{left}"


@pytest.mark.parametrize("exit_code", [0, 1])
def test_busy_spins_during_rounds_reports_load_and_cleans_up(tmp_path, exit_code):
    npx = _record_spinners(tmp_path) + f"echo '  1 passed'\nexit {exit_code}"

    out = _run_e2e(tmp_path, npx, "--repeat", "2", "--busy", "4")

    rows, pids = _spinners(tmp_path)
    _assert_gone(pids, within=0)
    assert out.returncode == exit_code, out.stdout + out.stderr
    assert len(rows) == 8 and len(set(pids)) == 16, rows  # 每輪各起 4 個，上一輪的已經收掉
    assert all(" timeout 900 bash -c " in row for row in rows), rows
    rounds = [line for line in out.stdout.splitlines() if "/2 輪 " in line]
    assert len(rounds) == 2
    for line in rounds:
        assert re.search(r"load \d+\.\d\d → \d+\.\d\d", line), line


def test_busy_round_longer_than_the_spinner_limit_says_so(tmp_path):
    command, env = _setup_e2e(tmp_path, "sleep 3\necho '  1 passed'")

    out = subprocess.run([*command, "--repeat", "1", "--busy", "1"], env={**env, "TVL_BUSY_SECONDS": "1"},
                         capture_output=True, text=True, timeout=60)

    assert out.returncode == 0, out.stdout + out.stderr
    assert "到了 1 秒上限，後段沒有負載" in out.stdout, out.stdout


def _start_busy(tmp_path: Path, wait: str = "exec sleep 30", repeat: str = "1",
                **env_extra: str) -> tuple[subprocess.Popen, list[int]]:
    """跑不會自己結束的 --busy 2，等空轉程序起來。wait 是假 npx 等待的寫法。"""
    npx = _record_spinners(tmp_path) + f"echo x >> {tmp_path}/rounds\ntouch {tmp_path}/ready\n{wait}"
    command, env = _setup_e2e(tmp_path, npx)
    # verify.sh 在背景跑 pytest，背景工作一路繼承「忽略 SIGINT」：這裡還原成預設，中斷的測試才送得到
    proc = subprocess.Popen([*command, "--repeat", repeat, "--busy", "2"], env={**env, **env_extra},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    deadline = time.monotonic() + 30
    while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    rows, pids = _spinners(tmp_path)
    assert len(rows) == 2 and all(map(_alive, pids)), rows
    return proc, pids


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_busy_spinners_are_stopped_when_interrupted(tmp_path, sig):
    proc, pids = _start_busy(tmp_path)

    os.killpg(proc.pid, sig)
    try:
        proc.wait(timeout=20)
    finally:
        _assert_gone(pids, within=2)


def test_interrupt_stops_remaining_rounds_when_the_runner_exits_cleanly(tmp_path):
    # Playwright 自己接住 Ctrl-C 後正常結束：腳本不能接著跑下一輪
    handles_int = "sleep 30 &\ntrap 'kill $!; exit 0' INT\nwait $!"
    proc, pids = _start_busy(tmp_path, wait=handles_int, repeat="2")

    os.killpg(proc.pid, signal.SIGINT)
    try:
        assert proc.wait(timeout=20) == 130
    finally:
        _assert_gone(pids, within=2)
    assert (tmp_path / "rounds").read_text() == "x\n"


def test_busy_spinners_end_by_themselves_when_script_cannot_clean_up(tmp_path):
    proc, pids = _start_busy(tmp_path, TVL_BUSY_SECONDS="3")

    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=20)

    _assert_gone(pids, within=10)


@pytest.mark.parametrize("args", [
    ["--busy", "2"],
    ["--profile", "--busy", "2"],
    ["--repeat", "1", "--busy"],
    ["--repeat", "1", "--busy", "0"],
    ["--repeat", "1", "--busy", "x"],
])
def test_busy_usage_errors(tmp_path, args):
    out = _run_e2e(tmp_path, "exit 0", *args)

    assert out.returncode == 2, out.stdout + out.stderr
    assert "用法" in out.stderr and "--busy" in out.stderr


def test_repeat_failure_says_whether_each_page_showed_offline(tmp_path):
    # --output 後面是這一輪放失敗現場的目錄
    npx = """
mkdir -p "$4/shown" "$4/hidden" "$4/nosnap"
source='  226 |   await expect(page.getByText(/^離線中/)).toBeVisible();'
printf '%s\\n' '# Page snapshot' '      - status [ref=e16]: 離線中，資料更新至 12/28' > "$4/shown/error-context.md"
printf '%s\\n' '# Page snapshot' '      - status [ref=e16]' '# Test source' "$source" > "$4/hidden/error-context.md"
printf '%s\\n' '# Error details' '# Test source' "$source" > "$4/nosnap/error-context.md"
echo '  1 failed'
exit 1
"""
    out = _run_e2e(tmp_path, npx, "--repeat", "1")

    lines = [line.strip() for line in out.stdout.splitlines() if "「離線中」" in line]
    assert lines == [
        "頁面沒有顯示「離線中」：hidden",
        "沒有頁面快照，看不出有沒有顯示「離線中」：nosnap",
        "頁面有顯示「離線中」：shown",
    ], out.stdout


def _built(tmp_path: Path, newer: str | None) -> None:
    """建置在 1000 秒前；newer 是建置之後改過的檔，其餘原始碼都比建置舊。"""
    version = tmp_path / "web" / "build" / "_app" / "version.json"
    old = tmp_path / "web" / "src" / "old.ts"
    for path in (version, old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    now = time.time()
    os.utime(old, (now - 2000, now - 2000))
    os.utime(version, (now - 1000, now - 1000))
    if newer:
        path = tmp_path / "web" / newer
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


@pytest.mark.parametrize("newer, args, exit_code", [
    ("src/lib/a.ts", [], 0),
    ("static/logos/a.png", [], 0),
    ("src/lib/data/site.json", [], 0),
    ("src/lib/a.ts", [], 3),
    ("src/lib/a.ts", ["--repeat", "1"], 0),
])
def test_warns_when_source_is_newer_than_build(tmp_path, newer, args, exit_code):
    _built(tmp_path, newer)

    out = _run_e2e(tmp_path, f"echo ran; exit {exit_code}", *args)

    assert out.returncode == exit_code, out.stdout + out.stderr
    warnings = [line for line in out.stdout.splitlines() if "web/build/ 比原始碼舊" in line]
    assert len(warnings) == 1 and f"web/{newer}" in warnings[0], out.stdout


@pytest.mark.parametrize("newer", [None, "src/lib/data/types.d.ts", "src/lib/data/logos.json"])
def test_no_stale_build_warning_for_old_source_or_generated_files(tmp_path, newer):
    _built(tmp_path, newer)

    out = _run_e2e(tmp_path, "exit 0")

    assert out.returncode == 0, out.stdout + out.stderr
    assert "比原始碼舊" not in out.stdout + out.stderr
