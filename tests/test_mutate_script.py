import json
import subprocess
import sys
from pathlib import Path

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


def _run(tmp_path: Path, mutations: list, *command: str, cwd_option: str | None = None):
    (tmp_path / "value.txt").write_text(ORIGINAL, encoding="utf-8")
    (tmp_path / "list.json").write_text(json.dumps(mutations, ensure_ascii=False), encoding="utf-8")
    args = [sys.executable, str(ROOT / "scripts" / "mutate.py"), "list.json"]
    if cwd_option:
        args += ["--cwd", cwd_option]
    args += ["--", *(command or (sys.executable, "-c", CHECK, "value.txt"))]
    return subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)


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
