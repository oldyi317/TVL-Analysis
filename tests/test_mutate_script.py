import json
import subprocess
import sys
from pathlib import Path

import pytest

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


def _run(tmp_path: Path, mutations: list, *command: str, cwd_option: str | None = None, copy: bool = False):
    (tmp_path / "value.txt").write_text(ORIGINAL, encoding="utf-8")
    (tmp_path / "list.json").write_text(json.dumps(mutations, ensure_ascii=False), encoding="utf-8")
    args = [sys.executable, str(ROOT / "scripts" / "mutate.py"), "list.json"]
    if cwd_option:
        args += ["--cwd", cwd_option]
    if copy:
        args.append("--copy")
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
