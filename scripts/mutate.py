"""變異驗證：逐項把程式改壞、跑測試命令、還原，回報每一項有沒有被測試抓到。

用法：python scripts/mutate.py <清單.json> [--cwd <跑測試命令的目錄>] [--copy] -- <測試命令…>

--copy：把目前目錄整個複製到上一層的暫存目錄，在那裡改壞與跑測試，結束後刪掉；清單的 file 與 --cwd 都相對於複本。
複本含未 commit 的改動與依賴。測試命令裡寫死指回原目錄的絕對路徑會繞過複本；
複本的 .git 指向同一個 git 目錄，測試命令不要做會寫入 git 的事（add、stash、commit）。

清單是 JSON 陣列，每項 {"name": 說明, "file": 相對於目前目錄的路徑, "old": 原文, "new": 改成什麼}；
old 在檔案裡要恰好出現一次。套了改動之後測試命令結束碼 1 算抓到，0 是沒抓到，
其他（收集失敗、逾時、被訊號結束…）印成沒跑完。
結束碼：全部抓到 0；有沒抓到、沒跑完或套不上的 1；沒改壞之前測試命令就不過 2。

開跑前自己排隊拿全機的鎖（等超過上限以 1 結束、不改任何檔）；行為與環境變數看 scripts/machine-lock.sh 檔頭。
測試命令不要再包 flock 同一把鎖：鎖已經被 mutate.py 拿著，裡面那個 flock 會一直等。

改這個檔之後跑變異驗證：
python scripts/mutate.py scripts/mutations/mutate.json --copy -- python -m pytest tests/test_mutate_script.py -q -x
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def queue_for_machine_lock():
    # 記號要綁 pid：測試命令裡再跑的 mutate.py 會繼承環境變數，它得照常走 machine_lock
    if os.environ.get("MUTATE_MACHINE_LOCK_PID") == str(os.getpid()):
        return
    os.environ["MUTATE_MACHINE_LOCK_PID"] = str(os.getpid())
    # exec 之後 pid 不變，鎖跟到 mutate.py 結束
    script = '. "$0" && machine_lock scripts/mutate.py "$PWD" && exec "$@"'
    library = str(Path(__file__).with_name("machine-lock.sh"))
    os.execvp("bash", ["bash", "-c", script, library, sys.executable, *sys.argv])


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    lines = (result.stdout + result.stderr).strip().splitlines()
    return result.returncode, lines[-1][:120] if lines else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mutations")
    parser.add_argument("--cwd")
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    mutations = json.loads(Path(args.mutations).read_text(encoding="utf-8"))
    queue_for_machine_lock()

    # 被 SIGTERM 中斷時也要走到 finally 把檔案還原、刪掉複本。
    # timeout 會對同一個程序送兩次，第二次不能打斷收尾。
    def stop(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)

    signal.signal(signal.SIGTERM, stop)

    if not args.copy:
        return mutate(args, mutations)
    source = Path.cwd()
    copy = Path(tempfile.mkdtemp(prefix=f"{source.name}-mutate-", dir=source.parent))
    try:
        shutil.copytree(source, copy, symlinks=True, dirs_exist_ok=True)
        os.chdir(copy)
        print(f"在複本 {copy} 裡跑", flush=True)
        return mutate(args, mutations)
    finally:
        os.chdir(source)
        shutil.rmtree(copy)


def mutate(args, mutations):
    code, last = run(args.command, args.cwd)
    if code != 0:
        print(f"沒改壞之前測試命令就不過（結束碼 {code}）：{last}")
        return 2

    caught = unfinished = 0
    for mutation in mutations:
        path = Path(mutation["file"])
        original = path.read_text(encoding="utf-8")
        count = original.count(mutation["old"])
        if count != 1:
            print(f"? {mutation['name']}：替換點 {count} 處，沒有套用", flush=True)
            continue
        path.write_text(original.replace(mutation["old"], mutation["new"]), encoding="utf-8")
        try:
            code, last = run(args.command, args.cwd)
        finally:
            path.write_text(original, encoding="utf-8")
        if code == 0:
            print(f"✗ 沒抓到 {mutation['name']}", flush=True)
        elif code == 1:
            caught += 1
            print(f"✓ 抓到 {mutation['name']}：{last}", flush=True)
        else:
            # 逾時、收集失敗、被砍掉：測試沒有跑到結論，不能當成抓到
            unfinished += 1
            ended = f"被訊號 {-code} 結束" if code < 0 else f"結束碼 {code}"
            print(f"! 沒跑完 {mutation['name']}（{ended}）：{last}", flush=True)

    note = f"，{unfinished} 項沒跑完" if unfinished else ""
    print(f"\n{caught}/{len(mutations)} 抓到{note}")
    return 0 if caught == len(mutations) else 1


if __name__ == "__main__":
    sys.exit(main())
