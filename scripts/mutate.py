"""變異驗證：逐項把程式改壞、跑測試命令、還原，回報每一項有沒有被測試抓到。

用法：python scripts/mutate.py <清單.json> [--cwd <跑測試命令的目錄>] [--copy] -- <測試命令…>

--copy：把目前目錄整個複製到上一層的暫存目錄，在那裡改壞與跑測試，結束後刪掉；清單的 file 與 --cwd 都相對於複本。
複本含未 commit 的改動與依賴。測試命令裡寫死指回原目錄的絕對路徑會繞過複本；
複本的 .git 指向同一個 git 目錄，測試命令不要做會寫入 git 的事（add、stash、commit）。

清單是 JSON 陣列，每項 {"name": 說明, "file": 相對於目前目錄的路徑, "old": 原文, "new": 改成什麼}；
old 在檔案裡要恰好出現一次。測試命令結束碼不是 0 算抓到。
結束碼：全部抓到 0；有沒抓到或套不上的 1；沒改壞之前測試命令就不過 2。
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

    caught = 0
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
            continue
        caught += 1
        print(f"✓ 抓到 {mutation['name']}：{last}", flush=True)

    print(f"\n{caught}/{len(mutations)} 抓到")
    return 0 if caught == len(mutations) else 1


if __name__ == "__main__":
    sys.exit(main())
