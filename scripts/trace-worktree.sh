#!/usr/bin/env bash
# 備好 score-trace 分支的工作目錄，給比分紀錄寫檔、commit、push（.github/workflows/score-trace.yml 呼叫）。
# 遠端已有分支就接著它的歷史；沒有就開一條沒有歷史的新分支，紀錄和 main 互不相干。
# 新開的分支先放一份 README 並推上去：推不上去在這一步就失敗，不必等到第一場打完才發現。
#
# 用法：bash scripts/trace-worktree.sh <目錄>（在 repo 裡執行，目錄要還不存在）
# 環境變數：DRY_RUN=1 時新開的分支不 commit、不 push
set -euo pipefail

[ $# -eq 1 ] || { echo "用法：bash scripts/trace-worktree.sh <目錄>" >&2; exit 2; }
dir=$1
branch=score-trace

# 只有結束碼 2 代表遠端沒有這條分支。網路等錯誤若也當成沒有，會開出和遠端無關的歷史，之後推不上去
status=0
git ls-remote --exit-code --heads origin "refs/heads/$branch" >/dev/null || status=$?
case $status in
	0)
		git fetch --no-tags origin "refs/heads/$branch"
		git worktree add -b "$branch" "$dir" FETCH_HEAD
		;;
	2)
		git worktree add --orphan -b "$branch" "$dir"
		if [ "${DRY_RUN:-0}" = 1 ]; then
			exit 0
		fi
		cat > "$dir/README.md" <<'EOF'
# 比分變化紀錄

這條分支只放賽事進行中錄下的比分變化，由 `score-trace` workflow 寫入，和 `main` 沒有共同歷史。

一場一個檔：`<日期>/<game 或 wgame>_<賽事編號>.jsonl`，一行一筆。欄位、統計與操作說明見 `main` 的 `docs/ops/score-trace.md`。
EOF
		git -C "$dir" add README.md
		git -C "$dir" -c user.name="github-actions[bot]" \
			-c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
			commit -m "score-trace: 開分支"
		git -C "$dir" push origin HEAD
		;;
	*)
		echo "查不到遠端有沒有 $branch 分支（git ls-remote 結束碼 $status）" >&2
		exit 1
		;;
esac
