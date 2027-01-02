#!/usr/bin/env bash
# expiry-issue.sh、venue-issue.sh、main-ci-issue.sh 共用：同標題（整行完全相同）的 issue 還開著就不重開，沒有才開一張 ready-for-human 的 issue。
# gh issue list 失敗就以非零結束，不開 issue。
# 用法：bash scripts/open-issue-once.sh <標題>（內文從標準輸入讀，需要 GH_TOKEN）
set -euo pipefail

title=$1
open_titles=$(gh issue list --state open --limit 1000 --json title --jq '.[].title')
if grep -Fxq "$title" <<<"$open_titles"; then
	echo "同標題的 issue 還開著，不重開"
	exit 0
fi

gh issue create --title "$title" --label ready-for-human --body-file -
