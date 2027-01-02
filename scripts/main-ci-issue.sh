#!/usr/bin/env bash
# 用法：bash scripts/main-ci-issue.sh
# 需要的環境變數：NEEDS_JSON（GitHub Actions 的 toJSON(needs)）、GH_TOKEN，以及 GitHub Actions 內建的 GITHUB_SERVER_URL、GITHUB_REPOSITORY、GITHUB_RUN_ID
set -euo pipefail

lines=$(jq -r '
	objects
	| to_entries[]
	| select(.value.result? == "failure")
	| "- `\(.key)`"
' <<<"${NEEDS_JSON:-}" 2>/dev/null) || lines=""
if [[ -z "$lines" ]]; then
	echo "沒有失敗的 job，不開 issue"
	exit 0
fi

title="main 的 CI 失敗"
bash "$(dirname "$0")/open-issue-once.sh" "$title" <<EOF_BODY
對 main 跑的 CI 沒過（每日更新之後會自動跑一次，也可能是手動觸發）。失敗的 job：

$lines

這次的 run：$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID

可能的原因有三種：新資料、main 上的程式、偶發（例如 e2e 偶爾失敗，或下載依賴失敗）。重跑失敗的 job 仍然失敗才是真的壞了，之後每個 PR 的同一項檢查也會紅。

- [ ] 在上面的 run 頁面重跑失敗的 job；重跑通過就是偶發，直接關掉這張 issue
- [ ] 重跑仍失敗：看 log 分清是新資料還是 main 上的程式
- [ ] 修好、開 PR 合併後關掉這張 issue（這張還開著的期間不會再開新的）

這張 issue 由 CI（.github/workflows/ci.yml）的 main-alert job 自動開出。
EOF_BODY
