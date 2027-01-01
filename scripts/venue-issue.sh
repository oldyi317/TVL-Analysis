#!/usr/bin/env bash
# 用法：bash scripts/venue-issue.sh <清單.json>（python -m src.export.venues 的輸出）
# 需要的環境變數：GH_TOKEN，以及 GitHub Actions 內建的 GITHUB_SERVER_URL、GITHUB_REPOSITORY、GITHUB_RUN_ID
set -euo pipefail

venues=$1
jq -e 'type == "array"' "$venues" >/dev/null
lines=$(jq -r '
	.[]
	| (.venue | @json | gsub("`"; "\\u0060")) as $name
	| "- `\($name)`：\(.season)，\(.matches) 場"
' "$venues")
if [[ -z "$lines" ]]; then
	echo "場館表都對到了，不開 issue"
	exit 0
fi

title="官網出現場館表沒有的寫法，請補場館表"
bash "$(dirname "$0")/open-issue-once.sh" "$title" <<EOF
官網的賽事出現場館表（\`src/export/venues.json\`）對不到的寫法。對不到的場次在站上照官網原樣顯示。

$lines

- [ ] 把本機更新到最新的 main（清單是從 repo 裡的資料庫算的），照[補場館表]($GITHUB_SERVER_URL/$GITHUB_REPOSITORY/blob/main/docs/ops/venue-table.md)把上面的寫法補進場館表
- [ ] 本機跑 \`python -m src.export.venues\`，印出 \`[]\` 才算補完（這張開出之後官網可能又有新的寫法，以這個命令的輸出為準）
- [ ] 開 PR 合併後關掉這張 issue（這張還開著的期間不會再開新的）

這張 issue 由網站建置（.github/workflows/pages.yml）的 venues job 自動開出：$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID
EOF
