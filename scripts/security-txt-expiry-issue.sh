#!/usr/bin/env bash
# domain-expiry.yml 的 security-txt job 剩餘天數少於門檻時呼叫：同標題（整行完全相同）的 issue 還開著就不重開，沒有才開一張提醒更新 security.txt（#388）。
# gh issue list 失敗就以非零結束，不開 issue。
#
# 用法：bash scripts/security-txt-expiry-issue.sh <到期日> <剩餘天數>
# 需要的環境變數：GH_TOKEN，以及 GitHub Actions 內建的 GITHUB_SERVER_URL、GITHUB_REPOSITORY、GITHUB_RUN_ID
set -euo pipefail

expires=$1
days_left=$2
title="vstat.tw 的 security.txt 快到期了，請更新 Expires"

open_titles=$(gh issue list --state open --limit 1000 --json title --jq '.[].title')
if grep -Fxq "$title" <<<"$open_titles"; then
	echo "同標題的 issue 還開著，不重開"
	exit 0
fi

gh issue create --title "$title" --label ready-for-human --body-file - <<EOF
\`web/static/.well-known/security.txt\` 的 \`Expires\` 是 **$expires**，剩 **$days_left 天**。

過期的 security.txt 依 RFC 9116 應視為無效，回報弱點的人會找不到可信的聯絡方式。

- [ ] 把 \`Expires\` 改成一年內的日期（RFC 9116 建議不超過一年）
- [ ] 開 PR 合併；合併後手動跑一次 domain-expiry workflow，確認 security-txt job 印出新的到期日
- [ ] 確認後關掉這張 issue（這張還開著的期間，每週檢查不會再開新的）

這張 issue 由每週檢查（.github/workflows/domain-expiry.yml）自動開出：$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID
EOF
