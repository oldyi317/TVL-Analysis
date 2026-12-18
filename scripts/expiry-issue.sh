#!/usr/bin/env bash
# domain-expiry.yml 兩個 job（check、security-txt）剩餘天數少於門檻時呼叫：同標題（整行完全相同）的 issue 還開著就不重開，沒有才開一張提醒（#233、#259、#388、#431）。
# gh issue list 失敗就以非零結束，不開 issue；不認得的種類在呼叫 gh 之前就結束。
#
# 用法：bash scripts/expiry-issue.sh <種類> <到期日> <剩餘天數>
# 種類：domain、security-txt
# 需要的環境變數：GH_TOKEN，以及 GitHub Actions 內建的 GITHUB_SERVER_URL、GITHUB_REPOSITORY、GITHUB_RUN_ID
set -euo pipefail

kind=$1
expires=$2
days_left=$3

case "$kind" in
	domain)
		title="vstat.tw 網域快到期了，請到 PChome 續約"
		lead="vstat.tw 的到期日是 **$expires**，剩 **$days_left 天**。"
		reason="PChome 後台沒有自動續約。網域過期後整站打不開，已訂閱的推播也會一起失效。"
		step1="到 PChome 買網址的後台替 vstat.tw 續約"
		step2="續約後 TWNIC 的公開查詢大約一天才會更新；隔天手動跑一次 domain-expiry workflow，確認到期日已經往後延"
		;;
	security-txt)
		title="vstat.tw 的 security.txt 快到期了，請更新 Expires"
		lead="\`web/static/.well-known/security.txt\` 的 \`Expires\` 是 **$expires**，剩 **$days_left 天**。"
		reason="過期的 security.txt 依 RFC 9116 應視為無效，回報弱點的人會找不到可信的聯絡方式。"
		step1="把 \`Expires\` 改成一年內的日期（RFC 9116 建議不超過一年）"
		step2="開 PR 合併；合併後手動跑一次 domain-expiry workflow，確認 security-txt job 印出新的到期日"
		;;
	*)
		echo "不認得的種類：$kind（只接受 domain、security-txt）" >&2
		exit 2
		;;
esac

open_titles=$(gh issue list --state open --limit 1000 --json title --jq '.[].title')
if grep -Fxq "$title" <<<"$open_titles"; then
	echo "同標題的 issue 還開著，不重開"
	exit 0
fi

gh issue create --title "$title" --label ready-for-human --body-file - <<EOF
$lead

$reason

- [ ] $step1
- [ ] $step2
- [ ] 確認後關掉這張 issue（這張還開著的期間，每週檢查不會再開新的）

這張 issue 由每週檢查（.github/workflows/domain-expiry.yml）自動開出：$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID
EOF