#!/usr/bin/env bash
# 備援排程：daily-crawl.yml 的 schedule 事件跑這支（#295）。
# 過去 24 小時已被準時觸發就略過；沒有就照整包跑完每日更新，再讓這次 run 失敗，由 GitHub 寄失敗通知。
# 收到通知怎麼判讀見 docs/ops/daily-crawl.md「收到備援排程的失敗通知」。
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-$HOME/venvs/tvl/bin/python}"

# exit 0 才略過；查不到 run 清單、判斷本身出錯或 60 秒沒回應都當作沒被觸發過
if timeout 60 "$PYTHON" -m src.utils.backup_schedule; then
    exit 0
fi

if ! MODE=full bash scripts/daily_update.sh; then
    echo "::error::過去 24 小時沒有被準時觸發，這次備援排程的補跑也失敗，資料沒有補上：先照 docs/ops/daily-crawl.md「失敗時怎麼看」處理，再查比分服務。"
    exit 1
fi
echo "::error::過去 24 小時沒有被準時觸發：資料已由這次備援排程補上，請照 docs/ops/daily-crawl.md「收到備援排程的失敗通知」查比分服務。"
exit 1
