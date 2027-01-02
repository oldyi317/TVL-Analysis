#!/usr/bin/env bash
# TVL 每日增量更新：爬蟲 → .db 邏輯內容有變更才 commit/push（push 後觸發 pages.yml 重建靜態站、ci.yml 對 main 做事後檢查）
# 環境變數：
#   MODE=full|slim（預設 full）；slim 只抓當天比分、寫入單場數據、重算賽前勝率
#   TARGET_DATE=YYYY-MM-DD（僅 slim 模式；預設台北今天，供驗證與補跑用）
#   DRY_RUN=1 不 commit／push 並還原 .db
# 本機驗證：DRY_RUN=1 bash scripts/daily_update.sh
#           MODE=slim TARGET_DATE=2026-11-15 DRY_RUN=1 bash scripts/daily_update.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# 日期與時間一律用台北時間，不跟著機器（雲端 runner 是 UTC）；commit 訊息的日期、賽前勝率的計算時間、
# 報名名單歸哪一季、精簡模式的預設日期都吃這個設定
export TZ=Asia/Taipei

PYTHON="${PYTHON:-$HOME/venvs/tvl/bin/python}"
MODE="${MODE:-full}"

case "$MODE" in
    full|slim) ;;
    *)
        echo "不支援的 MODE：$MODE（只接受 full 或 slim）" >&2
        exit 2
        ;;
esac

# 計算 DB 邏輯內容的 SHA-256 雜湊（用 SQLite dump 避免位元組雜訊）
db_hash() {
    "$PYTHON" << 'PYTHON_EOF'
import sqlite3
import hashlib

conn = sqlite3.connect('data/db/tvl_database.db')
hasher = hashlib.sha256()
for line in conn.iterdump():
    # 濾除 sqlite_sequence 計數器：upsert 即使無資料變更也會遞增 AUTOINCREMENT，屬位元組噪音
    if line.startswith('INSERT INTO "sqlite_sequence"') or line.startswith('DELETE FROM "sqlite_sequence"'):
        continue
    hasher.update(line.encode() + b'\n')
conn.close()
print(hasher.hexdigest())
PYTHON_EOF
}

# 爬蟲前記錄 hash
BEFORE=$(db_hash)

if [ "$MODE" = "slim" ]; then
    TARGET_DATE="${TARGET_DATE:-$(date +%F)}"
    "$PYTHON" -m src.etl.match_crawler --date "$TARGET_DATE"
else
    # 賽事列表（ADR 0003）：先寫未開打場次的基本資料；失敗只記 log，不中止每日更新
    "$PYTHON" -m src.etl.schedule_crawler || echo "賽事列表步驟失敗（exit $?），略過。"
    # 賽季報名名單（ADR 0004）：排在賽事列表後，新季賽程寫入當天就歸到新季；失敗只記 log
    { "$PYTHON" -m src.etl.crawler && "$PYTHON" -m src.etl.db_loader; } || echo "賽季報名名單步驟失敗（exit $?），略過。"
    "$PYTHON" -m src.etl.match_crawler
fi
# 官網單場數據（ADR 0009）：本季有比分且無統計的場次，週登錄一併由官網賽事頁寫入；
# 讀 matches.round_name 決定 week_label，必須排在 match_crawler 之後（ADR 0008）、predict 之前；
# 只讀 matches 不寫；失敗只記 log，不中止每日更新與 commit。
# 外部統計系統的 stats_crawler --rosters / --incremental 已停用，僅留作 cup 21 以前的歷史補抓工具。
"$PYTHON" -m src.etl.match_stats_writer || echo "官網單場數據步驟有場次略過或失敗（exit $?），見上方 log，其餘步驟照常。"
# 賽前勝率（ADR 0003）：失敗只記 log，不中止每日更新與 commit
"$PYTHON" -m src.models.predict || echo "預測步驟失敗（exit $?），略過。"

# 爬蟲後記錄 hash
AFTER=$(db_hash)

# 邏輯內容無變更：還原 .db 並結束
if [ "$BEFORE" = "$AFTER" ]; then
    echo "資料庫無邏輯變更，今日無新資料。"
    git checkout -- data/db/tvl_database.db
    exit 0
fi

# 邏輯內容有變更：依 DRY_RUN 決定是否 commit/push
if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY_RUN：資料庫有變更，略過 commit/push。"
    git status --porcelain data/db/tvl_database.db
    git checkout -- data/db/tvl_database.db
    echo "DRY_RUN：已還原 .db，工作樹維持乾淨。"
    exit 0
fi

git add data/db/tvl_database.db
git -c user.name="github-actions[bot]" \
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit -m "chore: 每日自動更新 $(date +%F)"
git push

# 依 GitHub 文件，用 GITHUB_TOKEN push 不會觸發其他 workflow（防遞迴規則；實證紀錄見
# docs/ops/daily-crawl.md），要自己點火 pages.yml 重建靜態站；workflow 以 GH_TOKEN 帶入 token，
# 本機手動跑沒有就略過。ci.yml 也一併點火：資料造成的問題（例如版面溢出）只有 e2e 看得到；
# 它只做事後檢查，啟動失敗不讓每日更新失敗
if [ -n "${GH_TOKEN:-}" ]; then
    gh workflow run pages.yml --ref main
    gh workflow run ci.yml --ref main || echo "啟動 ci.yml 失敗，這次更新沒有對 main 跑 CI。" >&2
else
    echo "未設定 GH_TOKEN，略過觸發 pages.yml 與 ci.yml。"
fi
