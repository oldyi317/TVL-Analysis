# TVL-Analysis

台灣企業排球聯賽（TVL）數據分析：ETL 爬蟲 → SQLite → Python 匯出器 → SvelteKit 靜態站（GitHub Pages）+ ML 賽果預測。繁體中文介面。

## 常用指令

```bash
# 靜態站（匯出器從 repo 根目錄跑）
python -m src.export.site_data                   # 匯出 JSON 到 web/src/lib/data/
python -m src.export.venues                      # 只列出場館表對不到的寫法（JSON，全部對到時是 []；補表見 docs/ops/venue-table.md）
node scripts/taiwan-outline.mjs                  # 重新產出首頁小地圖的台灣輪廓 web/src/lib/taiwanOutline.json（要網路；圖資版本、簡化工具與參數寫在腳本開頭；成品已進 git，換圖資版本或參數才跑）
cd web && npm run dev                            # 以下 npm 指令都在 web/ 下執行
npm run build                                    # 建置到 web/build/
npm run check                                    # 型別檢查
npm run lint                                     # 排版檢查（prettier）；npm run format 修
npm run test:unit                                # 單元測試
npm run check:size                               # 首頁「各週比賽場館」那一格 gzip 後的載入量（上限 14 KB，輪廓 5 KB）
npm run test:e2e                                 # Playwright smoke（會自己先 build）

# Ticket 流程（從 repo 根目錄跑）
bash scripts/new-worktree.sh <分支> [base]        # 在 ~/work 開 worktree，依賴與資料一併備好；分支名含 issue-<N> 時把票的內文存成 ~/work/tvl-issue-<N>-notes/ticket.md；已經開過就印現況（未 commit 的改動、領先的 commit、筆記目錄的 STATE.md）
bash scripts/verify.sh                           # 收工各項各自回報（開跑前自己排隊拿全機的鎖；跑哪些項目與順序看腳本開頭；PATH 要有 actionlint 與 shellcheck，缺一就失敗）
bash scripts/e2e.sh [--repeat N [--busy N] | --profile] [spec…]  # 在自己挑的空 port、自己的 network namespace 跑 e2e（整套與 --repeat 自己排隊拿全機的鎖，參數裡有 spec 路徑（e2e/… 或 .ts）或 -g／--grep 的不排；測試連不到外部網路；不 build；spec 如 e2e/smoke.e2e.ts；--repeat 連跑 N 輪各自回報；--busy 加 N 個空轉程序重現機器忙時的失敗；建置比原始碼舊會提醒；--profile 印 worker 數、逐檔耗時與最慢的測試）
bash scripts/verify-sw-removal.sh                # 自我移除版的檢查（自己排隊拿全機的鎖；建置兩次再用瀏覽器實測，不在 verify.sh 裡）；改了 service worker 的註冊、換版或 cache 之後跑
bash scripts/ci-timings.sh [N]                   # 最近 N 次成功 CI 的 web job、e2e 步驟與測試本身耗時及範圍；比較 CI 前後先看範圍
bash scripts/ci-failed.sh <PR 編號> | --run <run id>  # 失敗的 job、步驟、失敗摘要與完整 log 的位置；PR 或 main 的 CI 紅了的時候跑
bash scripts/trigger-check.sh [日期]              # 那一天每日更新在各預定時間點有沒有被比分服務準時啟動、晚幾秒；驗收或該有的 run 沒出現時跑
python -m src.utils.delivery_metrics report [--since YYYY-MM] [--until YYYY-MM]  # 交付指標月報（2026-10 到當月，可指定起訖月份，台北時間切月，約 5 分鐘）；怎麼讀見 docs/ops/delivery-metrics.md
python tests/test_vocabulary.py <檔…>              # 對任意檔查避免詞（含 Worker 這類英文專名）；文案、spec、票的草稿交給使用者或發出去之前先跑，單獨一個呼叫、讀完結果再發
python scripts/mutate.py <清單.json> [--cwd web] [--copy] -- <測試命令…>  # 變異驗證：逐項改壞、跑測試、還原，印每一項有沒有被抓到（測試命令結束碼 1 才算抓到，其他非零印沒跑完；開跑前自己排隊拿機器鎖；清單格式見腳本開頭，現成的清單在 scripts/mutations/；不加 --copy 會暫改產品程式，期間不要在同一個 worktree build；加了在複本裡跑，原 worktree 照常用）
bash scripts/publish-tickets.sh <目錄>            # 開 spec 與子票、掛 sub-issue 與阻擋邊（目錄格式見腳本開頭；DRY_RUN=1 可演練）
```

跑爬蟲、歷史回填、每日更新、模型重訓或賽前勝率之前，讀 `README.md`「常用指令」：指令、各自的賽季限制與先後順序都在那裡，一律從 repo 根目錄以 module 方式執行。

npm 一律在 `web/` 執行：shell 呼叫明確指定 workdir 為 `web/`，檔案編輯與 npm 分開呼叫；workdir 已是 web 時檔案路徑不再加 `web/` 前綴。讀／改檔前先 `rg --files` 找實際路徑（如 app.css、statLabels.ts）。git 寫入被沙箱拒絕走正式 escalation，不重試相同模式。跑 vitest 用 `npm run test:unit` 或 `web/node_modules/.bin/vitest`，不用 npx（沒有本地 node_modules 的 cwd 會靜默改用 `~/.npm/_npx` 快取的別版，`--no` 擋不住）。

## 地雷（改動前必讀）

- **`schema.sql` 已冪等，不會清空資料**：全部改用 `CREATE TABLE IF NOT EXISTS`，
  沒有 `DROP TABLE`。`db_loader` 對 `teams`/`players` 是以自然鍵 upsert，會保留
  既有 `player_id`；`match_stats_writer` 只寫兩隊皆無統計的場次、寫入後不覆寫；
  歷史工具 `stats_crawler` 全量與增量模式皆為「補缺不清表」，去重鍵是
  `match_date + is_golden_set`（逐球員判斷）。
- **`.db` 與 `.pkl` 是刻意 commit 進 git 的**：pages.yml 在雲端 runner 只
  checkout repo 就跑匯出器建置，靠 repo 內的 `data/db/tvl_database.db`；
  `src/models/match_predictor_v2.pkl` 供第三期賽前勝率匯出使用。
  不要把它們加進 `.gitignore`。artifact 需含 `version`/`feature_cols`，
  `tests/test_prediction_artifact.py` 鎖住合約（pages.yml 不跑 pytest；ci.yml 在 PR 上跑，本機也要跑），重訓務必走 `python -m src.models.train`，不要手動 pickle。
- **行尾由 `.gitattributes` 強制 LF**：`git status` 顯示有改、`git diff` 卻是空的，
  是工作檔被 Windows 工具轉成 CRLF；`git add` 會轉回 LF，不會進 commit。
- **資料來源**：現行只有官網 `tvl.ctvba.org.tw`（名單、比分、cup 22 起的單場數據與週登錄）。
  外部統計系統 `https://statistics.ctvba.org.tw`（新網域，見 `src/utils/constants.py`、ADR 0010）
  只供 cup 21 以前的歷史補抓，已自每日更新停用（ADR 0009）；cup 13–19 的回填只走
  `season_backfill`（隔離 DB、`--db` 必填，見 `docs/ops/season-backfill.md`）；其格式不可從程式碼推斷，
  改爬蟲前先實際抓一頁看回應。
- **週登錄每週會變動**：企業排球每週登錄球員可能不同。改「把單場數據對到球員、寫週登錄或統計列」的程式之前，讀 `src/etl/player_stats_store.py` 的檔頭：那是三個寫入者共用的寫入端，寫入結果由 `tests/test_write_path_lock.py` 整表鎖住。補登錄（`source='backfill'`）的背號與位置可能是 NULL，下游計算要對缺值防禦。
- **daily-crawl 失敗或排程異常先讀 `docs/ops/daily-crawl.md`**：每日更新跑在 GitHub 雲端 runner，先看 run log 哪一步失敗、官網是否回封鎖頁；備援期可手動改用筆電 runner。
- **比分變化紀錄沒錄到、要讀紀錄或統計、要手動啟動錄製，先讀 `docs/ops/score-trace.md`**：紀錄在 repo 的 `score-trace` 分支，
  不在 `main`、不在資料庫；由 `score-trace` workflow 在比賽日錄（ADR 0023）。
- **要撤掉 service worker、訪客卡在舊版，或要回答更新多久到使用者手上，先讀 `docs/ops/service-worker.md`**：裝進訪客瀏覽器的
  service worker 靠 revert 撤不掉，要部署自我移除版（建置時設 `VITE_SW_REMOVE=1`）。
- **換季前必跑 `docs/ops/season-switch.md` checklist**：cup_id 已進
  roster_registrations 的 UNIQUE（Phase 3），跨季同名週次不再互相覆寫；`seasons`
  新季列等仍是手動更新，未更新前爬蟲抓不到新季資料。外部統計系統（`EXT_*` 常數、
  `stats_crawler`）已停用，cup 22 起單場數據只走官網 `match_stats_writer`（ADR 0009）。

## 寫碼規範

在 `CODING_STANDARDS.md`：import、共用常數、DB 連線、schema DDL、文案語言、依賴、縮排、測試與風格。寫 `src/` 的 Python、加依賴之前讀；審查時逐條對。

## Ticket 實作流程

- 開工前從最新 main 開 `feat/issue-<N>-<簡述>` 分支，不在 main 上 commit；
  skill 說「commit 到目前分支」時，指的就是這個分支。
  spec 指定整合分支時，分支與 PR 的 base、`Closes` 寫不寫都以 spec 為準。
- worktree 用 `bash scripts/new-worktree.sh <分支> [base]` 開在 `~/work/`，在那裡實作與驗證：
  `/mnt/d` 上 `npm run build` 一次 14 分鐘。`verify.sh` 用背景方式跑，每一步的秒數它自己會印。
- 順序：開發中只跑相關的單檔測試 → 審查 → 修完 → 跑一次 `bash scripts/verify.sh` →
  問維護者要不要 commit → commit → push；驗過之後又改了檔就重跑，乾淨工作樹那一次由 CI 跑。
  全過才算完成：ruff、pytest、`npm run lint`、`npm run check`、
  `npm run test:unit`、`npm run check:size`、`npm run test:e2e`、actionlint、scripts/ 的 shellcheck、push/ 與 score/ 的 `npm run check` 與 `npm test`。
- 票會改動線上狀態（部署、secret、排程、timer）時，狀態每變一次就改寫 `~/work/tvl-issue-<N>-notes/STATE.md`：線上現況、已驗過的 run、下一步。
  換 session 接手靠它，`new-worktree.sh` 會印出來。
- push 分支後開 PR，內文照 `/pr` 的格式（Summary／Evidence／Merge Danger）並寫 `Closes #<N>`；合併由使用者做，合併後才關票。
- 救火 PR（處理已合進 `main` 的交付在上線後出的、要立即介入的問題，revert 也算）掛 `incident` label，內文每個失敗交付寫一行 `Fixes-deploy: #<失敗交付的 PR 編號>`，
  另寫恰好一行 `Detected: YYYY-MM-DD HH:MM`（台北時間，維護者察覺出問題的時刻）。`incident-marks` 檢查會擋格式；
  用語（交付、救火 PR、失敗交付、發現時間）照 `docs/ops/delivery-metrics.md`。
- 驗收要手動觸發這張票新增的 workflow 時，等合併後在 main 上跑，再把結果補進 PR 內文
  （新 workflow 檔合併前 `gh workflow run` 回 404）。

## 資料品質原則

只標記與警告異常，不插補、不竄改原始數據（cleaner 的既有原則，維持它）。

## Agent skills

### Issue tracker

Issue 記在 GitHub Issues（github.com/oldyi317/TVL-Analysis，以 `gh` CLI 操作）。讀票與 PR 一律加 `--json` 指定欄位：裸跑 `gh issue view`／`gh pr view` 會被 GraphQL projectCards 棄用錯擋下。改 PR 內文、開票、掛 sub-issue 或阻擋邊之前，讀 `docs/agents/issue-tracker.md`（`gh pr edit` 同樣會被擋，替代寫法在那裡）。

### Triage labels

沿用預設五個 label：needs-triage、needs-info、ready-for-agent、ready-for-human、wontfix。見 `docs/agents/triage-labels.md`。

### Domain docs

單一 context：根目錄 `GLOSSARY.md` 加 `docs/adr/`；尚未遷移時讀取既有 `CONTEXT.md`。見 `docs/agents/domain.md`。
