# daily-crawl 維運

每日更新跑在 GitHub 雲端 runner（workflow 的 `cloud` job，`ubuntu-latest`，Python 版本與 CI 相同，照 CI 裝 `requirements.txt` 並用 pip 快取），整包預設、寫入；資料庫有變更才 commit、push，再啟動網站建置（pages.yml）。
準時觸發由比分服務（部署在 Cloudflare Workers，名稱 `tvl-score`）負責，不靠筆電開機；筆電 runner 只在備援期用。

## 觸發與手動執行

- 觸發來源：(1) 比分服務（下一節）每天台北 09:23 啟動整包；當天有賽事時，另在 15:30、18:30、21:15 各啟動一次精簡版（只抓當天場次的比分與單場數據，再重算賽前勝率）。都跑在雲端、寫入，有實質變更才 commit 並部署網站，發送服務讀到新賽果就發賽果摘要，所以比賽日的賽果當天進站。
  執行當下還沒打完的賽事不進資料庫：比分爬蟲把它的各局比分、總分、勝局數都留 NULL（和未開打賽事一樣），打完之後的那次執行才整場寫入，賽果摘要也到那時才發。
  已知現象（#395）：官網比分表的 `Total` 欄只加打完的局，且在一局打完後 0–70 秒才加進去，若每日更新剛好在最後一分出現後那幾十秒抓到，各局比分與勝局數都對、資料庫的總分會少最後一局，單場數據寫入時也會多一則總分不符的警告。下一次執行會重抓並覆寫，總分會自動改正。
  (2) workflow 自己的 schedule（cron 01:23 UTC）是備援排程，實際常晚 4–7 小時。它先查過去 24 小時有沒有由 `workflow_dispatch` 啟動且成功的 run：有就略過、成功結束；沒有就在雲端整包、寫入，跑完再讓那次 run 失敗，由 GitHub 寄失敗通知（見「收到備援排程的失敗通知」）。
  一天跑多次無害，`.db` 沒有實質變更就不 commit；執行中的 run 不會被取消，後來的排隊等它跑完；排隊的位置只有一個，再來新的會取代還在排隊的那一個。
- 筆電 timer `tvl-crawl-trigger` 已在 #294 停用，`setup_runner.sh` 不再安裝它。比分服務故障、一時修不好時，可以暫時跑 `bash scripts/setup_crawl_trigger.sh` 重裝當臨時觸發（筆電要開機），修好後 `systemctl --user disable --now tvl-crawl-trigger.timer` 停掉；這支腳本在 #296 與筆電 runner 一起退役。
- 手動觸發的輸入：`mode`（`full`／`slim`，預設 `full`）、`runner`（`cloud`／`laptop`，預設 `cloud`）、`dry_run`（預設否；為真時不 commit、不 push、不啟動網站建置）。
  例：`gh workflow run daily-crawl.yml -f mode=slim -f dry_run=true`，測分支上的改動加 `--ref <分支>`。
- 雲端取樣（#291）已結束：11/19～11/22 四次取樣（含週六、週日比賽日）全部成功，官網擋的是 UA，爬蟲的瀏覽器 UA 在雲端回 200，雲端 runner 進得去官網。

## 比分服務（`tvl-score`）

程式、判斷規則與設定值在 `score/`，設定值的表見 `score/README.md`。服務不存狀態，有對外網址 `score.vstat.tw`（`workers_dev: false`），只提供 `GET /scores`（見下方「即時比分」）；cron 每分鐘呼叫一次，由程式依台北時間決定要不要呼叫 GitHub 啟動這個 workflow（帶 `mode`；`DRY_RUN` 為真時另帶 `dry_run: true`）。比賽日另在 `TRACE_TIME`（`10:30`）啟動一次 `TRACE_WORKFLOW`（`score-trace.yml`，把比分變化錄到 `score-trace` 分支；不帶 `mode`，`DRY_RUN` 為真時帶 `dry_run: true`）。

### 部署

不做自動部署，GitHub 不放 Cloudflare 金鑰；由維護者在筆電上手動部署，從已合進 main 的 commit 做。

1. 在 `score/` 底下 `npm ci`（Node 24，`score/` 有自己的 `package.json`）。之後的 wrangler 都用 `node_modules/.bin/wrangler`，版本由 `package.json` 鎖。
2. wrangler 登入 Cloudflare：`node_modules/.bin/wrangler login`；`node_modules/.bin/wrangler whoami` 印得出帳號就是登入有效。與發送服務同一個帳號。
3. `node_modules/.bin/wrangler deploy`。輸出要看到 `schedule: * * * * *` 與 `wrangler.json` 裡的各項設定值。`wrangler.json` 的 `routes` 會在部署時把 `score.vstat.tw` 綁上，Cloudflare 自己建 DNS 紀錄與憑證，條件是 `score.vstat.tw` 不能已經有 CNAME 紀錄。
4. 第一次部署、或 token 要換時：維護者自己在另一個終端機跑 `bash scripts/score_token_wizard.sh`（見下一節）。secret 要排在第一次部署之後存，服務還沒部署時 wrangler 會問要不要先建同名服務。

`DRY_RUN` 要改，改 `score/wrangler.json` 開 PR，合併後重新部署；不要在 Cloudflare 後台改，下一次部署會被設定檔蓋回去。

### GitHub token

- secret 名稱 `GITHUB_TOKEN`，只存在 Cloudflare 上 `tvl-score` 的 secret 裡，不放 GitHub、不存在筆電上。
- 種類與權限：repo 擁有者 oldyi317 的 fine-grained token，Repository access 只選 `TVL-Analysis`，Repository permissions 只開 Actions: Read and write（啟動 workflow 的端點要求的權限，依據見 PR #300）。
- 產生與存放：`bash scripts/score_token_wizard.sh` 會開 GitHub 產生 token 的頁面（網址已預填名稱、擁有者、90 天到期與 Actions 讀寫；repo 要手動選），維護者把 token 貼進腳本（輸入不顯示）後，腳本用它啟動一次「精簡、不寫入」的 run 驗證權限，通過才以 `wrangler secret put GITHUB_TOKEN` 存進 `tvl-score`。token 不寫檔、不印出，也不要貼進 agent 的對話。
  帶 Administration 權限的 token（例如筆電 runner 那一把）腳本會拒收；GitHub 回 403 時，腳本會印出 token 屬於哪個帳號與這個端點要求的權限。
- 到期與更換：GitHub 會在到期前寄信給擁有者。收到信就重跑 `bash scripts/score_token_wizard.sh` 產生新 token 並覆蓋 secret（不必重新部署），確認之後的 09:23 有 run，再到 GitHub 的 Fine-grained tokens 頁刪掉舊的。目前這把的到期日記在 #294。
- 過期或被撤銷的徵兆：09:23 沒有新的 `workflow_dispatch` run，比分服務的日誌出現 `GitHub workflow dispatch 回應 401`。

### 部署後驗證

| 看什麼 | 怎麼看 | 預期 |
| --- | --- | --- |
| secret 在 | `node_modules/.bin/wrangler secret list` | 看得到名稱 `GITHUB_TOKEN`，看不到值是正常的 |
| 每分鐘有呼叫 | `node_modules/.bin/wrangler tail`（看完 Ctrl+C） | 每分鐘一筆定時呼叫，outcome 都是 `ok`；觸發失敗的那分鐘是 `exception` |
| 準時啟動 | `gh run list --workflow=daily-crawl.yml --event workflow_dispatch --limit 5 --json createdAt,displayTitle,url` | 每天台北 09:23 後幾分鐘內有一筆；比賽日 15:30、18:30、21:15 後也各有一筆 |

### 暫時改時間點驗證精簡版

非比賽日要驗精簡版時，用 `--var` 暫時覆寫，不改設定檔：

```bash
node_modules/.bin/wrangler deploy --var SLIM_TIMES:HH:MM --var FEED_URL:https://vstat.tw/push/none.json
```

`HH:MM` 填幾分鐘後的台北時間；賽事檔指到不存在的網址時讀檔失敗，照規則當作有賽事。看到那一分鐘的 run 之後，立刻不帶 `--var` 再 `node_modules/.bin/wrangler deploy` 一次，設定就回到 `wrangler.json`（沒加 `--keep-vars` 時，部署會以設定檔的值為準）。

### 即時比分

**資料從哪裡來**

比賽日，首頁、賽事列表與單場頁的賽事卡片會在執行時向 `https://score.vstat.tw/scores` 讀進行中賽事的即時比分，其他頁面不讀（決定與來歷見 `docs/adr/0020-live-score-fetched-on-demand-by-score-service.md`）。對外只有 `GET /scores`，只回應來源為 `https://vstat.tw` 或 `https://tommyyi0317.github.io` 的讀取，其他來源、缺少來源、其他路徑或方法都回 404。

有人讀的時候，比分服務才向官網 `tvl.ctvba.org.tw` 抓賽事頁（男子組 `game/<編號>`、女子組 `wgame/<編號>`）。只抓推播賽事檔（`FEED_URL`，預設 `https://vstat.tw/push/matches.json`）裡符合這些條件的賽事：日期是台北今天、已到表定開賽時間、距表定開賽不超過 `SCORES_WINDOW_HOURS`（5）小時、推播賽事檔裡還沒有勝局數。同一場在 `SCORES_FETCH_SECONDS`（15）秒內只抓一次；官網顯示打完之後不再抓。官網比分表有任何一局有數字（包含剛開局的 0–0）就算進行中；比分表全空白時回應裡沒有這一場，賽事卡片維持未開打的樣子。比分只放在 Cloudflare 的短暫快取（每個機房各一份，留到台北午夜），不進資料庫、不進 git。

**開關與間隔在哪裡改**

開關與間隔都在 `score/wrangler.json` 的 `vars`：`SCORES_ENABLED`（布林值，#399 起是 `true`）、`SCORES_FETCH_SECONDS`（`15`）、`SCORES_READ_SECONDS`（`15`，回應裡的 `next_read_seconds`，告訴頁面隔幾秒再讀）。兩個間隔的下限都是 15 秒，程式會擋住更小的值。要改就改設定檔、開 PR，合併後由維護者重新部署，不要在 Cloudflare 後台改（同 `DRY_RUN` 的規矩）。

`SCORES_ENABLED` 程式只認布林值的 `true`（`score/src/scores.ts` 的 `env.SCORES_ENABLED === true`）。`wrangler deploy --var` 帶進去的值是字串，所以 `--var SCORES_ENABLED:true` 打不開，要打開只能改設定檔再部署。

兩個 15 秒的依據來自 #395 的量測（2026-12-12、12-13）：官網每得一分更新一次；10 秒取樣下相鄰兩次比分變動的中位數是 30 秒、最短 10 秒；每 20 秒抓一次有 1–2% 的變動會一次差兩分以上，30 秒是 7–8%。兩個間隔都是 15 秒時，賽事卡片最慢落後官網約 30 秒。

**怎麼看對官網的請求紀錄**

在 `score/` 底下跑 `node_modules/.bin/wrangler tail`。每次對官網的請求印一行 JSON：`match`（官網路徑，如 `game/351`）、`status`（HTTP 狀態碼，沒收到回應是 `null`）、`duration_ms`、`parsed`（有沒有讀到可解析的比分表，含空表）、`state`（這一次解析出來的狀態：`unplayed` 沒有局分、`ongoing` 進行中、`finished` 打完；沒解析到是 `null`）、`sets`（這一次解析出來的各局比分，每局一組 `[主隊, 客隊]`；沒有局分是 `[]`，沒解析到是 `null`）、`colo`（執行的機房代號）。

`state` 與 `sets` 記的是官網頁面當下的內容，不是回給頁面的內容：讀到沒有局分或沒解析到時，比分服務回的仍是上一次保留的比分。`wrangler tail` 只看得到當下，過去的紀錄照下面「事後怎麼查過去的紀錄」查。

自己讀一次回應：

```bash
curl -s -H 'Origin: https://vstat.tw' https://score.vstat.tw/scores
```

**事後怎麼查過去的紀錄**

紀錄在 Cloudflare 保存 7 天（Workers Logs 的上限），比賽日的事要在七天內查完；`wrangler`（4.162.0）沒有查過去紀錄的指令。兩個查法：

- 後台：Cloudflare 後台的 Observability 頁，用 Query Builder 選時間範圍、篩 `tvl-score`，再依欄位篩選或分組。
- API：`POST /accounts/{account_id}/workers/observability/telemetry/query`（token 要有 Workers Observability Write 權限）。必填 `queryId`（臨時查詢隨便給一個）與 `timeframe`（`from`、`to` 是毫秒的 Unix 時間）；`parameters.filters` 用 `$metadata.service` 等於 `tvl-score` 篩選；`view` 給 `events` 是逐筆列出，給 `calculations` 是分組計數；`dry: true` 是只查、不把查詢存起來。2026-12-21 用這個查過 12/19、12/20 兩個比賽日。

看得到兩種紀錄：

- 取頁紀錄：上面那一行 JSON，每向官網取一次頁一筆。欄位可以直接拿來篩選與分組，例如某一場依 `colo`、`status`、`state` 分組計數，或列出某個時段的 `sets` 看官網當時幾比幾。
- 每次呼叫的紀錄：`$metadata.type` 是 `cf-worker-event`，每一次讀取與每分鐘的定時各一筆，帶機房、來源（`Origin`）、User-Agent、回應狀態與 CPU 毫秒。要知道某個時段有沒有訪客讀、從哪個機房讀，看這一種。

每次呼叫的紀錄裡有訪客的 IP。查到的結果只貼彙總（筆數、時段、機房、狀態），不貼原始紀錄。

讀紀錄時要記得兩件事：

- 比分服務只在有人讀 `/scores` 的時候才向官網取頁；每分鐘的定時只管啟動每日更新，不向官網取賽事頁。某個機房在沒有人讀的時段不會有取頁紀錄，沒有紀錄不代表官網沒有比分。
- 各機房各自取頁、各自快取。同一場在同一個時段會有好幾個機房的取頁紀錄，一個機房讀得到不代表另一個機房也讀過。

**訪客看不到比分時依序查什麼**

1. 這一場是不是台北今天、表定開賽時間到了沒、站上是不是已經有賽果（有賽果就用站上的資料，不顯示即時比分）。
2. 用上面的 `curl` 讀一次：連不上是網域沒綁好或服務沒部署；回 404 是來源標頭不對；清單是空的而且 `next_read_seconds` 是 `null`，是開關關著，或今天已經沒有要抓的賽事；清單是空的但 `next_read_seconds` 是數字，是推播賽事檔讀不到或格式不對，或賽事的表定開賽時間還沒到。
3. 回應裡沒有那一場：看 `wrangler tail`（事後查照上面「事後怎麼查過去的紀錄」）。那一場的紀錄 `status` 不是 200 是官網擋下或官網出錯；`parsed` 是 `false` 是官網版面變了（兩邊的解析要一起改，見 `score/src/matchPage.ts` 檔頭）；`state` 是 `unplayed` 是官網那一刻還沒有局分（見第 4 點）；完全沒有那一場的紀錄，是推播賽事檔裡沒有這一場、那一場沒有表定開賽時間、已經有勝局數、或超過表定開賽後五小時。
4. 官網那一場的比分表是不是還全空白（表定開賽時間到了不等於開打，2026-12-12 量到晚 36 與 71 分鐘才開始）。官網沒有比分，本站就不顯示。
5. 黃金決勝局在官網是另一個賽事編號，不在推播賽事檔裡，第一版抓不到。
6. 訪客那一邊：頁面要在前景、裝置要有網路才會讀；還沒換到新版網站的訪客看不到（見 `docs/ops/service-worker.md`）。

**怎麼關掉**

一般關閉是把 `score/wrangler.json` 的 `SCORES_ENABLED` 改回 `false`，開 PR 合併後重新部署。緊急要關時，可在 `score/` 底下跑：

```bash
node_modules/.bin/wrangler deploy --var SCORES_ENABLED:false
```

`--var` 帶入的是字串，不等於布林值 `true`，會立刻關掉；事後再補改設定檔的 PR，下一次不帶 `--var` 的部署會回到設定檔的值。開關關著時，回應是空清單、`next_read_seconds` 是 `null`，比分服務不對官網也不對站上發任何請求，頁面讀一次就不再讀，賽事卡片和沒有即時比分時一樣。

**改了讀取的程式之後怎麼實測**

單元測試跑在 Node，測不到 Cloudflare 執行環境才有的錯誤，也量不到 CPU 時間（#398：單元測試全過，放上去卻每個請求都讀不到賽事檔）。改到 `score/src/index.ts`、`scores.ts`、`matchPage.ts` 時，用另一個名稱暫時部署一份、實際讀一次，量完刪掉。部署與刪除要維護者當場同意。

1. 複製 `score/wrangler.json` 到 repo 以外的地方，改這幾處：`name` 換成暫時的名稱（例如 `tvl-score-tmp-<票號>`）；`workers_dev` 改成 `true`；刪掉 `routes` 與 `triggers`（不刪會把 `score.vstat.tw` 綁到暫時的服務上，還會每分鐘跑定時觸發）；`SCORES_ENABLED` 改成布林 `true`。`main` 與 `$schema` 改成絕對路徑。
2. `FEED_URL` 換成假的推播賽事檔：從真的賽事檔挑一場已打完的賽事，日期改成台北今天、開賽時間改成幾分鐘前、兩個勝局數改成 `null`，整份編成 `data:application/json;base64,…` 網址直接放進去。同一個帳號底下另一個 `workers.dev` 服務的網址讀不到，不要另外部署一個服務來放假檔。要量「每次都重抓」的情況，改挑一場還沒打的賽事。
3. `node_modules/.bin/wrangler deploy -c <暫時的設定檔>`，另一個終端機 `node_modules/.bin/wrangler tail <暫時的名稱> --format json`（連上要等半分鐘左右），再用上面的 `curl` 讀暫時的網址。每個請求的 `cpuTime`（毫秒）與 `logs` 都在 `tail` 的輸出裡。
4. 回應是空清單、`next_read_seconds` 是數字、`cpuTime` 只有 0–1 毫秒而且沒有 log，表示賽事檔沒讀到；先查程式裡把例外吞掉的 `catch`。
5. 量完 `node_modules/.bin/wrangler delete --name <暫時的名稱>`，確認暫時的網址回 404。

免費方案每個請求的 CPU 時間是 10 毫秒，偶爾超過不會被中斷，持續超過會（訪客端收到錯誤 1102）。2026-12-14 量到的數字：走快取的讀取 1–2 毫秒，重新讀取並檢查推播賽事檔 6–7 毫秒，抓官網並解析一場 4–10 毫秒、兩場 7–16 毫秒、三場 9–16 毫秒。

## 備援期間改用筆電 runner

筆電 runner 在 #296 退役前保留作備援。命令：`gh workflow run daily-crawl.yml -f runner=laptop`（可加 `-f mode=slim`、`-f dry_run=true`），job 跑在筆電的 `[self-hosted, tvl]` runner，筆電要開機、runner 要在線。

- 該用：雲端 run 因為官網擋下而失敗時（官網回非 200，含 Cloudflare 的 403 封鎖頁；比分爬蟲遇到非 200 會以失敗結束、不寫入），當天手動改用筆電補跑。
- 不該用：其他失敗（程式錯誤、依賴裝不起來）先修程式，換 runner 只會原樣再失敗一次。

## 筆電 runner 安裝與運作（ephemeral；僅備援期用）

- 安裝或換機器：在 WSL 內從 repo 根目錄跑 `bash scripts/setup_runner.sh`（需 gh 已登入、sudo、WSL 已啟用 systemd）。
  取註冊 token 需要 repo admin，個人帳號 repo 的 collaborator 給不了 admin，所以用 owner（oldyi317）的 fine-grained PAT：
  只選 `TVL-Analysis`、Repository permissions 只開 Administration: Read and write，存成 `~/.config/tvl-runner/token`（chmod 600）。
  迴圈每輪重讀這個檔，PAT 到期換新只要覆寫檔案，不用重啟；PAT 只傳給 `gh`，不進 job 環境，但 job 與迴圈同一個使用者，讀得到這個檔。
  腳本會移除舊的 svc.sh 常駐服務與持久註冊，把 `scripts/runner_loop.sh` 複製到 `~/actions-runner/`，
  並安裝 systemd service `tvl-runner`（enable 後重啟，隨 WSL 開機自啟；WSL 開機靠 Windows 工作排程器，見腳本步驟 5）。
- 運作：`tvl-runner` 跑迴圈「`gh api` 取註冊 token → `config.sh --ephemeral --replace` 註冊（名稱 `tvl-wsl`、label `tvl`）
  → `run.sh` 接一個 job → job 結束 runner 自動註銷 → 回到開頭」。每輪先清掉 `_work` 與殘留的本機註冊檔；但 job 仍以同一個使用者執行，`$HOME`（venv、gh 登入）不會重置。
  取 token、註冊失敗，或 `run.sh` 不到 60 秒就結束（它對 listener 異常也回 0）時退避重試（30 秒起倍增，上限 15 分鐘）。
  service 的 PATH 固定為 `/usr/local/bin:/usr/bin:/bin`，job 也繼承這個 PATH；daily_update 的 python 走 venv 絕對路徑，不受影響。workflow 的 `runs-on: [self-hosted, tvl]` 不變。
- job 守門：公開 repo 的 fork PR 能改 workflow，把 job 指到 `tvl` label。迴圈以 `ACTIONS_RUNNER_HOOK_JOB_STARTED` 掛上
  `~/.config/tvl-runner/runner_job_gate.sh`（`setup_runner.sh` 步驟 4 從 `scripts/runner_job_gate.sh` 安裝），在 job 任何步驟之前執行：
  只放行本 repo 的 `schedule` 與 `workflow_dispatch`，其餘事件直接砍掉 `Runner.Worker`，job 以失敗收場，迴圈隨後退避重試。
  找不到守門腳本時迴圈不取 token、不註冊。守門要重跑 `setup_runner.sh` 才生效；之後要讓其他事件的 workflow 跑在這台 runner，得先改守門腳本。
- 改了 `runner_loop.sh` 要重跑 `setup_runner.sh`，service 跑的是 runner 目錄裡的副本；重跑會停掉 service，正在跑的 job 會被中斷，挑沒有 daily-crawl 在跑的時候做。
- 查狀態：`systemctl status tvl-runner`、`journalctl -u tvl-runner -f`；GitHub 端
  `gh api repos/oldyi317/TVL-Analysis/actions/runners --jq '.runners[] | {id, name, status}'`，每跑完一個 job，`id` 會換成新的。

## 收到備援排程的失敗通知

GitHub 寄來 daily-crawl 失敗的信，那次 run 的事件是 `schedule`、錯誤訊息開頭是「過去 24 小時沒有被準時觸發」：比分服務沒有準時啟動每日更新。訊息有兩種：

- 後面接「資料已由這次備援排程補上」：這次失敗是刻意的。資料已經由這次 run 照整包補上（有變更就 commit 並部署網站），失敗只是為了寄出這封信。
- 後面接「這次備援排程的補跑也失敗，資料沒有補上」：更新的某一步失敗。先照下一節「失敗時怎麼看」處理並手動補跑，再回來查比分服務。

依序查：

1. **哪幾個時間點沒來**：`bash scripts/trigger-check.sh [日期]` 逐天看 09:23 有沒有 run。
2. **比分服務的 token 是否到期**：到期日記在 #294，也可以到 GitHub 的 Fine-grained tokens 頁看。比分服務的日誌出現 `GitHub workflow dispatch 回應 401` 就是到期或被撤銷，重跑 `bash scripts/score_token_wizard.sh` 換一把（見「GitHub token」）。
3. **比分服務是否還在跑**：在 `score/` 底下 `node_modules/.bin/wrangler tail`，每分鐘要有一筆定時呼叫、outcome 是 `ok`。完全沒有呼叫時，到 Cloudflare 後台看 `tvl-score` 還在不在、定時觸發有沒有被拿掉，照「部署」重新部署。有呼叫但 outcome 是 `exception` 時，看那一筆的錯誤訊息；401 以外的狀態碼先看 GitHub 狀態頁。
4. **run 有來但失敗**：`workflow_dispatch` 的 run 在、結論是失敗，問題不在比分服務，照「失敗時怎麼看」看那一次 run。

修好之前，每天的資料仍由備援排程補上（比平常晚 4–7 小時），每天收到一封失敗信；比賽日的精簡版不會有，要當天進站就手動 `gh workflow run daily-crawl.yml -f mode=slim`。修好後，下一次排程 run 會略過並成功。

判斷規則與它的限制：

- 規則在 `src/utils/backup_schedule.py`，排程事件跑的是 `scripts/backup_update.sh`。只看「過去 24 小時內建立、由 `workflow_dispatch` 啟動、結論是成功」的 run，有一筆就略過；查不到 run 清單、或查詢 60 秒沒回應時當作沒被觸發過，照樣補跑並失敗。略過或補跑的原因印在那次 run 的紀錄裡。
- 不分整包或精簡、不分寫入或不寫入、不分誰啟動。所以前一晚 21:15 的精簡版成功時，隔天 09:23 沒來要再過一天才會收到通知；維護者手動啟動並成功的 run 也會讓備援排程略過。
- 通知寄給誰由 GitHub 決定：照 GitHub 文件，排程 run 的通知寄給建立這個 workflow 的帳號；之後別的帳號改了 workflow 檔裡的 cron，或把 workflow 停用再啟用，就改寄給那個帳號。該帳號要在 GitHub 的通知設定開啟 Actions 的通知（可以選只在失敗時通知）。這個 repo 實際寄到哪個帳號待確認，以收到的第一封為準。

## 失敗時怎麼看

- **先看 run log 哪一步失敗，再看程式**：`gh run list --workflow=daily-crawl.yml --limit 10 --json databaseId,createdAt,event,conclusion,url`，
  `gh run view <run_id> --log-failed` 看失敗步驟。依序判斷：是不是官網回非 200 或封鎖頁（比分爬蟲遇非 200 會失敗、不寫入；是的話當天改用筆電補跑，見上）、
  `pip install -r requirements.txt` 是否裝失敗（依賴問題）、其餘是程式錯誤（先修程式）。
- **紀錄裡有「官網回 429，等 N 秒後重試」**：官網在限流（#433）。只有這則 warning、整輪成功，表示重試救回來了，不用處理；同一輪出現很多則，或最後以 `429 Client Error` 失敗，表示官網的限制比現在的取頁間隔緊：調大 `src/etl/official_site.py` 的 `MIN_INTERVAL_SECONDS`。換筆電補跑沒有用，同樣的節奏在哪台機器都會被擋。
- **該有的 run 沒出現**（09:23 或比賽日三個時間點後幾分鐘內沒有 `workflow_dispatch` run）：問題在比分服務。在 `score/` 底下 `node_modules/.bin/wrangler tail` 看那一分鐘的 outcome，或到 Cloudflare 後台 tvl-score 的 Logs 找錯誤訊息（只留 7 天，查法見「即時比分」的「事後怎麼查過去的紀錄」）；`回應 401` 是 token 過期或被撤銷（見「GitHub token」），其他狀態碼先看 GitHub 狀態頁。當天先手動 `gh workflow run daily-crawl.yml` 補跑。
- 平日排程 run 的建立時間比 cron 晚 4.5–7 小時是 GitHub 端延遲（#196），不是故障。
- 以下是「改用 laptop 時才需要」的筆電 runner 排查：runner 在使用者筆電的 WSL，關機時 job 排隊 24 小時後 cancelled（annotation「exceeded the maximum
  execution time while awaiting a runner」）；跑到一半 WSL 被關則是「self-hosted runner lost communication」。先查 runner 在不在線再看程式。
- 取消或失敗原因：`gh api repos/oldyi317/TVL-Analysis/check-runs/<job_id>/annotations`；對照 runner 機器的
  `journalctl --list-boots` 與 job 的 started／completed 時間。筆電睡眠不算新 boot，`--list-boots` 看不出來，
  listener 的 `_diag` 日誌會跨越睡眠期持續。runner 迴圈日誌：`journalctl -u tvl-runner`。
- Actions 頁與 `gh run view <id> --log-failed` 對自架 runner（laptop job）的 run 常是空的；改抓整份日誌：
  `gh api repos/oldyi317/TVL-Analysis/actions/runs/<run_id>/logs > run.zip`，用 `python -I -c "import zipfile;zipfile.ZipFile('run.zip').extractall('run')"`
  解開（runner 機器沒裝 unzip），步驟輸出在 `run/0_update.txt`。
- runner 本機 `~/actions-runner/_diag/Worker_*.log` 只有程序起訖與 exit code，沒有步驟 stdout。
- 本機重現：**不要在 `/mnt/d/TVL-Analysis` 直接跑 `DRY_RUN=1 bash scripts/daily_update.sh`**，
  腳本結尾會 `git checkout -- data/db/tvl_database.db`，會把工作樹裡未 commit 的 .db 改動洗掉；
  先 `git clone /mnt/d/TVL-Analysis <暫存目錄>` 再在 clone 裡跑。

## 各步驟取頁失敗時會怎樣

對官網取頁都經過 `src/etl/official_site.py` 的 `fetch_html`。它只取頁，失敗一律拋例外；拿到失敗後怎麼辦由各步驟自己決定（#360）。唯一由 `fetch_html` 自己處理的是限流（#433，見表格下方「官網限流」）：

| 步驟 | 連線錯誤／逾時 | 官網回 4xx／5xx | 這一步怎麼結束 | 整輪每日更新 |
|---|---|---|---|---|
| 賽事列表 `schedule_crawler` | 記 error，該組別整頁跳過 | 同左 | 正常結束 | 繼續 |
| 賽季報名名單 `crawler` | 記 error，當成沒有這一頁 | 同左；探測用的 404 不記 log | 60 個隊伍頁全空才 exit 1，並略過 `db_loader` | 繼續 |
| 賽事結果 `match_crawler` | 記 error，當成空頁 | 往上拋，這一步什麼都不寫入 | 4xx／5xx 時 exit 1 | 4xx／5xx 時**失敗**，後面的步驟都不跑 |
| 單場數據 `match_stats_writer` | 記 error，該場略過 | 同左 | 有場次略過就 exit 1 | 繼續 |

「整輪」那一欄由 `scripts/daily_update.sh` 決定：賽事列表、賽季報名名單、單場數據、賽前勝率四步接了 `|| echo`，只有賽事結果那一步沒有。完整版與精簡版都會跑賽事結果，所以官網回 403 時每一輪都會失敗。

這些處置的出處：四步「失敗只記 log、不中止」寫在 `scripts/daily_update.sh` 各步驟上方的註解；賽季報名名單另見 ADR 0004，單場數據的逐場略過與 exit code 另見 `docs/ops/match-stats-dry-run.md`。賽事結果遇 4xx／5xx 往上拋、連線錯誤維持當成空頁，是 #289（commit `329f352`）定的。

### 官網限流（429）

官網從 2026-12-19 起對連續請求回 429。用四次被擋的 run 推估（不是官網公布的數字），大約每秒放行 1 個請求、可以先連發 10 個左右；12/18 以每秒 1.5 個請求還全數通過。`fetch_html` 因此做兩件事，數值都是 `src/etl/official_site.py` 開頭的常數：

- 相鄰兩次請求至少隔 1.5 秒，沒有內容的頁面也算。整包更新一輪大約 380 個請求，所以從 4 分鐘左右變成 10 分鐘左右。
- 收到 429 先等再試：有 `Retry-After`（秒數）照它等，沒有就依序等 15 秒、60 秒，並記一則 warning。兩次都還是 429，才把 429 當成表格裡的「官網回 4xx／5xx」交給那一步。403 與其他狀態碼不重試。
- 一個程序為 429 等待的總時間上限是 300 秒，用完之後的 429 不再等、直接交給那一步，免得賽季報名名單的 60 個隊伍頁各自等滿、超過 workflow 的 60 分鐘。

間隔與等待只在同一個程序內算；每日更新的每一步是各自的程序。429 的回應實際有沒有帶 `Retry-After` 還沒看到過。

賽事頁取樣（`match_page_sampler`）與比分對照紀錄（`score_recorder`）是量測用的，要看到官網原樣的回應，走的是不隔開、不重試的 `fetch_html_unpaced`：它們自己照表定的節奏取頁，拿到 429 就記成被擋。

已知的缺口（#360 查出，沒有改）：

- 賽事結果把連線逾時當成空頁，整輪不會失敗。指定日期時會多一則 warning「未取得比分，略過」，那一場等下一輪；區間掃描時算進連續空頁。
- 賽事列表與賽季報名名單被擋時，自己那一步不會讓整輪失敗，要靠同一輪的賽事結果那一步失敗才看得到。
- 官網若回 200、內容卻是封鎖頁，四個步驟都察覺不到：賽事列表記「解析出 0 場」，賽季報名名單記「無球員列表」，賽事結果當成空頁，單場數據記「缺少 boxscore_1 或球隊名」並略過該場。這種回應沒有實測到過，實測到的封鎖都是 403（ADR 0016）。

## 2026-09-29 ～ 2026-10-14 連續失敗紀錄（issue #23）

兩個獨立原因，runner 日誌（run 38520838587）與本機 `DRY_RUN=1` 重現的錯誤輸出尾段：

```text
# runner 2026-10-14 / 本機 2026-10-15 重現（stats_crawler --rosters）
  File ".../src/etl/stats_crawler.py", line 350, in fetch_match_list
    r.raise_for_status()
requests.exceptions.HTTPError: 404 Client Error: Not Found for url: http://114.35.229.141/Match.aspx?CupID=21
##[error]Process completed with exit code 1.

# 本機 2026-10-15 重現（match_crawler，官網當天剛上架新季賽程）
    "SELECT cup_id FROM seasons WHERE ? BETWEEN start_date AND end_date",
RuntimeError: 找不到涵蓋 2026-10-24 的賽季，請在 sql/schema.sql 的 seasons 種子與 DB 的 seasons 表新增該賽季。
```

1. 外部統計系統 `http://114.35.229.141` 所有 `.aspx` 頁面自 2026-09-29 起回 404（IIS 錯誤頁
   「檔案 '/Match.aspx' 不存在」，官網首頁連到的 `Default.aspx?CupID=21` 也一樣），但
   `_handler/*.ashx` 全部正常。`stats_crawler --rosters` 靠 `Match.aspx` 下拉選單列舉 MatchID，
   因此整步拋 `HTTPError 404`。修法：`fetch_match_list` 遇 404 改以 `Match.ashx` 從 1 逐號探測
   （查無該場回 HTTP 500），連續 120 個空號即停（2025-26 實測例行賽 1–108、季後賽 201–210，
   中間空 92 格），多花約 2 分鐘；若 `Match.aspx` 哪天回來，仍優先走下拉選單。
2. 官網 2026-10-15 上架 2026-27 賽程（`/game/330`、`/wgame/281` 起，首日 2026-10-24），
   `match_crawler` 的 `resolve_cup_id` 找不到涵蓋該日期的賽季而 `RuntimeError`。修法：
   seasons 種子加 `(22, '2026-27', '2026-07-01', '2027-06-30')`（官網標題「企業22年」）。

連帶兩件事：

- seasons 多了 22 之後 `seasons.json` 的 `current_cup_id` 變 22，首頁會指向 2026-27；
  web 的 styleguide 樣本改挑「最近有五支男隊的賽季」（`demoSeason`），不再直接用 current。
- **2026-27 男子組名單未定（開季後再核對）**：首批賽程出現四個 seed 沒有的隊名
  （三福產業、臺北鳳凰、新竹可利工程師、龍邁建設；官網單場頁 `/game/N` 誤植為「龍脈建設」，列表頁 `/schedule/115` 為正確的「龍邁建設」，補 team_seed 時兩個別名都要收），2025-26 的獅子王、臺北國北獅、桃園臺產
  沒出現；官網隊伍頁（`/team/N`）當時全部轉回首頁，查不到名單，無法判斷是改名還是新軍，
  使用者也說官網還在更新。因此**沒有**補 `sql/team_seed.sql`，這些場次在 DB 裡 `home/away_team_id`
  為 NULL（match_crawler 既有行為）；匯出器 `_group_matches` 會略過 team_id 為 NULL 的場次並
  log「隊伍未解析，略過匯出」，standings／box_scores 本來就略過。開季名單確定後補 seed
  （新隊給新 team_id；改名則把別名指到舊 team_id），下一次 daily-crawl 的 UPDATE 會自動刷新
  matches 的 team_id，不需手動回填。

## GITHUB_TOKEN push 與 pages.yml

依 GitHub 文件，runner 用 `GITHUB_TOKEN` push `.db` 後，GitHub 不會為該 push 建立其他 workflow 的 run
（防遞迴規則；`workflow_dispatch` 是例外），靜態站不會自動重建。`daily_update.sh` 因此在 push 後自己
`gh workflow run pages.yml --ref main`（workflow 以 `GH_TOKEN: ${{ github.token }}` 帶 token，
並需 `permissions: actions: write`）。實證方式：手動 `gh workflow run daily-crawl.yml` 後，
`gh run list --workflow=pages.yml --json event,headSha` 看該 push 的 sha 只有 `workflow_dispatch`、沒有 `push` 事件的 run。
實證結果（2026-10-15）：手動 `gh workflow run daily-crawl.yml` 成功
（https://github.com/oldyi317/TVL-Analysis/actions/runs/38665660363，比分新增 12 場、Match.ashx 探測 117 場、
登錄 3264 筆），runner 以 bot 身分 push `eca6f9b`；pages.yml 對該 sha **只有一個 `workflow_dispatch` 的 run**
（https://github.com/oldyi317/TVL-Analysis/actions/runs/38666534435，成功部署），沒有 `push` 事件的 run，
證實 GITHUB_TOKEN 的 push 不觸發 pages、腳本點火有效。

## main 的 CI 失敗 issue

`daily_update.sh` 觸發 `pages.yml` 之後也 `gh workflow run ci.yml --ref main`（啟動失敗只印訊息），不擋部署、事後檢查。
有 job 失敗會開一張「main 的 CI 失敗」issue（手動對 main 觸發的 run 也一樣）。原因可能是新資料、main 上的程式或偶發：
先重跑失敗的 job，通過就直接關掉；仍失敗才是真的壞了（之後每個 PR 的同一項檢查也會紅），看 log 分清是哪一邊，修好合併後關掉。
