# 比分服務

Cloudflare 每分鐘呼叫一次 `tvl-score`。排程使用事件的預定時間換算台北日期。整包每天啟動；精簡版只在當天有賽事或賽事檔無法讀取、解析時啟動。其他分鐘不發請求。當天有賽事（或賽事檔無法讀取、解析）時，另在 `TRACE_TIME` 啟動一次比分紀錄（`TRACE_WORKFLOW`）。

正式站與預覽站可用 `GET /scores` 讀台北今天的即時比分。對外網址是 `score.vstat.tw`，由 `wrangler.json` 的 `routes` 綁定。允許的來源可跨網域讀取 JSON，其他來源、缺少來源、其他路徑或方法都回 404。關閉讀取時回空清單，`next_read_seconds` 為 null。啟用時，這個欄位表示隔幾秒再讀，當天已經沒有賽事要抓時也是 null。

| 設定 | 預設值 | 用途 |
| --- | --- | --- |
| `SCORES_ENABLED` | `true` | 啟用有人讀取時向官網抓比分 |
| `SCORES_ORIGINS` | `https://vstat.tw,https://tommyyi0317.github.io` | 可讀來源，以半形逗號分隔 |
| `SCORES_FETCH_SECONDS` | `15` | 同一場兩次向官網抓取至少相隔的秒數，下限 15 秒 |
| `SCORES_READ_SECONDS` | `15` | 告知頁面隔幾秒再讀，下限 15 秒 |
| `SCORES_WINDOW_HOURS` | `5` | 從表定開賽起最多抓幾小時 |
| `FULL_TIME` | `09:23` | 每日整包的台北時間 |
| `SLIM_TIMES` | `15:30,18:30,21:15` | 精簡版的台北時間，以半形逗號分隔，每項使用 HH:MM |
| `FEED_URL` | `https://vstat.tw/push/matches.json` | 網站已發佈的推播賽事檔 |
| `GITHUB_REPO` | `oldyi317/TVL-Analysis` | 要啟動 workflow 的擁有者與 repo |
| `GITHUB_WORKFLOW` | `daily-crawl.yml` | 在 main 分支上啟動的 workflow 檔名 |
| `TRACE_TIME` | `10:30` | 比賽日啟動比分紀錄的台北時間，使用 HH:MM，要早於當季最早的表定開賽時間 |
| `TRACE_WORKFLOW` | `score-trace.yml` | 在 main 分支上啟動的比分紀錄 workflow 檔名 |
| `DRY_RUN` | `false` | 布林值。啟用時送出 `dry_run: true`；關閉時沿用 workflow 的寫入設定 |
| `GITHUB_TOKEN` | secret（不放設定檔） | 呼叫 GitHub workflow dispatch 的 fine-grained token，限目標 repo，Actions 權限為 write |

設定值放在 `wrangler.json` 的 `vars`；部署步驟、secret 怎麼產生與更換見 `docs/ops/daily-crawl.md`「比分服務」。即時比分的開關、間隔怎麼改與怎麼排查見 `docs/ops/daily-crawl.md`「即時比分」。GitHub 回非成功狀態時，每次排程最多嘗試三次，最後一次仍失敗就回報錯誤。

有人讀取時才抓比分。每次向官網發出的請求在 10 秒後逾時。Cache API 將推播賽事檔保留 60 秒，每場的上次嘗試時間與比分則保留到台北午夜。官網暫時讀不到或還沒有分數時，回傳上一次讀到的比分與它原本的時間。快取每個機房各一份，可能提早消失，沒有資料庫。同一執行個體內同時讀同一場會共用一次官網請求。自訂網域支援快取；`*.workers.dev` 上快取也有作用（2026-12-14 暫時部署實測），本機的快取行為尚待確認。推播賽事檔用發送服務的 `parseFeed` 檢查（不用 schema），官網頁面只解碼比分表所在的尾段（找不到才讀整份），兩者都是為了降低 CPU 時間（免費方案每次 10 毫秒；量測在 #398）。

每次對官網的請求印一行 JSON。`match` 是官網路徑（如 `game/351`），`status` 是 HTTP 狀態碼（未收到回應為 null），`duration_ms` 是讀取和解析耗時，`parsed` 表示讀到可解析的比分表（含空表），`state` 是這一次解析出來的狀態（`unplayed` 沒有局分、`ongoing` 進行中、`finished` 打完；沒解析到為 null），`sets` 是這一次解析出來的各局比分（每局一組 `[主隊, 客隊]`，沒有局分為 `[]`，沒解析到為 null），`colo` 是執行機房代號（未提供為 null）。`state` 與 `sets` 記的是官網頁面當下的內容；讀到沒有局分或沒解析到時，回給頁面的仍是上一次保留的比分。過去的紀錄怎麼查見 `docs/ops/daily-crawl.md`「即時比分」。

在本目錄用 Node.js 24 執行 `npm ci`、`npm run check`、`npm test`。
