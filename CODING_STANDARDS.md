# 寫碼規範

審查時逐條對這份檔。能交給工具檢查的規則不寫在這裡（行尾由 `.gitattributes` 管，避免詞由 `tests/test_vocabulary.py` 管，e2e 的匯入規則由 `web/e2e/imports.test.ts` 管）。

## Python

- import 一律走 `from src.utils...` 絕對路徑，從 repo 根目錄執行。
- 共用常數（隊伍對照表、headers、DB 路徑）只放 `src/utils/constants.py` 與
  `src/utils/db_config.py`，個別檔案引用它們，不各自複製一份。
- 指標的分子分母只寫在 `src/export/metrics.py`。
- DB 連線用 `src/utils/db_config.get_connection()`（有開 `PRAGMA foreign_keys`），
  取代裸用 `sqlite3.connect()`。
- Schema DDL 的唯一來源是 `sql/schema.sql`，爬蟲引用它，不自己寫 CREATE TABLE。

## 依賴

- Python 依賴只有一份 `requirements.txt`（爬蟲、模型重訓、pytest 全在裡面，每日更新的雲端
  runner 與 CI 都照它安裝，本機與筆電 runner（備援期）用 venv）。
- pages.yml 的匯出器只用標準庫、不裝 pip 套件；`src/export/` 與它匯入的模組維持只用標準庫。
- 前端依賴在 `web/package.json`，改動要考慮 pages.yml 的 `npm ci`。

## 文案與語言

- UI 文案、註解、commit message 用繁體中文。

## 風格

- 程式保持簡單：解決眼前這張票的需求，票沒要求的參數、抽象、設定留到真的需要時再加。
- 註解與 docstring 只寫程式本身看不出來的事（原因、限制、踩過的雷）。
- 函式小而專注；early return 優於巢狀條件。
- 縮排沿用檔案既有風格。`web/` 的排版由 prettier 決定（設定在 `web/.prettierrc`）：在 `web/` 下 `npm run lint` 檢查、`npm run format` 修。Python 只過 `ruff check`，不跑 `ruff format`：它沒有接進 `verify.sh` 與 CI，現有的檔大多不符。

## Shell 腳本

- 給別的腳本 `source` 的函式庫（`scripts/machine-lock.sh`）要能在 `set -euo pipefail` 底下被呼叫，訊息印到 stderr，不設 EXIT trap：呼叫端自己有 trap，也可能 `exec` 成別的程式。
- 環境變數的說明只寫在定義它的那支腳本開頭，用到它的腳本指過去。
- 讀別的程序也會寫的檔（`<鎖檔>.holder`）時逐行切欄位，不 `source`、不 `eval`。

## 測試

- 測試不寫檔到 repo 外，也不留除錯用截圖；截圖腳本不進 commit。
- 測腳本時把它複製到 `tmp_path` 底下的假 repo，外部命令換成 PATH 上的假執行檔（樣板：`tests/test_e2e_script.py`）；測試起的程序在 `finally` 收掉，只收自己記下的 pid 或 process group。
- 秒數的斷言只比相對大小或下界（「總秒數小於等鎖的秒數」），不寫死上界：`verify.sh` 讓 pytest 和網站那一串同時跑，機器忙時會超過。
- 端對端測試使用真實匯出資料，跳過測試一律透過 `web/e2e/helpers.ts` 的 `skipIf` 標明類別：「季節」表示隨當季進度會執行，「稀有樣本」表示需要特定樣本，任何一季都可能沒有。若只有資料整體為空才會跳過，改用 `assert.ok` 確認資料存在。只在稀有樣本出現的畫面，優先在元件或頁面旁手寫資料做渲染測試，避免在端對端測試裡加入條件。

### 跨套件的合約

| 合約 | 擁有者 | 跨過去的測試 |
|---|---|---|
| 推播賽事檔 | `web/schema/push_matches.schema.json` | 發送服務的假資料由 `push/test/feed-fixture.ts` 產生，每次都對 schema 驗；`push/test/feed.test.ts` 確認同一批邊界值在 schema 與 `parseFeed` 的判定一致 |
| 推播訂閱的登記內容 | 發送服務的登記入口（`push/src/validate.ts`） | `push/test/subscriptions.test.ts` 匯入網站的 `registerBody`（`web/src/lib/pushPrefs.ts`），送進真正的登記入口 |
| 通知內容 | 發送服務的 `payloadOf`（`push/src/text.ts`） | `web/src/lib/pushFallback.test.ts` 用發送服務組出來的內容測後備顯示 |
| 名額已滿的回應 | 發送服務的登記入口（`push/src/index.ts`） | `push/test/subscriptions.test.ts` 把登記入口在推播訂閱滿 500 筆時實際回的回應交給網站的 `isLimitReached`（`web/src/lib/pushPrefs.ts`），要認得出來 |
| 即時比分回應格式 | `web/schema/current_scores.schema.json` | `score/test/scores.test.mjs` 驗證讀取入口實際回傳的 JSON |
| 官網賽事頁解析與勝局判定 | `tests/fixtures/match_page_samples.json` | `tests/test_match_page_samples.py` 與 `score/test/matchPage.test.mjs` 對同一批頁面比較各局比分、勝局數、黃金決勝局與狀態 |
| 站上賽前勝率說明裡的交叉驗證準確率 | 出貨的 pkl（`cv_accuracy_mean`） | `tests/test_prediction_artifact.py` 讀 `web/src/lib/match.ts`，說明文字裡的數字要等於 `cv_accuracy_mean` 四捨五入到小數兩位；重訓後兩邊一起改 |
| 即時比分的讀取時窗 | `score/wrangler.json` 的 `SCORES_WINDOW_HOURS` | `web/src/lib/currentScores.test.ts` 讀設定檔的值，頁面的讀取計畫在距表定開賽剛好那麼多小時仍讀、再晚就不讀；改設定值時頁面的 `READ_WINDOW_MS` 一起改 |

- 改其中一邊時，另一邊的測試會失敗，這是刻意的；三個套件的測試 `bash scripts/verify.sh` 都會跑。
- 推播賽事檔的三個連結另由 `web/e2e/matches.e2e.ts` 確認在建好的站上打得開。
- 比分服務的定時觸發在執行期直接用 schema 驗（`score/src/schedule.ts`），不在這張表裡。即時比分的讀取（`score/src/scores.ts`）用發送服務的 `parseFeed`，不用 schema：用 schema 驗整份賽事檔在 Cloudflare 上一次要 10–24 毫秒，超過免費方案每次 10 毫秒的 CPU 時間（#398）。
- `push/`、`score/` 的單元測試跑在 Node，測不到 Cloudflare 執行環境才有的限制。把全域的 `fetch` 放進物件屬性時包一層 `(input, init) => fetch(input, init)`，直接放會在呼叫時丟 `Illegal invocation`。改到 `score/` 的入口或讀取路徑時，照 `docs/ops/daily-crawl.md`「改了讀取的程式之後怎麼實測」用暫時部署實際讀一次。
