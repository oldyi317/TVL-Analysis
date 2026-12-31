# 比分變化紀錄（#473）

比賽日把每一場進行中賽事的比分變化錄下來，存在 repo 的 `score-trace` 分支。為什麼這樣做見 ADR 0023；詞彙見 `CONTEXT.md`「比分變化紀錄」。

- 程式：`src/etl/score_trace.py`
- workflow：`.github/workflows/score-trace.yml`
- 備分支的 script：`scripts/trace-worktree.sh`
- 啟動它的設定：`score/wrangler.json` 的 `TRACE_TIME`、`TRACE_WORKFLOW`

## 平常怎麼跑

1. 比賽日台北 10:30，比分服務對 `score-trace.yml` 發 `workflow_dispatch`（當天沒有賽事就不發；讀不到賽事檔時照發）。
2. workflow 在 GitHub 雲端 runner 上取出 `score-trace` 分支，從 `main` 的資料庫讀當天的賽事與表定開賽時間。
3. 每一場從表定開賽時間起每 15 秒讀一次官網賽事頁，比分和上一筆不同才寫一筆。官網顯示打完就不再讀，那一場的檔 commit 並 push 一次。
4. 錄到第 320 分鐘（或台北時間午夜）就停，把手上的紀錄推上去。還有沒打完、也沒被停錄的賽事，而且還沒過午夜，就啟動下一棒（帶同一個日期）；否則整串結束。

錄製只推 `score-trace` 分支，用的是 `GITHUB_TOKEN`：`main` 不會多出 commit，不會觸發站台部署或其他 workflow。

## 紀錄在哪、長什麼樣

`score-trace` 分支，`<日期>/<game 或 wgame>_<賽事編號>.jsonl`，一場一個檔、一行一筆。這條分支和 `main` 沒有共同歷史。

```bash
git fetch origin score-trace
git show origin/score-trace:2027-01-02/game_351.jsonl
```

比分紀錄：

```json
{"at": "2027-01-02T14:03:15+08:00", "match": "game/351", "game_id": 351, "golden": false, "kind": "score", "set": 2, "home": 12, "away": 10, "sets": [[25, 20], [12, 10], [null, null], [null, null], [null, null]]}
```

| 欄位 | 內容 |
|---|---|
| `at` | 讀到的時間（台北時間） |
| `match`、`game_id` | 官網賽事頁的路徑與賽事編號；男子組是 `game/…`，女子組是 `wgame/…` |
| `golden` | 是不是黃金決勝局 |
| `kind` | `score` 比分、`error` 讀取失敗、`blocked` 被官網擋下 |
| `set`、`home`、`away` | 第幾局（最後一個有分數的局）與那一局兩隊的分數；主隊在前 |
| `sets` | 五局各自的比分，照官網原樣；官網那一格不是數字就是 `null` |

`error` 與 `blocked` 沒有比分欄位，改帶 `status`（官網回的狀態碼，沒有回應時是 `null`）；`error` 另帶 `error`（錯誤文字）。`blocked` 是官網回 403、429，或回 200 但頁面沒有比分表。這兩種的 `golden` 是那一場上一次讀到的值，還沒讀到過就是 `null`。

每一場的第一筆是基準（還沒開打時是 0:0）。比分倒退（官網更正）照實寫一筆，前面的紀錄不改。

## 怎麼讀統計

每一棒的執行摘要（run 頁面的 Summary）有當天到那一刻為止每一場的統計。最後一棒的摘要就是整天的。

| 項目 | 意思 |
|---|---|
| 比分紀錄 | 比分紀錄的筆數 |
| 一次跳超過 1 分 | 相鄰兩筆比分紀錄之間，各局兩隊分數合計的增加量加起來超過 1 的次數。同一局一次多 2 分算一次；換局時漏掉的那一分也算（上一局多 1 分、下一局已經 0:1）。這個數字大，表示 15 秒不夠密 |
| 比分倒退 | 相鄰兩筆之間，任何一局任何一隊的分數變小的次數 |
| 讀取失敗、被擋 | `error`、`blocked` 的筆數 |
| 打完 | 最後一筆比分紀錄是不是已經分出勝負 |
| 最後一筆各局比分 | 最後一筆比分紀錄裡有分數的各局 |
| 與資料庫比對 | 最後一筆的各局比分和 `matches` 表的每局最終比分相同、不同，或資料庫還沒有比分 |

錄製當下資料庫通常還沒有賽果，「與資料庫比對」會是「資料庫還沒有比分」。等每日更新把賽果寫進 `main` 之後在本機重算：

```bash
git pull                                              # main 要有當天的賽果
git fetch origin score-trace
git worktree add /tmp/score-trace origin/score-trace
python -m src.etl.score_trace summary --out /tmp/score-trace --date 2027-01-02
git worktree remove /tmp/score-trace
```

## 怎麼手動啟動

GitHub 的 Actions 頁面選 `score-trace`、按 **Run workflow**，或：

```bash
gh workflow run score-trace.yml --ref main                     # 錄台北今天
gh workflow run score-trace.yml --ref main -f date=2027-01-02  # 指定日期
gh workflow run score-trace.yml --ref main -f dry_run=true     # 不 commit、不 push、不接續
```

- 只能錄當天。`date` 是過去的日期時一場都不讀就結束（已過那一天的午夜）；是未來的日期時錄製步驟直接以失敗結束。`date` 是給接續的下一棒用的，手動啟動通常留空。這張票不回補過去的賽事。
- 同一時間只會有一棒在跑，排隊的也只留一個：已有一棒在跑時，新啟動的排在後面；這時再有一個啟動（含前一棒自己啟動的下一棒），先前排隊的那個會被取消。哪一個留下來都一樣，每一棒都從分支上既有的檔接著錄。
- 比賽日不要在 10:30 之前手動跑 `dry_run`：它佔著同一個位置，最長 320 分鐘，10:30 的正式錄製要等它結束才開始。要試就挑沒有賽事的日子。
- 重複啟動不會重寫：比分沒變就不寫，已經打完的場次不讀。
- 第一次啟動（遠端還沒有 `score-trace` 分支）會開出這條分支、放一份 README 並推上去；推不上去在「備好 score-trace 分支的工作目錄」那一步就失敗。`dry_run` 時不推。

## 出錯怎麼查

- **當天沒有紀錄**。先看 Actions 有沒有 `score-trace` 的 run。沒有：比分服務 10:30 沒有發出去，查法同每日更新（`docs/ops/daily-crawl.md`，`bash scripts/trigger-check.sh` 只看每日更新，這一支要直接看 Actions 列表），再手動啟動。有但很快結束：log 會印「沒有賽事」，表示 `main` 的資料庫裡當天沒有帶開賽時間的賽事。
- **某一場有很多 `blocked` 或 `error`**。每次失敗後那一場暫停 60 秒；連續 10 次就在這一棒停錄，log 印「停錄」。其他場不受影響。下一棒會重新試；只剩被停錄的場次時不會有下一棒，要補就在當天午夜前手動啟動。官網從 2026-12-19 起會回 429，背景見 `docs/ops/daily-crawl.md`。
- **run 以失敗結束、log 有「push 失敗」**。紀錄 commit 在 runner 本機，推不上 `score-trace` 分支（每次發佈會試 3 次）；一棒結束時還是沒推成功，那一棒沒推的紀錄就遺失了，下一棒照常啟動。確認 workflow 的 `contents: write` 還在、分支沒有被設成受保護。
- **備分支那一步失敗**。`scripts/trace-worktree.sh` 查不到遠端有沒有 `score-trace` 分支時會直接失敗，不會另開一條新的歷史。通常是暫時的網路問題，重新啟動即可。
- **錄製那一步中途失敗**（不是 push 失敗）。不會啟動下一棒，要在當天午夜前手動再啟動一次；過了午夜就錄不到了。
- **比賽日有一場延期或沒有開打**。那一場會一直讀到午夜，每 15 秒一次；官網一直是 0:0，所以只會有第一筆基準。
- **當天才加進賽事列表的場次沒有紀錄**（例如黃金決勝局）。賽事清單在每一棒開始時從 `main` 的資料庫讀一次；之後才進資料庫的場次，要等下一棒才會錄，清單上的場次都打完就不會有下一棒。看到就在當天午夜前手動啟動。
- **「與資料庫比對」是「不同」**。先看那一場的最後幾筆：錄製在官網顯示打完的那一刻就停，官網事後更正比分不會被錄到。紀錄不改，以資料庫為準。

## 比分服務的部署順序

`score-trace.yml` 要先在 `main` 上，才能部署帶 `TRACE_TIME`、`TRACE_WORKFLOW` 的比分服務；順序反了，10:30 那次啟動會收到 404（每日更新的啟動不受影響）。部署步驟見 `docs/ops/daily-crawl.md`。要暫停自動錄製，把 `TRACE_TIME` 改成不會出現的值（例如 `--var TRACE_TIME:off`）再部署。
