---
status: accepted
date: 2026-12-02
---

# 交付指標以 PR 合併進 main 為交付，失敗靠 incident label 與 Fixes-deploy 標記

要按月追蹤本 repo 的交付指標（對應 DORA 的五項指標），好看出 agent 協作下送上線的快慢與穩定度有沒有變。DORA 只給定義，沒規定什麼算一次部署、怎麼判定部署失敗、恢復時間從哪裡起算，這三件要自己定。用語見 `docs/ops/delivery-metrics.md`；它們不進 `CONTEXT.md`，因為那份詞彙表的範圍是球賽資料與對球迷的呈現，而且裡面的避用詞會套到全 repo 的程式碼與草稿上。

決定：

- **交付＝一個 PR 合併進 `main`**。`pages.yml` 在 push 到 `main` 時建置並部署靜態站，所以對靜態站來說兩者等價。
- **排除爬蟲 bot 的每日更新**：`github-actions[bot]` 的「chore: 每日自動更新」直接 push 到 `main` 也會觸發部署，但那是資料更新，不是程式變更。次數另列參考。
- **交付頻率**：期間內的交付次數，不除分母。
- **前置時間**：PR 第一個 commit 到合併。DORA 的起點是「committed to version control」，與此一致。
- **失敗的標記**：救火的 PR（revert 或修正）掛 `incident` label，內文寫 `Fixes-deploy: #<出事的 PR>` 與 `Detected: YYYY-MM-DD HH:MM`。
- **變更失敗率**：被 `Fixes-deploy` 指到的不重複 PR 數 ÷ 交付次數。
- **重工率**：掛 `incident` 的 PR 數 ÷ 交付次數。
- **恢復時間**：`Detected:` 的時刻到救火 PR 合併。
- **資料來源**：GitHub API 列出已合併進 `main` 的 PR。

被否決的做法：

- **grep commit 訊息找 hotfix 或 revert**：本 repo 沒有 hotfix 標記，修正都寫成 `fix(...)`，混著一般需求修改。歷史上 3 筆含 revert 的 commit 都不是線上事故：#259 是故意弄壞 CI 再 revert 驗證，#258 是退回 CI 設定。
- **用 PR 標題前綴標記失敗**：變更失敗率的分子要對到哪一次交付出事，標題前綴回推不到；`Fixes-deploy` 可以。
- **數 `git log --merges`**：11-03 以前的 PR 多是 squash merge，也有直接 push 的，會漏算。依 GitHub API，合併進 `main` 的 PR 在 2026-10 有 15 個（10-21 起）、2026-11 有 104 個。
- **恢復時間從出事那次合併起算**：潛伏好幾週才發現的 bug 會把數字灌大，量到的是潛伏期，不是恢復速度。

## Consequences

- `push/`、`score/` 合併後要等維護者手動部署才上線，這兩處的前置時間比實際上線早，偏短。照實接受，不另外量 wrangler 部署。
- `incident` label 在 2026-12-02 才建，更早的交付就算出過事也沒有標記。變更失敗率、重工率、恢復時間只從 2026-12-02 起有值，更早的月份是「沒有資料」，不是 0；交付頻率與前置時間從 2026-10-21 起可回溯。
- 樣本小：以 11 月的量，一次失敗約等於 1 個百分點；量少的月份一次就差好幾個百分點。只看計數與月趨勢，只跟本 repo 自己的過去比，不拿 DORA 的分群表當成績單。
- 交付頻率不當目標：agent 很容易做出一堆小交付把它灌高。PR 大小一起追蹤，作為小批次的領先指標，算法由統計腳本的 spec 定。
- 救火 PR 的標記靠人寫；漏掛 label 就少算一次失敗。要有 CI 檢查：掛 `incident` 的 PR 必須有 `Fixes-deploy` 與 `Detected`。
