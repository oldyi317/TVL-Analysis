# 交付指標：用語與量法

本檔記本 repo 開發流程的交付指標（對應 DORA 的五項指標）。量的是程式變更怎麼送上線，不是球賽資料，所以用語不放 `CONTEXT.md`。算法、標記方式與被否決的做法見 ADR 0018。

變更失敗率、重工率、恢復時間靠 `incident` label 標記，只從 2026-12-02 起有值，更早的月份是「沒有資料」，不是 0。交付頻率與前置時間從 2026-10-21 起可回溯。

## 用語

**交付指標**:
衡量本 repo 程式變更送上線快不快、穩不穩的五項數字：交付頻率、前置時間、變更失敗率、重工率、恢復時間。單說「指標」指球員與球隊的技術數據（ADR 0017），不指這五項。
_Avoid_: 指標、DORA 指標、交付效能

**交付**:
一個 PR 合併進 `main`。靜態站在合併後自動上線；`push/`、`score/` 要等維護者手動部署才上線，仍以合併算一次交付。爬蟲 bot 直接 push 的每日更新不是交付。「部署」保留給把網站或服務推上線的動作，不拿來稱呼交付。
_Avoid_: 部署、上線、release

**合併時間**:
一次交付的時刻，即 PR 合併進 `main` 的時間。
_Avoid_: 部署時間、上線時間

**交付頻率**:
一段期間內的交付次數，不除以任何分母。每日更新的次數另列參考，不併入。對應 DORA 的 Deployment frequency。
_Avoid_: 部署頻率、部署次數

**前置時間**:
一次交付從 PR 第一個 commit 到合併時間的長度。對應 DORA 的 Change lead time。
_Avoid_: lead time、交付時間、週期時間

**救火 PR**:
為了處理上線後需要立即介入的問題而做的 PR，revert 或修正都算。掛 `incident` label，內文寫 `Fixes-deploy: #<失敗交付>` 與 `Detected: YYYY-MM-DD HH:MM`。救火 PR 本身也是一次交付。
_Avoid_: hotfix PR、incident PR、緊急修正

**失敗交付**:
被至少一個救火 PR 的 `Fixes-deploy` 指到的交付。同一次交付被多個救火 PR 指到，仍算一次。
_Avoid_: 失敗部署、壞掉的 PR

**變更失敗率**:
失敗交付的數目除以交付次數。對應 DORA 的 Change fail rate。
_Avoid_: 失敗率、部署失敗率

**重工率**:
救火 PR 的數目除以交付次數。對應 DORA 的 Rework rate。
_Avoid_: 返工率、rework

**發現時間**:
救火 PR 內文 `Detected:` 寫的時刻，即維護者察覺失敗交付出問題的時候，不是出問題的那次合併時間。
_Avoid_: 出事時間、事故時間

**恢復時間**:
從發現時間到救火 PR 合併時間的長度。對應 DORA 的 Failed deployment recovery time。
_Avoid_: MTTR、修復時間
