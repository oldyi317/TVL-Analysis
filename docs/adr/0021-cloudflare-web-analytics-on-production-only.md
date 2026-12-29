---
status: accepted
date: 2026-12-28
---

# 只在正式站用 Cloudflare Web Analytics 統計造訪

網站原本沒有任何流量統計：GitHub Pages 不提供存取紀錄，repo 的 Traffic 頁算的是 GitHub 上的 repo 頁面。維護者要看得到每天多少次瀏覽、哪些頁最多人看、從哪個網站連進來、用什麼裝置。這是網站第一次載入第三方 script、第一次把造訪資料送給第三方，所以留這份紀錄。

決定：**在正式站 `https://vstat.tw` 嵌入 Cloudflare Web Analytics**。官方文件（2026-12-28 查）寫它不使用 cookie 與 `localStorage`，不做裝置識別。

- **手動嵌入**。`vstat.tw` 的 DNS 紀錄不經 Cloudflare 代理（ADR 0013、ADR 0019），不能用後台的自動注入。
- **只在正式站載入，看 hostname，不用建置變數**。頁面載入後，hostname 恰好是 `vstat.tw`（和 `SITE_URL` 同一個）才把統計 script 加進頁面（`web/src/lib/analytics.ts`）。預覽站、本機、e2e、CI 的 hostname 不對，不會載入；`pages.yml` 不用改。一定要自己擋：Cloudflare 對站台的 hostname 用後綴比對，任何 `*.vstat.tw` 送來的都會收下。
- **停在首頁（`/`）與 `/matches/` 時不載入，轉到分組頁之後才載入**。這兩頁只負責轉址：主畫面圖示從 `/` 啟動，通知點下去開的是 `/matches/`。2026-12-28 用 Chromium 實測：統計 script 比轉址先執行時，它先替轉址頁記一次瀏覽，轉完再替分組頁記一次（實測用本機副本代替已在瀏覽器快取的 script，並把轉址拖慢 1.5 秒）；script 比轉址晚到時只記分組頁那一次。等轉完才載入，從這兩個入口進站一律只在分組頁記一次。
- **站上的說明放在全站頁尾**，和非官方聲明、商標那幾行同一種小字。不另開頁面，不做退出開關。文字是這兩句，改之前先改這份紀錄：
  > 本站用 Cloudflare Web Analytics 統計造訪次數、看了哪些頁、從哪個網站連進來與裝置種類。它不使用 cookie，不在你的裝置上存任何東西，也不做裝置識別。

  （2026-12-29 補充：原初放在全站頁尾，#453 新增「關於本站」頁（`/about/`）後，#455 精簡全站頁尾，這兩句說明改集中放在 `/about/`（兩句文字維持不變），不再於每一頁頁尾重複；詳見 ADR 0022。）
- **數字只在 Cloudflare 後台看**，不自動拉下來、不寫進月報、不顯示在站上。去哪裡看見 `docs/ops/web-analytics.md`。

## Considered Options

- **Google Analytics**（否決）。要放 cookie 同意橫幅。
- **把 `vstat.tw` 改成經 Cloudflare 代理**（否決）。ADR 0019 已經否決。
- **自己架統計**（否決）。要多一個服務。

## 接受的缺口

- 裝了擋廣告外掛的訪客不會被計入，數字是下限；不把統計請求繞經自己的網域。
- 頁面啟動完成之前就離開的訪客不會被計入（script 是頁面載入後才加的）。
- 離線時的瀏覽不計、不補送。
- 資料只留六個月，暫時不做跨季比較。
- 排行榜的位置篩選（`?pos=`）各位置會併成同一頁。

實作時多出的兩條（2026-12-28）：

- 統計 script 載入之後，在站內點站名或「回首頁」回到 `/`，這一下會記兩次瀏覽：`/` 一次、轉到的分組頁一次（Chromium 實測）。站內換頁由那支 script 自己追蹤，這次不處理；後台看到的 `/` 都是這種站內點擊。
- 開站當下離線或統計 script 被擋，這一次開啟之後就算連上網，站內換頁也不計，重新整理後才計。script 只加一次，載入失敗不重試。

## Consequences

- 正式站的訪客瀏覽器會向 `static.cloudflareinsights.com` 載入 script，並把統計送到 `cloudflareinsights.com`。
- 站台的 token 會出現在頁面原始碼。它是公開值，直接寫進 repo，不放 secret。
- 未確認：用量有沒有上限；Cloudflare 會不會處理或保存 IP（例如用來推算國家）。2026-12-28 查官方文件沒查到。
