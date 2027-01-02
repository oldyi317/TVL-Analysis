# 造訪統計：Cloudflare Web Analytics 維運

正式站 `https://vstat.tw` 用 Cloudflare Web Analytics 統計流量。為什麼選它、接受哪些缺口見 [ADR 0021](../adr/0021-cloudflare-web-analytics-on-production-only.md)。訪客搜什麼字找到本站在 Google Search Console 看，它靠一筆 DNS 的 TXT 紀錄驗證，見最後一節。

## 去哪裡看數字

1. 用維護者的帳號登入 Cloudflare 後台。
2. 進 **Web Analytics** 頁（直達：<https://dash.cloudflare.com/?to=/:account/web-analytics>）。
3. 在站台清單選 `vstat.tw`。要改站台設定，按站台卡片裡的 **Manage site**。

看得到瀏覽與造訪次數、哪些頁最多人看、從哪個網站連進來、用什麼裝置。數字只在這裡看，不寫進月報，也不顯示在站上。

## 兩個指標

| 後台名稱 | 意思 |
|---|---|
| Page views（瀏覽） | 看了一頁算一次。站內換頁也算。 |
| Visits（造訪） | 來源網站不是本站的那次瀏覽。站內換頁不算。 |

後台沒有「不重複訪客」，造訪次數不是人數。

## 數字怎麼讀

數字大致是下限。下面這些情況不會被計入：

- 裝了擋廣告外掛的訪客不會被計入。
- 頁面啟動完成之前就離開的訪客不會被計入。
- 離線時的瀏覽不計、不補送。
- 開站當下離線，這一次開啟之後就算連上網，站內換頁也不計，重新整理後才計。

會多算的只有一種：在站內點站名或「回首頁」回到首頁，這一下記兩次瀏覽，`/` 一次、轉到的分組頁一次。後台看到的 `/` 都是這種站內點擊。

另外：

- 從首頁（`/`，主畫面圖示的啟動頁）或通知連結（`/matches/`）進站，只在轉到的分組頁記一次：這兩頁只負責轉址，轉完才載入統計 script（原因見 ADR 0021）。
- 不記 query string，排行榜各位置（`?pos=`）併成同一頁。
- 最後一頁的資料在訪客離開分頁時才送出。
- 只能查最近六個月。要做跨季比較得在期限內自己抄下來。
- 七天後資料會彙整成約 10% 的取樣。

## 哪些環境不送統計

只有 hostname 恰好是 `vstat.tw` 才載入統計 script（`web/src/lib/analytics.ts` 的 `shouldLoadAnalytics`）。

| 環境 | 原因 |
|---|---|
| 預覽站（`tommyyi0317.github.io`） | hostname 不是 `vstat.tw` |
| 本機開發與預覽（`localhost`） | 同上 |
| e2e 與 CI | 同上 |
| `www.vstat.tw`、其他 `*.vstat.tw` | 同上。Cloudflare 用後綴比對，送出去就會被收下，所以要在程式裡擋 |

## 想停掉統計

1. 拿掉 `web/src/routes/+layout.svelte` 裡的 `startAnalytics()` 呼叫，以及 `web/e2e/analytics.e2e.ts` 裡檢查正式站會載入的那幾條測試。
2. 同一次改掉頁尾（`web/src/lib/components/SiteFooter.svelte`）講統計的兩句說明，以及檢查它們的測試。
3. 合併進 `main`，等 `pages.yml` 部署完。訪客手上的舊版換掉之前仍可能送出統計，換版機制見 `docs/ops/service-worker.md`。
4. 不再需要這個站台時，到 Cloudflare 後台刪掉它。

## token 與 site tag

2026-12-28 建的站台，`host` 是 `vstat.tw`，不自動注入。

| 名稱 | 值 | 用途 |
|---|---|---|
| token | `0f61c0793292414da311bb4aa3bea43e` | 頁面送統計時帶的值，寫在 `web/src/lib/analytics.ts` 的 `TOKEN`。公開值，頁面原始碼看得到 |
| site tag | `c3f8662c6d924f57af6c34fcdb4c2231` | Cloudflare 端識別這個站台 |

重建站台會拿到新的 token，要改 `TOKEN` 與 `web/e2e/analytics.e2e.ts` 裡對照的值再部署。

## 搜尋字詞：Google Search Console

Cloudflare Web Analytics 看得到訪客從哪個網站連進來，看不到搜了什麼字。這一塊在 Google Search Console 看（#451）：本站在 Google 搜尋的曝光、點擊與搜尋字詞。

1. 用維護者的 Google 帳號開 <https://search.google.com/search-console>。
2. 資源選 `vstat.tw`。它是「網域」類型的資源，`www` 與其他子網域都算在內。

驗證靠 `vstat.tw` 的一筆 DNS 紀錄，2026-12-30 加在 Cloudflare 的 DNS：

| 類型 | 名稱 | 內容 |
|---|---|---|
| TXT | `vstat.tw` | `google-site-verification=TLdiMZFk_BZfjJSJ_hWRmMdT1HLgKBYaDyVVeqoCNBE` |

這筆 TXT 要一直留著：刪掉之後 Search Console 的驗證會失效，資料就看不到了。誤刪就照上表加回去，再到 Search Console 重新驗證。這個值本來就公開在 DNS 上，不是 secret。

站上沒有放驗證檔，頁面也沒有加驗證用的 meta 標籤。
