---
status: accepted
date: 2026-12-02
---

# vstat.tw 維持不經 Cloudflare 代理，Security Insights 的代理相關項目接受風險

ADR 0013 決定網站本體的 DNS 紀錄不經 Cloudflare 代理，讓 GitHub 直接簽發與續期憑證。2026-12-02 Cloudflare Security Insights 掃描 vstat.tw，列出：A／AAAA／`www` CNAME 不經代理（9 列，Moderate）、沒有 HSTS、沒開 Bot Fight 模式、沒開 AI 迷宮、沒開 Turnstile、沒有 security.txt、帳號沒開 MFA。Cloudflare 會定期重掃，同樣的項目會再出現。這份記錄哪些刻意不改、為什麼。

決定：

- **主網域與 `www` 維持 DNS-only**。8 筆 A／AAAA 指向 GitHub Pages 共用的公開 IP（`185.199.108–111.153`、`2606:50c0:8000–8003::153`），`www` 的 CNAME 指向 `oldyi317.github.io`。報告說的「原點 IP 曝光」是 GitHub 的 IP，不是自己的機器；被打的話由 GitHub 承受。
- **HSTS、Bot Fight 模式、AI 迷宮不開**。它們都作用在經過 Cloudflare 的流量上，DNS-only 的紀錄 Cloudflare「does not route HTTP/HTTPS traffic through its network」（Cloudflare 文件 *Proxy status*），開了也不生效。
- **Turnstile 不做**。站上唯一的表單是推播訂閱（`POST /subscribe`），加了會讓訂閱多一關，目前沒有被灌的跡象。
- **放 security.txt**（`web/static/.well-known/security.txt`），聯絡管道是 GitHub 的私密弱點回報，不露出 email。`Expires` 一年一換，由 `domain-expiry.yml` 的 `security-txt` job 在剩不到 60 天時開 issue 提醒（#388）。
- **Cloudflare 帳號開 MFA**。帳號被盜可以改 DNS、動發送服務與比分服務的 secret，這一項不屬於接受風險。

被否決的做法：

- **改經代理（橘雲）**：多一層邊緣快取，service worker 與 `_app/version.json` 的換版時間要重新驗（`docs/ops/service-worker.md`）；GitHub Pages 憑證續期與 SSL 模式（要 Full，設成 Flexible 會和 GitHub 的強制 HTTPS 無限轉址）要另外顧；發送服務與比分服務每次都抓 `https://vstat.tw/push/matches.json`，開 Bot Fight 模式後可能被擋。換到的是對一個純靜態、主機是 GitHub 的站台的 DDoS 防護與幾個標頭，不划算。
- **在 GitHub Pages 自己送 HSTS**：GitHub Pages 不能自訂回應標頭，`<meta http-equiv>` 對 HSTS 無效。

## Consequences

- `actions/upload-pages-artifact` 預設排除點開頭的檔案，`pages.yml` 要設 `include-hidden-files: true`，`.well-known/` 才會上線；建置產物裡另一個點開頭的檔是 `.nojekyll`，一起上線無害。
- `push.vstat.tw` 是發送服務的 custom domain，本來就在 Cloudflare 邊緣上，不受這份決定影響。
- `www` CNAME 被標「易受子網域接管」：靠 GitHub Pages 的網域驗證防，zone 裡的 TXT `_github-pages-challenge-oldyi317` 要一直留著。
- 瀏覽器第一次用 `http://` 連進來時仍會先走明文，再由 GitHub 轉到 HTTPS。接受。
- Cloudflare 重掃出現同樣的項目時，在 Security Center 標為接受風險，不再重新討論；出現新的項目才另外評估。
- 何時重新評估：實際遭到攻擊或濫用、搬離 GitHub Pages、要申請 HSTS preload。
