# 補場館表

匯出器用 `src/export/venues.json`（場館表）把官網的場館寫法換成正式名稱。寫法對不到時，站上照原樣顯示，匯出照常完成，並印出一行 `場館表對不到：…`。要列出目前對不到的寫法（寫法、賽季、場數）：

```bash
python -m src.export.venues        # 從 repo 根目錄跑；全部對到時是 []
```

## 收到補場館表的 issue 時

每次建置網站，`pages.yml` 的 `venues` job 都會跑 `python -m src.export.venues`。這個 job 失敗也不影響網站部署。
清單有項目時，`scripts/venue-issue.sh` 會開一張標為 `ready-for-human` 的 issue，標題是「官網出現場館表沒有的寫法，請補場館表」。
同標題的 issue 還開著就不重開，這段期間新增的寫法可能沒列在裡面。
收到後先把本機更新到最新的 main（清單是從 repo 裡的資料庫算的，本機的資料庫舊了會印出 `[]`），再跑上面的命令，以印出的清單為準，照這一頁往下做。
補完場館表，等 PR 合併後就關掉這張 issue。

## 先判斷是哪一種

- **已經在表裡的館，換了寫法**：把新寫法整串原樣加進那一筆的 `aliases`，括號、空白、`|` 都照抄。比對不做任何正規化。
- **改過名稱、地點沒變，或整修後原地重開**：同一筆，原本的寫法留在別名。
- **搬到別處、在別處重蓋，或同一所學校的另一棟建築**：新的一筆。

同名的學校可能不只一所（臺北與臺中各有一所東山高中），要有官網新聞之類的依據才能認定是哪一所。

## 新的一筆要填什麼

| 欄位 | 內容 |
|---|---|
| `name` | 正式名稱：官網最近一次用的完整寫法，去掉括號與 `\|` 之後的附註；官網只用過簡稱的改用機構全名。不能重複 |
| `short_name` | 短名稱，最多 6 個字 |
| `county` | 縣市全名，用「臺」 |
| `lat`、`lon` | 緯度、經度，十進位小數六位 |
| `aliases` | 官網用過的各種寫法；正式名稱本身不用重寫。同一個寫法不能掛在兩個館下 |
| `note` | 以「座標出處：」開頭；座標只到校園層級時要寫明。只給維護者看，不上站 |

## 查座標

1. 在 [開放街圖](https://www.openstreetmap.org/) 找到那一棟建築物，取它的座標。
2. 拿第二個來源對照（Wikidata、維基百科的地圖點、主管機關的場館頁）。兩邊相距 300 公尺以內才採用。
3. 找不到建築物層級的點就取校園的點，在 `note` 寫「座標只到校園」。

## 複核縣市

用座標做一次反向地理編碼，回來的縣市要跟 `county` 相同：

```
https://nominatim.openstreetmap.org/reverse?format=jsonv2&accept-language=zh-TW&lat=<緯度>&lon=<經度>
```

這是公用服務，一次查一筆。

## 改完確認

```bash
python -m src.export.venues        # 要印出 []
python -m pytest tests/test_venue_table.py tests/test_export_venues.py -q
```

只改 `src/export/venues.json`。網站用的 `web/src/lib/data/venues.json` 是匯出器產生的，不手改、不進 git。合併後網站建置時自動套用。
