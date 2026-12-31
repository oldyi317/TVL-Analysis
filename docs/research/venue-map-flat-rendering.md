# 平面場館地圖的畫法：各選項的代價

issue #464 的研究結果（2026-12-31）。只列事實與數字，不做選擇（決定在 #469）。
數字分四種：**實測**、**合成估算**（假資料量的）、**引用**、**推論**（沒跑過）。

## 先講一件影響比較基準的事：現行建置沒有把 ECharts 按需裁掉

`Chart.svelte` 用 `await import('echarts/charts')`、`await import('echarts/components')` 動態載入整個命名空間，再從中取用（`web/src/lib/chart/Chart.svelte:4-14`）。實測顯示打包器沒有因此裁掉沒用到的部分：

- 既有建置 `/home/tommy_claude/work/tvl-issue-451-search-console/web/build`（commit `6c789b4`，2026-12-30；不是目前 main，但 `lib/chart` 與 `package.json` 沒變）的四個 ECharts chunk 裡有 `SankeyChart`、`FunnelChart`、`GaugeChart`、`MapChart`、`GeoComponent`、`ToolboxComponent`、`VisualMapComponent` 等沒註冊的東西。
- 四個 chunk（`BpOL3ZHU`、`CvNMuM8d`、`DBgkuRIl`、`CzjozPom`）合計 gzip -9 = **297,362 B**。
- 用 `web/node_modules` 的 rolldown 1.2.13 重現同樣寫法：有沒有加 `GeoComponent`，輸出都約 365 KB gzip，差 4 B。
- 改成「本地模組具名 re-export，再動態 import 該模組」後，rolldown 量到基準 **186,657 B**、加 `GeoComponent` **202,883 B**。

所以「多出多少」有兩個答案：**照現行寫法約 0**（地圖程式早就在包裡）；**若先修好裁剪約 +16 KB**。修裁剪不在本票範圍。

## 畫法一：ECharts 地圖功能

### 需要什麼

- 在現有 `ScatterChart`、`TooltipComponent`、`CanvasRenderer` 之上，**只要多註冊 `GeoComponent`**（`echarts/components`）。輪廓是 `geo` 元件，圓點是 `series: { type: 'scatter', coordinateSystem: 'geo' }`。
- `MapChart`（`echarts/charts`）是「依區域上色」的 `series-map`，畫輪廓加散點用不到；它的 install 會連帶 `use(installGeo)`（`echarts/lib/chart/map/install.js`）。
- 匯出名稱見 `echarts/lib/export/components.js:48`、`charts.js:54`。
- 圖資：`echarts.registerMap(name, { geoJSON })` 或 `{ svg }`；GeoJSON 可給字串或物件，且要在引入 `geo` 元件或 map 系列之後才能用（[API 文件](https://echarts.apache.org/en/api.html#echarts.registerMap)）。不接受 TopoJSON（API 簽章只列這兩種，要先自行轉換）。
- 投影：`aspectScale` 對 GeoJSON 的預設值是 0.75（`echarts/lib/coord/geo/Geo.js:53`）。台灣緯度約 23.7°，cos ≈ 0.92，要自己設（推論）。也可給自訂 `projection`（[geo 選項](https://echarts.apache.org/en/option.html#geo)）。

### 大小（實測，esbuild 0.28.2，`--bundle --minify`，gzip -9）

具名靜態 import，不含 `theme.ts` 與站上其他程式。

| 組合 | min (B) | gzip (B) | 比基準多 (gzip) |
|---|---|---|---|
| 基準（現行註冊的 Line/Bar/Scatter + Grid/Tooltip/Legend/MarkLine + Canvas） | 580,767 | 197,237 | — |
| + `GeoComponent` | 624,989 | 212,288 | **+15,051**（min +44,222） |
| + `MapChart` | 628,392 | 213,329 | +16,092 |
| + `GeoComponent` + `AriaComponent` | 628,039 | 213,419 | +16,182 |
| + `GeoComponent` + `SVGRenderer` | 646,211 | 220,805 | +23,568 |
| 只有 Scatter + Geo + Tooltip + Canvas | 543,449 | 184,645 | —（首頁單獨用的下限） |

圖資另計：合成估算，單一多邊形、座標 4 位小數，300／1,000／3,000 點的 GeoJSON gzip 約 1.9／5.5／15.5 KB。實際大小看 #463。

命令（在任一空目錄放進入點檔後）：

```
NODE_PATH=/mnt/d/TVL-Analysis/web/node_modules /mnt/d/TVL-Analysis/score/node_modules/esbuild/bin/esbuild entry.js \
  --bundle --minify --format=esm --define:process.env.NODE_ENV='"production"' --outfile=out.js
gzip -9c out.js | wc -c
```

### 鍵盤與螢幕閱讀器

- canvas 上的圓點不是 DOM 元素，不能聚焦。在 `echarts/lib` 與 `zrender/lib` 搜 `tabindex`、`keydown`、`keyup` 沒有任何命中。
- 現行元件把圖包在 `role="img"` 的 div（`Chart.svelte:73`）；`img` 的子元素一律視為裝飾（[WAI-ARIA 1.2](https://www.w3.org/TR/wai-aria-1.2/#childrenArePresentational)），螢幕閱讀器只讀到 `aria-label`。
- `AriaComponent` 只是自動產生整張圖的描述文字（[handbook](https://echarts.apache.org/handbook/en/best-practices/aria/)），不提供逐點操作。
- 要能操作，得自己做：在圖旁放場館清單（連結或按鈕），或用 `chart.convertToPixel('geo', [lng, lat])` 把 HTML 按鈕疊在圓點上（`echarts/lib/core/echarts.js` 的 `convertToPixel`），resize 時重算。

### 深色模式與色彩

- canvas 不吃 CSS 變數；現行做法是把色值在 `web/src/lib/chart/theme.ts:1-24` 複寫一份，並在系統深淺色切換時 dispose 後重建（`Chart.svelte:43-59`）。地圖要在 theme 或 option 補 `geo` 的填色、框線、hover 色。
- ECharts 預設有進場與 hover 動畫，`lib/chart` 裡沒有關閉設定。`web/DESIGN.md:478-479` 只允許三種動效，地圖需設 `animation: false` 或依 reduced-motion 判斷；`geo` 的 `roam`（縮放拖曳）預設關閉即可。

### 首頁影響

- 實際首頁是 `/[season]/[group]/`（`/` 只做轉址），目前不載入 ECharts。
- 加圖後首頁會多抓：現行寫法約 **297 KB gzip**（實測自上述 chunk），修好裁剪後約 **203 KB**，再加圖資。
- 不擋首屏：`onMount` 裡動態 import，HTML 是預先渲染的。但 JS 到之前地圖區是空的，要固定高度避免位移；`ssr` 產物裡沒有地圖內容。
- service worker 安裝時本來就預抓全部 `immutable` 檔（`web/src/service-worker.ts:69`），所以裝了 SW 的訪客現在已在背景下載這些 chunk；新增的是首頁上的解析與執行成本（未量，待確認）。

### 3D 沿用性

- [echarts-gl](https://registry.npmjs.org/echarts-gl/latest) 2.1.0 的 peerDependencies 是 `echarts ^5.1.2 || ^6.0.0`。其 `geo3D` 同樣以 `registerMap` 的地圖名稱取圖（[option-gl 文件](https://echarts.apache.org/en/option-gl.html#geo3D)，本次未抓取內文、未實跑，待確認）。
- 可沿用：GeoJSON、場館經緯度、scatter 資料結構（3D 用 `scatter3D`）、theme 色值。要重寫：`geo3D` 的樣式與視角設定。
- 代價（引用）：echarts-gl 整包 gzip **171,643 B**（[bundlephobia](https://bundlephobia.com/api/size?package=echarts-gl@2.1.0)，非按需裁剪值）。

## 畫法二：建置時算好的靜態 SVG

### 需要什麼

- 執行時不帶任何地圖函式庫，Svelte 直接輸出 `<svg>`、`<path>`、圓點。
- 投影不需要套件：台灣範圍小，用等距圓柱投影（x = 經度 × cos 23.7°，y = 緯度）十行內可寫完（推論）。可放在 Python 匯出器（`src/export/`）或一支一次性腳本，產出路徑字串存進 repo。
- **可以零新依賴**。若原始圖資太細要簡化：一次性用外部工具（如 [mapshaper](https://github.com/mbloch/mapshaper)）處理後 commit 結果，也不進 `package.json`；想做成建置步驟才需加 devDependency。d3-geo 也可只當建置期 devDependency。
- 場館座標要有一張對照表：`matches.venue` 目前有 32 種相異字串（含空值與同館別名，如「鳳山體育館」與「高雄市鳳山體育館」）。三種畫法都需要，屬 #468。

### 大小（合成估算）

16 個帶連結與 `aria-label` 的圓點加一條輪廓路徑（座標 1 位小數）：

| 輪廓點數 | SVG 原始 (B) | gzip (B) |
|---|---|---|
| 300 | 4,836 | 1,921 |
| 1,000 | 12,844 | 4,857 |
| 3,000 | 35,723 | 12,356 |

注意**會傳兩份**：預先渲染的 HTML 有一份，hydration 用的 JS 也有一份。實測用 svelte 編譯器以 client 模式編譯靜態 `<path d>`，輸出的 JS 含完整路徑字串。所以首頁總量約為表中 gzip 的兩倍。把輪廓改成外部 `.svg` 檔以 `<image>`／`<img>` 引用可避免重複，但外部檔吃不到站上 CSS 變數。

### 鍵盤與螢幕閱讀器

- 圓點用 SVG `<a href>`（[MDN](https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Element/a)），原生可 Tab 聚焦、Enter 啟用；不跳頁而是開面板的話用 HTML `<button>` 疊放較省事（推論）。
- 外層 `<svg>` 用 `role="group"` 加 `aria-label`，**不可用 `role="img"`**，否則裡面的連結對輔助技術消失（同上 ARIA 規定）。每個連結用 `aria-label` 或 `<title>` 給「場館名、場數」（[SVG-AAM](https://www.w3.org/TR/svg-aam-1.0/)）；輪廓路徑 `aria-hidden="true"`。
- 預先渲染的 HTML 裡就有連結，沒有 JS 也能用。
- 不論哪種畫法都要處理：台北一帶場館擠在一起，點擊區會重疊。WCAG 2.5.8 要求至少 24px 或足夠間距（[說明](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html)），站上的 `--tap` 是 2.75rem（`web/src/app.css:66`）。
- 焦點框：全站 `:focus-visible` 樣式在 `app.css:162`，套在 SVG `<a>` 上的外觀要實機確認（待確認）。

### 深色模式與色彩

- 直接寫 `fill: var(--surface)`、`stroke: var(--line)`、圓點 `var(--accent)`；`app.css:84` 的深色覆寫自動生效，不需 JS、不需複寫色值。
- hover／focus 用既有的 160ms 過渡即可，落在三種動效之內。

### 首頁影響

- 只多上表的 HTML + JS（約 4–25 KB gzip，依點數），沒有額外請求與函式庫。
- 輪廓隨 HTML 到、首次繪製就看得到，沒有版面位移；代價是它占 HTML 解析量（數 KB 等級，推論不構成阻塞）。
- 離線：JS 在 `immutable` 內，自動預快取。

### 3D 沿用性

- 可沿用：場館經緯度表、原始 GeoJSON、清單與無障礙結構、色彩變數命名；3D 版載入前或不支援 WebGL 時可當退路。
- 不可沿用：投影後的 SVG 座標與路徑（3D 要從經緯度重做）。簡化後的輪廓若只存成 SVG 路徑就拿不回經緯度，建置時宜保留 GeoJSON。

## 畫法三：執行時用 d3-geo 畫 SVG

### 需要什麼

- 新增 runtime 依賴 `d3-geo`（它依賴 `d3-array`）。`geoPath` 不給 context 時回傳 SVG 路徑字串（[文件](https://d3js.org/d3-geo/path)）。
- 圖資用 GeoJSON。**環的方向要反過來**：d3 的球面多邊形要求外環順時針，與 RFC 7946 相反，拿標準 GeoJSON 直接畫可能把整個地球扣掉台灣填滿（[d3-geo 文件](https://d3js.org/d3-geo)）。

### 大小（引用）

- `d3-geo@3.1.1` 連同 `d3-array`：min 36,989 B、gzip **13,443 B**（[bundlephobia](https://bundlephobia.com/api/size?package=d3-geo@3.1.1)）。這是整包值；只用 `geoPath` + `geoMercator` 裁剪後應更小，未安裝、未實測（待確認）。
- 加上 GeoJSON（合成估算 1.9–15.5 KB gzip）。

### 鍵盤、螢幕閱讀器、色彩

DOM 是自己產的 SVG，做法與畫法二完全相同（`<a>`、`role="group"`、CSS 變數）。

### 首頁影響

- 多約 13 KB（函式庫上限）加圖資。
- 是否擋首屏看寫法：靜態 import 且在 SSR 時就算路徑，預先渲染的 HTML 已含 SVG，但函式庫與 GeoJSON 進首頁路由的 JS 供 hydration；改 `onMount` 動態 import 則不影響首屏，但地圖晚出現、要預留高度，且無 JS 時看不到（推論）。

### 3D 沿用性

- 可沿用：GeoJSON、場館經緯度、清單與無障礙結構；投影函式可用來把經緯度轉成 3D 場景的平面座標（推論，視 #465 選的技術）。
- SVG 繪製部分不沿用。

## 並列摘要

| | ECharts geo | 建置時靜態 SVG | 執行時 d3-geo |
|---|---|---|---|
| 新依賴 | 無 | 無（可做到） | `d3-geo` |
| 首頁多抓（gzip，不含圖資） | 現行寫法約 297 KB；修裁剪後約 203 KB | 輪廓即圖資，HTML+JS 共約 4–25 KB | ≤13 KB |
| 逐點鍵盤操作 | 要自己另做 | 原生 | 原生 |
| CSS 變數 | 不吃，複寫色值 | 直接用 | 直接用 |
| 無 JS 時 | 看不到 | 看得到 | 看寫法 |
| 升 3D 沿用 | 最多（echarts-gl 同一套註冊與資料） | 資料與清單 | 資料、清單、投影 |

## 待確認

- `echarts-gl` 與 ECharts 6.1.0 實際搭配、`geo3D` 的用法與按需大小（未安裝）。
- d3-geo 裁剪後大小；ECharts 在首頁的解析／執行時間。
- 上述 ECharts 裁剪現象在目前 main 重新建置的結果（本次用 2026-12-30 的既有建置加 rolldown 重現）。
- SVG 與圖資大小要用 #463 選定的實際輪廓重量。

## 來源

官方文件與一手資料：

- https://echarts.apache.org/en/api.html#echarts.registerMap （原始檔 https://raw.githubusercontent.com/apache/echarts-doc/master/en/api/echarts.md ）
- https://echarts.apache.org/en/option.html#geo （原始檔 https://raw.githubusercontent.com/apache/echarts-doc/master/en/option/component/geo.md ）
- https://echarts.apache.org/en/option-gl.html#geo3D （未抓取內文）
- https://echarts.apache.org/handbook/en/best-practices/aria/
- https://registry.npmjs.org/echarts-gl/latest
- https://bundlephobia.com/api/size?package=echarts-gl@2.1.0
- https://bundlephobia.com/api/size?package=d3-geo@3.1.1
- https://d3js.org/d3-geo
- https://d3js.org/d3-geo/path
- https://github.com/mbloch/mapshaper （未抓取內文）
- https://www.w3.org/TR/wai-aria-1.2/#childrenArePresentational
- https://www.w3.org/TR/svg-aam-1.0/
- https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html
- https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Element/a

本機原始碼（`/mnt/d/TVL-Analysis/web/node_modules/echarts` 6.1.0）：`lib/export/components.js`、`lib/export/charts.js`、`lib/component/geo/install.js`、`lib/chart/map/install.js`、`lib/coord/geo/Geo.js`、`lib/coord/geo/geoSourceManager.js`、`lib/core/echarts.js`。
