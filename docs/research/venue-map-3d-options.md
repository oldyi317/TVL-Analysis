# 3D 版場館地圖的技術選項與代價（issue #465）

查詢日期：2026-12-31。只列事實與數字，做不做留給 #471。

標記：**［實測］** 本次在暫存目錄量到；**［引用］** 出自所列來源；**［推論］** 由事實推得、沒有驗證；**［待確認］** 沒查到。

## 0. 共同前提

- 目前唯一的 runtime 依賴是 `echarts` 6.1.0（`web/package.json`），在 `web/src/lib/chart/Chart.svelte` 動態載入、按需註冊。
- **延後載入不等於少下載**：service worker 安裝時把全部建置檔（`immutable`）放進預快取（`web/src/service-worker.ts` 的 `precache()`）。`import()` 加 IntersectionObserver 只能讓函式庫不擋首屏、不提早執行；裝了 service worker 的訪客仍會下載。要避免得另改預快取清單。
- **場館座標與圖資**：repo 目前只有場館名稱字串，查無經緯度或圖資；平面版的格式（GeoJSON 或 SVG 路徑）在本次查詢時尚未產出。下文「能否沿用」按兩種格式分別回答。
- 全站動效只有三種（`web/DESIGN.md`「動效」），鏡頭移動屬於新增的第四種。
- **減少動態效果的慣用做法**［引用］：
  - MDN：`prefers-reduced-motion` 表示使用者要移除、減少或替換動態；大型物件的縮放與平移是前庭不適的觸發因素。<https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/At-rules/@media/prefers-reduced-motion>
  - WCAG 2.2 SC 2.3.3（AAA 級）：由互動觸發的動態要能停用，除非對功能或資訊必要。<https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions.html>
  - 做法是 CSS 媒體查詢（技巧 C39）或在 JS 用 `matchMedia` 判斷（技巧 SCR40）。套到本案［推論］：切週次時直接跳到目的視角（或改顯示平面版），不做飛行與自動旋轉。三種做法都要自己寫這個判斷；在 echarts-gl 與 three 的原始碼裡搜 `prefers-reduced` 沒有命中［實測］。

## 大小總表

本次量法［實測］：暫存目錄安裝固定版本，Vite 8.3.0 production build（與本專案同版），`gzip -9`。1 KB = 1000 bytes。合在單一 bundle 量，實際分塊後會有少量出入。

| 組合 | gzip 後 |
|---|---|
| 基準：現在 `Chart.svelte` 註冊的 ECharts 子集 | 189.9 KB |
| 基準 ＋ geo3D ＋ scatter3D ＋ GeoComponent ＋ shader 補丁（能正常畫） | 328.1 KB（**增量 138.2 KB**） |
| 基準 ＋ `import 'echarts-gl'` 全量 | 360.2 KB（增量 170.3 KB） |
| three 0.188.0：WebGLRenderer、擠出、燈光、球形標記 | 140.1 KB |
| 同上 ＋ `SVGLoader` | 151.3 KB |
| 參考：OGL 1.0.11 最小組合（沒有擠出功能，要自己寫） | 13.7 KB |
| CSS 3D | 不加函式庫；自寫程式的大小［待確認］ |

這些是函式庫部分，不含圖資、投影換算與自己的鏡頭程式。

## 1. ECharts 3D 擴充（echarts-gl）

### 版本與相容性

- 最新版 `echarts-gl` 2.1.0，發布於 2026-05-28（`npm view echarts-gl time`，查詢日 2026-12-31）。
- **`peerDependencies`：`{ "echarts": "^5.1.2 || ^6.0.0" }`**（`npm view echarts-gl peerDependencies`，查詢日 2026-12-31），涵蓋 6.1.0。相依：`claygl ^1.2.1`、`zrender ^5.1.1 || ^6.0.0`。
- 2.1.0 的 release 說明是修 ECharts 6 相容問題［引用］；對應 PR 明寫支援 `echarts@6.1.0`。<https://github.com/ecomfe/echarts-gl/releases> 、<https://github.com/ecomfe/echarts-gl/pull/565>

### 維護狀況［引用］

- 2.1.0 的前一版 2.0.9 是 2022-03-01，相隔約四年。
- 最後一次 commit 2026-11-07（移除文件連結）；repo 未封存；未關閉的 issue 342 個、PR 17 個。
- 渲染核心 `claygl` 最新版 1.3.0 發布於 2019-01-23。
- 未解的相容性 issue：
  - [#574](https://github.com/ecomfe/echarts-gl/issues/574)：原始碼的 deep import 沒寫 `.js`，嚴格解析 `exports` 的打包器配 echarts 6 會建置失敗。［實測］esbuild 0.28.2 重現；**Vite 8.3.0 建置成功**。
  - [#579](https://github.com/ecomfe/echarts-gl/issues/579)：README 的相容性說明還停在 ECharts 5。
  - [#448](https://github.com/ecomfe/echarts-gl/issues/448)：正式環境 console 報 `Shader not existed`。

### 按需註冊的兩個坑［實測，headless Chromium ＋ SwiftShader］

1. 只註冊 `Geo3DComponent`、`Scatter3DChart`，**沒有** ECharts 自己的 `GeoComponent`：畫面空白，也沒有例外。
2. 按需註冊時 console 有 4 條 `Shader "ecgl.displayShadow.*" not existed` 錯誤（該 shader 只被 mapbox3D、maptalks3D 匯入）。要手動 `graphicGL.Shader.import(displayShadow)`，靠的是套件內部路徑 `echarts-gl/lib/util/...`。

兩項都補上後，輸出的截圖檔大小與官方 UMD 全量版相同（只比了檔案大小，沒有逐像素比對）。Vite dev server 的行為［待確認］。

### 手機效能與耗電

- echarts-gl 的公開實測數據：［待確認］（沒查到）。
- 已知問題：[#82](https://github.com/ecomfe/echarts-gl/issues/82) 三星 S6 上操作 3D 散點圖閃退（2017 年回報、仍未關閉，裝置很舊）。
- 2.1.0 走 WebGL 1（`claygl` 呼叫 `getContext('webgl')`）［實測：讀原始碼］。
- geo3D 預設可用滑鼠與手勢旋轉、縮放；在首頁要考慮它攔住捲頁，可把 `viewControl` 的 `rotateSensitivity`、`zoomSensitivity` 設 0［推論，未實機驗證］。

### 不支援 WebGL 時

［實測］用 `--disable-webgl` 啟動，`setOption` 丟例外 `Cannot read properties of undefined (reading 'indexOf')`，console 另有 `Error creating WebGL Context`。要自己先偵測（`getContext` 不支援時回 `null`，<https://developer.mozilla.org/en-US/docs/Web/API/HTMLCanvasElement/getContext>）再退回平面版。

### 減少動態效果、延後載入、沿用圖資

- 減少動態：`animation: false`（鏡頭過渡由 `animation`／`animationDurationUpdate` 控制，見 `lib/util/OrbitControl.js`），`viewControl.autoRotate` 預設即為 `false`［實測：讀原始碼］。
- 延後載入：可以，沿用 `Chart.svelte` 的 `import()`，外加 IntersectionObserver（<https://developer.mozilla.org/en-US/docs/Web/API/Intersection_Observer_API>）。預快取限制見第 0 節。
- 圖資：**GeoJSON 可直接用**（`registerMap`）；geo3D 讀的是 `geoJson.features`，SVG 地圖不能直接用［實測：讀 `lib/coord/geo3D/geo3DModelMixin.js`］。標記用經緯度。
- 鏡頭：`viewControl` 有 `center`、`distance`、`alpha`、`beta`。`center` 是 3D 場景座標，從經緯度換算是否有公開 API［待確認］。

## 2. three.js 之類的 WebGL 函式庫

### 套件與版本

- `three` 0.188.0（2026-12-21，MIT）。和 ECharts 互不相依，沒有 peer 相容問題。
- 用到 `Shape`＋`ExtrudeGeometry`（擠出輪廓）、`Mesh`、燈光、`PerspectiveCamera`、`WebGLRenderer`。鏡頭動畫沒有內建的補間 API 列入本次量測，要自己用 `requestAnimationFrame` 寫。
- 自 r163 起不支援 WebGL 1（`WebGLRenderer.js` 會丟錯）［引用：套件原始碼］，只支援 WebGL 1 的舊裝置要走退場。

### 大小

見總表：140.1 KB，加 `SVGLoader` 為 151.3 KB［實測］。其中大部分是 `WebGLRenderer` 本身，tree-shaking 省不掉［推論］。它不能和現有的 ECharts 共用程式。

### 手機效能與耗電

- 本案規模（一個擠出島形加十來個標記）的手機實測：［待確認］。
- 官方手冊：不需要持續動畫時，用「有變化才畫」取代不停的 rAF 迴圈，否則浪費行動裝置電力。<https://github.com/mrdoob/three.js/blob/r188/manual/pages/rendering-on-demand.html>
- MDN WebGL best practices：可用較小的 back buffer 換效能；行動裝置上 shader 精度不足可能畫面錯亂。<https://developer.mozilla.org/en-US/docs/Web/API/WebGL_API/WebGL_best_practices>
- WebKit：canvas／WebGL 使用 GPU，內容沒變就不要重畫。<https://webkit.org/blog/8970/how-web-content-can-affect-power-usage/>

### 不支援 WebGL 時

［實測］`new WebGLRenderer()` 丟 `THREE.WebGLRenderer: Error creating WebGL context.`，可 `try/catch`；套件另附 `examples/jsm/capabilities/WebGL.js` 的 `isWebGL2Available()`。`webglcontextlost`（執行中掉 context）它有掛監聽。

### 減少動態效果、延後載入、沿用圖資

- 減少動態：直接設定相機目的位置並畫一次，不跑補間。
- 延後載入：可以（`import()` ＋ IntersectionObserver）。預快取限制見第 0 節。
- 圖資：
  - GeoJSON：可用，但要自己把經緯度投影成平面座標再建 `Shape`（含多島、洞的處理）。
  - SVG 路徑：可用 `SVGLoader` 轉成 `Shape`（多 11.2 KB）。
  - 座標：經緯度要和輪廓用同一套投影；若平面版只給 SVG 上的 x/y，可直接用。

## 3. 不用 WebGL：CSS 3D 變形＋SVG

### 套件與版本

不需要套件。與 ECharts 6.1.0 無關。`perspective`、3D transform 是長期通用功能。<https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Values/transform-function/perspective>

### 做得到［推論，本次沒做原型］

- 整張地圖用 `perspective()`＋`rotateX()` 傾斜。
- 厚度：同一輪廓疊幾層 HTML 元素（各含一個 SVG），用 `translateZ` 錯開、下層塗深色；陰影用一層模糊過的底圖。
- 鏡頭移動：對外層做 `translate`／`scale`／`rotate` 的 `transition`。
- 標記：`preserve-3d` 下用 HTML 元素反向旋轉，讓文字面向讀者；可用一般 DOM 做鍵盤操作與文字標示。

### 做不到或受限

- 沒有真正的擠出側面與光照，厚度是疊層的視覺效果，傾角大時看得出分層［推論］。
- 沒有山形、材質、即時陰影［推論］。
- `preserve-3d` 會被一批屬性壓回 `flat`：`overflow`（非 visible）、`opacity` 小於 1、`filter`、`clip-path`、`mask-image`、`mix-blend-mode`、`isolation`、paint containment 等［引用］。所以陰影濾鏡不能掛在 3D 場景的父層。<https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/transform-style> 、<https://drafts.csswg.org/css-transforms-2/>
- `clipPath`、`mask`、`pattern` 內部不能保有 3D［引用，同上規格］。SVG 內部個別圖形做 3D 的跨瀏覽器行為［待確認］，所以上面的做法把 3D 放在外層 HTML 元素。
- 放大鏡頭時，已點陣化的圖層可能先糊後清［推論，待實機確認］。

### 手機效能與耗電

- 本案的手機實測：［待確認］。
- 只動 `transform`、`opacity` 通常不觸發版面與重繪；`will-change` 建立圖層本身有成本，要節制［引用］。<https://web.dev/articles/animations-guide>
- WebKit：`transform`、`opacity`、`filter` 以外屬性的 CSS 動畫會在主執行緒觸發版面與繪製。<https://webkit.org/blog/8970/how-web-content-can-affect-power-usage/>

### 不支援 WebGL 時、減少動態、延後載入、沿用圖資

- 不需要 WebGL，沒有這個退場問題。
- 減少動態：`@media (prefers-reduced-motion: reduce)` 把 `transition` 關掉（`web/src/app.css` 已有同類規則）。傾斜的靜態畫面可以保留。
- 延後載入：可以；要下載的主要是圖資，是否延後由載入方式決定。
- 圖資：**SVG 路徑可直接用**，座標用同一個 viewBox；GeoJSON 要先（建置時）轉成 SVG 路徑。

## 沒有查到的

- 三種做法在中低階 Android 上的幀率與耗電，沒有找到對得上本案的公開實測。
- 一篇跨裝置網頁動畫效能研究（<https://pmc.ncbi.nlm.nih.gov/articles/PMC12843483/>）網站拒絕擷取，只看到搜尋摘要，本文不採用它的數字。
- 本次的 headless 測試用軟體渲染，只驗能不能畫與失敗行為，**不能代表手機流暢度**。

## 來源與數字性質

### 實測（本次）

- 「大小總表」全部位元組數（另 `echarts-gl/dist/echarts-gl.min.js` gzip 174.7 KB）。
- esbuild 0.28.2 建置失敗、Vite 8.3.0 建置成功。
- echarts-gl 按需註冊的空白畫面與 shader 錯誤；關閉 WebGL 時 echarts-gl 與 three 的例外訊息。

### 引用

- `npm view`：<https://www.npmjs.com/package/echarts-gl> 、<https://www.npmjs.com/package/three> 、<https://www.npmjs.com/package/claygl> 、<https://www.npmjs.com/package/ogl>
- <https://github.com/ecomfe/echarts-gl>（releases、PR #565、issues #82、#448、#574、#579、issue／PR 數）
- <https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/At-rules/@media/prefers-reduced-motion>
- <https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions.html> 、<https://www.w3.org/TR/WCAG22/>（AAA 級）
- <https://developer.mozilla.org/en-US/docs/Web/API/HTMLCanvasElement/getContext>
- <https://developer.mozilla.org/en-US/docs/Web/API/Intersection_Observer_API>
- <https://developer.mozilla.org/en-US/docs/Web/API/WebGL_API/WebGL_best_practices>
- <https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/transform-style>
- <https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Values/transform-function/perspective>
- <https://drafts.csswg.org/css-transforms-2/>
- <https://web.dev/articles/animations-guide>
- <https://webkit.org/blog/8970/how-web-content-can-affect-power-usage/>
- <https://github.com/mrdoob/three.js/blob/r188/manual/pages/rendering-on-demand.html>

### 待確認

- 中低階手機的幀率與耗電（三種都是）。
- CSS 做法的自寫程式大小、實際視覺品質、放大時的清晰度、SVG 內部 3D 行為。
- echarts-gl 在 Vite dev server 的行為；`viewControl.center` 由經緯度換算的公開 API。
- 平面版最後用 GeoJSON 還是 SVG、場館座標的格式。
