# 台灣輪廓圖資：來源、授權與大小

issue #463 的研究筆記，只列事實與數字，不做決定。查證與實測日期：2026-12-31。標記：【實測】本次量到的、【引用】來源原文、【推論】研究者判讀、【待確認】沒查到一手依據。

## 1. 來源與授權

| 來源 | 授權 | 公開 repo＋公開網站 | 標示義務 | 格式 |
|---|---|---|---|---|
| A. 內政部國土測繪中心「直轄市、縣市界線(TWD97經緯度)」 | 政府資料開放授權條款第 1 版 | 可 | 必須 | SHP、GML（zip） |
| B. Natural Earth 1:10m | Public domain | 可 | 不必 | SHP（zip） |
| C. OpenStreetMap（海岸線與行政界） | ODbL 1.0 | 可，附條件 | 必須（見下） | OSM XML／PBF、Overpass JSON；衍生陸地多邊形為 SHP |

### A. 政府開放資料

- 資料集頁：<https://data.gov.tw/dataset/7442>，授權方式欄為「政府資料開放授權條款-第1版」、計費方式「免費」、提供機關「內政部國土測繪中心」。
- 授權原文：<https://data.gov.tw/license>【引用】
  - 二(一)：「授權使用者不限目的、時間及地域、非專屬、不可撤回、免授權金進行利用，利用之方式包括重製、散布、公開傳輸……編輯、改作」
  - 二(二)：「使用者得再轉授權他人為前項之利用。」
  - 三(二)：「應以符合附件所示「顯名聲明」要求之方式，明確標示原資料提供機關之相關聲明；未盡顯名標示義務者，視為自始未取得開放資料之授權。」
  - 四(二)：與 CC BY 4.0 相容。
- 附件的顯名聲明格式：「提供機關／單位 [年份] [開放資料釋出名稱與版本號]／此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，使用者於遵守本條款各項規定之前提下，得利用之。／政府資料開放授權條款：https://data.gov.tw/license」
- 照格式套用的範例【推論】：「內政部國土測繪中心 2025 直轄市、縣市界線(TWD97經緯度) 1140318。此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，使用者於遵守本條款各項規定之前提下，得利用之。政府資料開放授權條款：https://data.gov.tw/license」。版本號取自下載檔名 `COUNTY_MOI_1140318`；「年份」填資料版本年 2025 是判讀【待確認】。條款沒有規定標示要放在頁面哪裡。

### B. Natural Earth

- 原文：<https://www.naturalearthdata.com/about/terms-of-use/>【引用】「All versions of Natural Earth raster + vector map data found on this website are in the public domain. You may use the maps in any manner, including modifying the content and design, electronic dissemination」「No permission is needed to use Natural Earth. Crediting the authors is unnecessary.」
- 想標示時的官方寫法：「Made with Natural Earth.」
- 內容限制【實測】：台灣的 `admin_1` 只有 21 個單位，**沒有連江縣（馬祖）**，`admin_0` 的台灣多邊形也沒有馬祖；部分屬性是舊制（`name` 為 Taoyuan、`type_en` 為 County）。

### C. OpenStreetMap 衍生

- 版權頁：<https://www.openstreetmap.org/copyright>【引用】「You are free to copy, distribute, transmit and adapt our data, as long as you credit OpenStreetMap and its contributors. If you alter or build upon our data, you may distribute the result only under the same license.」並要求兩件事：「Provide credit to OpenStreetMap by displaying our attribution notice. Make clear that the data is available under the Open Database License.」
- 授權全文：<https://opendatacommons.org/licenses/odbl/1-0/>【引用】
  - 4.3（產出物）：「if you Publicly Use a Produced Work, You must include a notice …」，範例「Contains information from DATABASE NAME, which is made available here under the Open Database License (ODbL).」
  - 4.4(a)（衍生資料庫）：「Any Derivative Database that You Publicly Use must be only under the terms of: i. This License …」
  - 4.6：公開使用衍生資料庫或其產出物時，要另外提供機器可讀的衍生資料庫或改動方法。
- 常見標示寫法：「© OpenStreetMap contributors」並連到 <https://www.openstreetmap.org/copyright>。擺放規則：<https://osmfoundation.org/wiki/Licence/Attribution_Guidelines>（地圖任一角落或緊鄰地圖皆可）。同一頁【引用】「static images of fewer than 100 features do not require attribution」；本案的單一輪廓是否適用這個門檻【待確認】，一張海岸線輪廓圖徵數少但涵蓋全島。
- Produced Work 指引：<https://osmfoundation.org/wiki/Licence/Community_Guidelines/Produced_Work_-_Guideline>【引用】「If the published result of your project is intended for the extraction of the original data, then it is a database and not a Produced Work.」並把 SVG 列為通常屬於 Produced Work。【推論】畫成 SVG 路徑顯示偏向 Produced Work；若在公開 repo 放簡化後的座標檔（GeoJSON／TopoJSON），可能算衍生資料庫而要以 ODbL 釋出該檔。這條界線【待確認】。
- 現成陸地多邊形：<https://osmdata.openstreetmap.de/data/land-polygons.html>，授權頁 <https://osmdata.openstreetmap.de/info/license.html>（ODbL）。全球檔，不分台灣。

### 其他看過的衍生來源

| 來源 | 授權事實 | 連結 |
|---|---|---|
| geoBoundaries TWN ADM1 | 中繼資料標 CC BY 4.0，來源為資料集 7442 的 2020-08-20 版 | <https://www.geoboundaries.org/api/current/gbOpen/TWN/ADM1/> |
| geoBoundaries TWN ADM0 | 中繼資料標「Pixabay License for Content」，來源是一張 Pixabay 向量圖，與 ADM1 不同源 | <https://www.geoboundaries.org/api/current/gbOpen/TWN/ADM0/> |
| GADM | 「Redistribution or commercial use is not allowed without prior permission.」不能把圖資放進公開 repo | <https://gadm.org/license.html> |
| taiwan-atlas（npm，TopoJSON） | npm 2021.9.20 版標 MIT；README 寫衍生自內政部村里界圖（資料集 7438）。【推論】底層資料的顯名義務仍在。2021-09 後未發版 | <https://github.com/dkaoster/taiwan-atlas> |

## 2. 大小與簡化

### 原始大小【實測，另註者除外】

| 來源 | 下載檔 | 解開／備註 | 本島輪廓頂點 | 本島輪廓 GeoJSON／gzip |
|---|---|---|---|---|
| A | zip 3,762,381 B | `.shp` 5,317,488 B | 31,695 | 1,250,889／384,209 B |
| B | `admin_0` zip 4,930,492 B；`admin_1` zip 14,909,524 B（全球） | `.shp` 8.8 MB／21.0 MB | 406 | 16,180／5,223 B |
| C | 陸地多邊形完整版 930,266,273 B、簡化版（zoom 0–9）24,454,573 B（全球，HTTP `content-length`，未下載） | 本次改用 Overpass：海岸線 JSON 11.6 MB、行政界 JSON 8.4 MB（範圍含中國沿海） | 22,324 | 548,631／172,329 B |

### 簡化方法

- 工具：[mapshaper](https://github.com/mbloch/mapshaper) 0.8.40（`npm install mapshaper`，裝在暫存目錄，沒進 repo）。參數：`-filter-islands min-area=0.3km2 -simplify interval=300 keep-shapes`（另跑 `interval=600`），演算法用預設值。
- 尺度：本島東西向畫成 350 px 寬時，南北約 **660 px** 高，1 px ≈ 575 m。所以 300 m 約半像素、600 m 約一像素。若版面限制的是高度，圖會更小、可以簡化得更多。
- 量法：「SVG 路徑」是投影到 350 px 寬、座標取 0.1 px、相對指令的 `d` 字串；GeoJSON 取 3 位小數；TopoJSON 用 `quantization=10000`；gzip 為 level 9。數字不含 `<svg>` 外層標記。

### 只有本島輪廓【實測】（未壓縮／gzip，bytes）

| 來源、interval | 點數 | SVG 路徑 | GeoJSON | TopoJSON |
|---|---|---|---|---|
| A 300 m | 699 | 5,646／1,856 | 11,815／3,319 | 6,355／2,329 |
| A 600 m | 348 | 2,815／1,107 | 5,920／1,793 | 3,464／1,439 |
| B 300 m | 360 | 2,916／1,135 | 6,123／1,804 | 3,530／1,473 |
| B 600 m | 266 | 2,164／893 | 4,551／1,391 | 2,742／1,190 |
| C 300 m | 764 | 6,129／2,061 | 12,933／3,536 | 6,943／2,544 |
| C 600 m | 376 | 3,048／1,188 | 6,413／1,923 | 3,699／1,529 |

### 精細度【實測，除最後一點】

- A 原始海岸線到簡化線的距離：300 m 時 95 百分位 257 m、最大 1,438 m；600 m 時 445 m、2,108 m。
- A 原始到 B 原始：95 百分位 2,299 m（約 4 px）、最大 3,662 m（約 6 px）。
- A 原始到 C 原始（每 8 點取 1 點）：95 百分位 717 m、最大 4,524 m；差在哪些地段沒有逐一查。
- 把 A 原始、A 300 m、A 600 m、B 原始各畫成 350 px 寬並排看：四者都認得出是台灣；B 的北海岸與西南沿海明顯較圓、細節較少。「夠不夠用」是視覺取捨，沒有客觀門檻。

## 3. 取捨的影響【實測】

下表為 SVG 路徑，未壓縮／gzip（bytes）。各範圍累加：本島 → 加本島附近小島（綠島、蘭嶼、小琉球、龜山島等）→ 加澎湖 → 加金門與馬祖。小於 0.3 km² 的島已濾掉。大小用同一比例尺計算，離島移到小框不影響數量級。

### 只畫海岸輪廓

| 範圍 | A 300 m | A 600 m | B 600 m | C 600 m |
|---|---|---|---|---|
| 本島 | 5,646／1,856 | 2,815／1,107 | 2,164／893 | 3,048／1,188 |
| ＋附近小島 | 6,607／2,198 | 3,367／1,336 | 2,364／979 | 3,747／1,484 |
| ＋澎湖 | 8,325／2,774 | 4,228／1,670 | 2,709／1,118 | 4,588／1,812 |
| ＋金門、馬祖 | 9,605／3,208 | 4,996／1,964 | 2,891／1,193（無馬祖） | 5,649／2,217 |

### 離島

- 目前資料裡的場館都在本島（票的前提）。離島全加，A 的 gzip 在 600 m 多約 0.9 KB、300 m 多約 1.4 KB。
- 大小不是主要因素，版面才是：金門、馬祖在經度約 118–120°、馬祖緯度約 26°，照真實位置放，畫面範圍會比本島大很多，通常要另開小框或不畫。
- A 的原始檔在高雄市底下還含東沙與南沙（整檔範圍南到 10.37°、西到 114.36°），直接拿全檔算邊界框會把本島縮得很小，要先依範圍濾掉。

### 縣市界線（外輪廓＋內部界線，共用邊只畫一次）

| 範圍 | A 300 m | A 600 m | B 600 m | C 600 m |
|---|---|---|---|---|
| 本島（19 縣市） | 17,482／5,615 | 8,838／3,356 | 6,223／2,464 | 9,107／3,422 |
| 含全部離島 | 21,000／6,778 | 10,044／3,824 | 6,952／2,755 | 10,440／3,955 |

- 加縣市界後，本島的大小約為只畫輪廓的 3 倍（A 600 m gzip 1,107 → 3,356 B）。
- 若要逐縣市可上色或可點，需要每個縣市各自閉合的多邊形（共用邊會重複），大小看 GeoJSON／TopoJSON：A 本島 600 m 分別為 33,946／7,918 B 與 13,854／4,974 B。
- A 有現成縣市界。B 的 `admin_1` 有本島縣市界。C 的行政界含海域，要先用海岸線多邊形裁切（本次用 `-clip`）。

## 4. 投影

台灣本島緯度跨約 21.9–25.3°。以下用 A 的本島海岸線 31,695 點，和 TWD97 二度分帶（中央經線 121°，橫麥卡托）比形狀，先做平移、旋轉、縮放的最佳套合再量殘差【實測】。

| 投影 | 公式 | 最大誤差 | RMS | 350 px 寬時 |
|---|---|---|---|---|
| 等距圓柱（標準緯線 23.6°） | `x = lon × cos23.6°`，`y = lat` | 653 m | 376 m | 1.13 px |
| Web Mercator | 標準公式 | 842 m | 564 m | 1.46 px |
| 直接拿經緯度當 x、y | `x = lon`，`y = lat` | 7,577 m | 3,732 m | 13.17 px |

- 等距圓柱的東西向比例誤差：21.9° 處 −1.24%、23.6° 處 0、25.3° 處 +1.36%【計算】。
- 輪廓與場館點用同一個換算式時，兩者相對位置不受投影影響；上表只是整張圖形狀與「真實形狀」的差。
- 線性換算成畫面座標：`X = (lon×cos23.6° − xmin) × s`、`Y = (latmax − lat) × s`，不需要任何地圖函式庫。
- 簡化誤差會另外疊加：貼海的場館在簡化後的輪廓上可能差一兩個像素。目前場館座標本身不在本次研究範圍。
- A 標示的橢球是 GRS80（TWD97），場館座標若取自 GPS／網路地圖多為 WGS84；兩者差異在此尺度可忽略是一般認知，本次沒有查一手依據【待確認】。

## 5. 重現方式

1. A：下載資料集頁的 SHP（`https://www.tgos.tw/tgos/VirtualDir/Product/1cd4f4c9-6b01-4cf9-bf6c-23a73aa17d24/直轄市、縣(市)界線1140318.zip`，網址取自 <https://data.gov.tw/api/v2/rest/dataset/7442>），`-dissolve2` 成陸地，取面積最大者為本島。
2. B：`https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip`、`…/ne_10m_admin_1_states_provinces.zip`，篩 `ADM0_A3 == 'TWN'`。
3. C：Overpass API（`https://overpass-api.de/api/interpreter`），範圍 `(21.7,118.0,26.5,122.2)`，查 `way["natural"="coastline"]` 與 `relation["boundary"="administrative"]["admin_level"="4"]`（取 `ISO3166-2` 以 `TW` 開頭者），自行接成環（3,917 條 way 得 2,518 個環，2 條接不起來）。資料時間 2026-12-31T07:57:34Z。

量測腳本放在暫存目錄，沒有進 repo，暫存目錄清掉後需照上述步驟重寫。

## 來源與標記彙整

**實測**：第 2、3 節的大小、點數、距離；第 4 節的套合誤差；Natural Earth 缺馬祖；全球陸地多邊形的 `content-length`。

**引用**：
- <https://data.gov.tw/dataset/7442>、<https://data.gov.tw/api/v2/rest/dataset/7442>、<https://data.gov.tw/license>
- <https://www.naturalearthdata.com/about/terms-of-use/>
- <https://www.openstreetmap.org/copyright>、<https://opendatacommons.org/licenses/odbl/1-0/>
- <https://osmfoundation.org/wiki/Licence/Attribution_Guidelines>、<https://osmfoundation.org/wiki/Licence/Community_Guidelines/Produced_Work_-_Guideline>
- <https://osmdata.openstreetmap.de/data/land-polygons.html>、<https://osmdata.openstreetmap.de/info/license.html>
- <https://www.geoboundaries.org/api/current/gbOpen/TWN/ADM0/>、<https://www.geoboundaries.org/api/current/gbOpen/TWN/ADM1/>
- <https://gadm.org/license.html>
- <https://github.com/dkaoster/taiwan-atlas>、<https://registry.npmjs.org/taiwan-atlas>

**待確認**：
- 政府資料顯名聲明的「年份」該填哪一年。
- OSM「少於 100 個圖徵免標示」是否適用於一張全島輪廓。
- repo 裡的 OSM 簡化座標檔是否算衍生資料庫（需以 ODbL 釋出）。
- TWD97 與 WGS84 差異的一手依據。
- taiwan-atlas 的檔案大小（本次沒量）。
