---
name: VStat 企排
description: 球迷在手機上看的賽後看板：淺灰藍桌面、白色大圓角卡片、靛藍只說「你在哪、能點哪」
colors:
  bg: "#f3f4f9"
  surface: "#ffffff"
  surface-2: "#eef0f8"
  text: "#262b4a"
  text-muted: "#5f6788"
  line: "#c9cde2"
  accent: "#4f5bd5"
  accent-strong: "#3d48bf"
  accent-tint: "#e9ebfb"
  on-accent: "#ffffff"
  series-1: "#5258da"
  series-2: "#e2457f"
  series-3: "#cc6a00"
  series-4: "#0b9279"
  series-5: "#6b72d4"
  tile-1: "#5258da"
  tile-2: "#e2457f"
  tile-3: "#cc6a00"
  win: "#12804f"
  win-tint: "#dff5ea"
  loss: "#cc3347"
  loss-tint: "#fde4e8"
  warn: "#b45309"
  warn-tint: "#fff3c4"
  warn-ink: "#7a5a00"
  bg-dark: "#12141f"
  surface-dark: "#1b1e2e"
  surface-2-dark: "#242838"
  text-dark: "#eceef8"
  text-muted-dark: "#9ba1bc"
  line-dark: "#3a405a"
  accent-dark: "#7b82f0"
  accent-strong-dark: "#959bf5"
  accent-tint-dark: "#262b4a"
  on-accent-dark: "#0f1120"
  series-1-dark: "#7b82f0"
  series-2-dark: "#f66fa0"
  series-3-dark: "#f8b36a"
  series-4-dark: "#3fd2b6"
  series-5-dark: "#5f66b8"
  win-dark: "#3ed48e"
  win-tint-dark: "#153a2a"
  loss-dark: "#f2728a"
  loss-tint-dark: "#3d1c24"
  warn-dark: "#fbbf24"
  warn-tint-dark: "#3a2a0a"
  warn-ink-dark: "#fde68a"
typography:
  display:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "1.375rem"
    fontWeight: 800
    lineHeight: 1.5
  headline:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "1.125rem"
    fontWeight: 700
    lineHeight: 1.5
  title:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "1rem"
    fontWeight: 700
    lineHeight: 1.5
  body:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "0.875rem"
    fontWeight: 600
    lineHeight: 1.5
    letterSpacing: "normal"
  number-md:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "1.5rem"
    fontWeight: 800
    lineHeight: 1.1
    fontFeature: "tabular-nums"
  number-lg:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
    fontSize: "2.25rem"
    fontWeight: 800
    lineHeight: 1
    fontFeature: "tabular-nums"
rounded:
  sm: "0.5rem"
  md: "0.875rem"
  lg: "1.25rem"
  full: "999px"
spacing:
  "1": "0.25rem"
  "2": "0.5rem"
  "3": "0.75rem"
  "4": "1rem"
  "5": "1.5rem"
  "6": "2rem"
  "7": "3rem"
components:
  card:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.lg}"
    padding: "{spacing.4}"
  panel:
    backgroundColor: "{colors.surface-2}"
    textColor: "{colors.text}"
    rounded: "{rounded.md}"
    padding: "{spacing.4}"
  chip:
    backgroundColor: "transparent"
    textColor: "{colors.text-muted}"
    typography: "{typography.body}"
    rounded: "{rounded.full}"
    padding: "0 {spacing.3}"
    height: "2.75rem"
  chip-hover:
    backgroundColor: "{colors.accent-tint}"
    textColor: "{colors.text-muted}"
  chip-selected:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.on-accent}"
  segment-track:
    backgroundColor: "{colors.surface-2}"
    rounded: "{rounded.full}"
    padding: "{spacing.1}"
  segment-item:
    backgroundColor: "transparent"
    textColor: "{colors.text-muted}"
    typography: "{typography.title}"
    rounded: "{rounded.full}"
    height: "2.25rem"
  segment-item-selected:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.accent}"
  tabbar-item:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text-muted}"
    typography: "{typography.label}"
    height: "3.5rem"
  tabbar-item-current:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.accent}"
  nav-side-item:
    backgroundColor: "transparent"
    textColor: "{colors.text-muted}"
    typography: "{typography.title}"
    rounded: "{rounded.md}"
    padding: "0 {spacing.3}"
    height: "2.75rem"
  nav-side-item-current:
    backgroundColor: "{colors.accent-tint}"
    textColor: "{colors.accent}"
  tag:
    backgroundColor: "{colors.surface-2}"
    textColor: "{colors.text-muted}"
    typography: "{typography.label}"
    rounded: "{rounded.full}"
    padding: "2px 10px"
  tag-win:
    backgroundColor: "{colors.warn-tint}"
    textColor: "{colors.warn-ink}"
  tag-glory:
    backgroundColor: "{colors.warn-tint}"
    textColor: "{colors.warn-ink}"
  tag-pending:
    backgroundColor: "{colors.accent-tint}"
    textColor: "{colors.accent}"
  tag-result-w:
    backgroundColor: "{colors.win-tint}"
    textColor: "{colors.win}"
  tag-result-l:
    backgroundColor: "{colors.loss-tint}"
    textColor: "{colors.loss}"
  stat-tile:
    backgroundColor: "{colors.tile-1}"
    textColor: "#ffffff"
    typography: "{typography.number-lg}"
    rounded: "{rounded.lg}"
    padding: "{spacing.4}"
  section-link:
    backgroundColor: "transparent"
    textColor: "{colors.accent}"
    typography: "{typography.label}"
  section-link-hover:
    textColor: "{colors.accent-strong}"
  data-note:
    backgroundColor: "{colors.warn-tint}"
    textColor: "{colors.warn-ink}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "{spacing.3} {spacing.4}"
  offline-bar:
    backgroundColor: "{colors.warn-tint}"
    textColor: "{colors.warn-ink}"
    rounded: "{rounded.sm}"
    padding: "{spacing.2} {spacing.3}"
  update-bar:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.full}"
    height: "2.75rem"
  update-bar-hover:
    backgroundColor: "{colors.accent-strong}"
  switch:
    backgroundColor: "{colors.line}"
    rounded: "{rounded.full}"
    height: "1.75rem"
  switch-on:
    backgroundColor: "{colors.accent}"
  empty-state:
    backgroundColor: "{colors.surface-2}"
    textColor: "{colors.text-muted}"
    rounded: "{rounded.md}"
    padding: "{spacing.6} {spacing.4}"
  team-badge:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.full}"
    size: "3rem"
  rank-dot-top:
    backgroundColor: "{colors.accent-tint}"
    textColor: "{colors.accent}"
    typography: "{typography.title}"
    rounded: "{rounded.full}"
    size: "1.5rem"
  rank-dot:
    backgroundColor: "transparent"
    textColor: "{colors.text-muted}"
    rounded: "{rounded.full}"
    size: "1.5rem"
---

# Design System: VStat 企排

## Overview

**Creative North Star: "賽後看板"**

球迷在看台或客廳拿起手機，想在幾秒內知道誰贏、幾比幾、自己的隊排第幾。整站因此長成一面即時比分看板：淺灰藍的桌面上放著白色大圓角卡片，卡片之間靠底色差與一層極淡的陰影分開，沒有彩色邊條、沒有一頁一樣的垂直清單。靛藍只有一個職責——說「你在哪、可以點哪」：導覽選中、區塊右上的小連結、比分中間的冒號、PR 值進度條。粉、橘、靛三色只給數據本身（數據磚與圖表序列），從不拿來裝飾介面。

密度偏緊但不擠：卡片內距 16px（桌面 24px），列表卡片間距 12px，表格列高 48px，所有可點的東西至少 44px 高。文字一律系統字型（使用者決定，不載網路字型），正文最小 16px，數字用 800 字重加 tabular 數字讓比分與戰績欄對齊。深淺兩套跟隨系統設定，深色模式把卡片陰影換成 1px 邊線。

美學來源是使用者釘定的運動即時比分 dashboard 參考截圖（`.impeccable/reference/redesign-2026-10-reference.png`）：釘的是卡片、配色、圓角、圖表風格，不是其資訊架構。確認拒絕的預設：灰底單一黑色強調、隊色左邊條卡片、每頁一樣的垂直清單、emoji 或 unicode 符號當 icon。

**Key Characteristics:**
- 淺灰藍底 + 白色 20px 圓角卡片，淺色靠軟陰影、深色靠 1px 邊線分層
- 靛藍只標「位置與動作」；粉／橘／靛三色只給數據
- 系統字型；數字 800 tabular，正文 ≥16px
- 全站統一的「對陣式」賽事卡：左右隊徽、中間局數比，整卡可點、hover 升起
- 隊徽圓形白底；無隊徽才退回隊色圓標＋簡稱；隊色來自資料庫、不可改
- 手機（<64rem）是 app 式殼層：吸頂頂部列＋底部五格分頁列＋底部面板；桌面 ≥64rem 變左側 17rem sidebar
- 對比值由 `src/lib/tokens.test.ts` 鎖住：文字對 4.5:1、分隔線 1.5:1、圖表序列 3:1

## Colors

一組靛藍系中性色加一個靛藍主色，配粉／橘／靛三條資料序列與勝敗警示語意色；淺深兩套各自獨立定義，鍵名相同。雙模式跟隨系統設定（`color-scheme: light dark` 搭配 `@media (prefers-color-scheme: dark)` 覆寫同一組 token），不做手動切換開關；`app.html` 兩種模式各放一個 `<meta name="theme-color">`，對應 `--bg`（`#f3f4f9`／`#12141f`）。

### Primary
- **靛藍 Accent**（`accent`，深色 `accent-dark`）：分頁列選中項文字與頂端指示條、「更多」面板與桌面 sidebar 的選中項、桌面 sidebar 右側 3px 指示條、區塊標題右側的小連結、返回連結、比分冒號、PR 值進度條、甜甜圈進度、focus outline。只說「你在哪、可以點哪」。
- **靛藍 Strong**（`accent-strong`）：連結 hover 時的文字色，配 underline offset 0.2em。
- **靛藍 Tint**（`accent-tint`）：選中項底色（桌面 sidebar、前三名名次圓點）、chip hover、甜甜圈與 PR 條的軌道、`::selection` 底色、「未開打」標籤底。深色模式的 tint 正是淺色模式的 `text` 值。
- **On Accent**（`on-accent`）：靛藍底上的文字；深色模式改為近黑 `#0f1120`，因為深色主色變淺。

### Secondary（資料序列）
- **序列靛**（`series-1`）、**序列粉**（`series-2`）、**序列橘**（`series-3`）：數據磚底色（勝／敗／積分、三大項）與圖表前三條序列。深色模式整組換成更亮的對應色。
- **序列青**（`series-4`）、**序列淡靛**（`series-5`）：只在 ECharts 圖表第四、五條序列出現，介面上不使用。序列淡靛與序列靛太接近，排在最後；目前沒有圖畫到第五條。
- **數據磚底**（`tile-1/2/3`）：與淺色序列靛／粉／橘同值，但**兩種模式同值**——它是彩色面，白字對比在深色模式也要固定；`BigStat` 與球隊頁的磚只讀這三個 token，不讀 `series-*`。

### Tertiary（語意）
- **勝**（`win`／`win-tint`）、**敗**（`loss`／`loss-tint`）：戰績表「近五場」的勝敗小標籤（底 tint、字主色）。賽事卡上的「勝」標籤**不用**這組，用警示黃（見 Named Rules）。
- **警示黃**（`warn`／`warn-tint`／`warn-ink`）：資料備註 DataNote（底 tint、字 ink），以及賽事卡勝方旁的「勝」標籤。
- **勝敗不只靠顏色辨識**：賽事卡以「勝」標籤與字色對比區分（敗方整欄轉 `text-muted`），戰績表近五場以「勝」「敗」文字搭配底色，拿掉顏色仍看得出誰贏。

### Neutral
- **桌面底**（`bg`）：頁面背景；賽事列表的月份 chip 列吸頂時也用它當純色底。
- **卡面**（`surface`）：卡片、頂部列／sidebar／分頁列／底部面板、分段控制選中項、ECharts tooltip 底。
- **內嵌面板**（`surface-2`）：卡片內要圈出的區域、分段控制軌道、空狀態、球員背號圓點、戰績展開列、階段／黃金決勝局標籤底。
- **深藍黑文字**（`text`）：標題、正文、勝方數字。
- **附註灰**（`text-muted`）：日期、場館、欄名、位置、敗方隊名與數字、未選中的導覽項。
- **分隔線**（`line`）：表格列線、卡片內的次級分隔、深色模式卡片邊線（`--card-edge`）、隊徽圓標的 1px 內描邊。

中性色刻意以角色命名，不另設 gray-1 到 gray-9 數字階，避免元件各自挑灰導致淺深模式漂移；需要新灰階就新增角色 token 並補進 `tokens.test.ts` 的對比配對。

### Named Rules
**The One Job Rule.** 靛藍只出現在「我在哪、可以點什麼」的位置：選中狀態、連結、焦點、進度。它不當裝飾、不當資料色；資料色只從 `series-*` 拿；圖表上顏色代表球隊身分時才改用 `teamPalette().chart`。

**榮耀標籤規則：勝與王用警示黃。** 賽事卡勝方旁的「勝」與排行榜的「得分王、攻擊王、攔網王、發球王」標籤用 `warn-tint`／`warn-ink`；王的稱號只出現在四個稱號榜的第一名列（並列都加）與本季四王卡。戰績表近五場的 W／L 仍用 `win`／`loss` 語意色。兩者不互換。

**The Contrast Gate Rule.** `src/lib/tokens.test.ts` 直接解析 `app.css`，淺深兩套各自檢查：`text`、`text-muted`、`win`、`loss`、`warn`、`focus` 對 `bg` 與 `surface`、`on-accent` 對 `accent`、`warn-ink` 對 `warn-tint` 皆 ≥4.5:1；`line` 對 `surface` ≥1.5:1；每條 `series` 對 `bg` ≥3:1；前四條 `series` 兩兩 OKLab ΔE ≥15（目前圖表最多同時畫四條）；兩套模式必須定義同一組鍵名。`text-muted`、`line`、`series-*`、`win`、`loss` 的值都是為了過這道門而比原始規格更深的，改色先跑 `npm run test:unit`。隊色衍生值另由 `src/lib/color.test.ts` 與 `src/lib/teamPalette.test.ts` 對全部球隊驗證（`onFill` 對隊色、`ink` 對淺深兩種表面 ≥4.5:1，`chart` 對淺深兩種表面 ≥3:1）；改任何色值都必須讓這些測試過關。

**The Two Copies Rule.** 色值只准在三處出現：`src/app.css`（唯一來源）、`src/lib/chart/theme.ts`（ECharts 不吃 CSS 變數）、`src/lib/color.ts` 的 `SURFACE`（隊色對比計算）。後兩處由 `tokens.test.ts` 鎖住必須與 `app.css` 相同；其他檔案一律 `var(--token)`。

**The Team Colour Rule.** 隊色由資料庫 `teams.color` 給定、不可改。`teamPalette()` 只衍生五個值：填色、填色上的黑或白字（WCAG 亮度門檻 0.179）、淺色與深色表面上達 4.5:1 的文字色、對淺色與深色表面同時達 3:1 的圖表色（後三者只動明度、不動色相）。`fill` 只當底色，隊色當文字一律用 `ink` 變體（CSS 讀 `--team-ink`，由 `app.css` 隨模式切換），避免淺色隊色直接當字對比不足；圖表上顏色代表球隊時只用圖表色，不用原始隊色。靠隊色區分的地方一定有簡稱文字。

## Typography

**Display Font:** system-ui（依序退回 -apple-system、Segoe UI、Roboto、Noto Sans TC、PingFang TC、Microsoft JhengHei、sans-serif）
**Body Font:** 同上，單一字型堆疊
**Label/Mono Font:** 無獨立字型；數字靠 `font-variant-numeric: tabular-nums`（設在 `html`）對齊

**Character:** 系統字型是使用者的決定（不載網路字型），個性全靠字重與尺寸對比：標題 700／800、附註 600、數字 800。中文與英數混排 letter-spacing 維持 normal；只有隊徽圓標內的簡稱用 0.02em。

### Hierarchy
- **Display**（800，`--text-xl` 1.375rem，≥64rem 升到 `--text-2xl` 1.75rem）：每頁唯一的 h1，如「2025-26 男子組」、球隊名、球員名；`text-wrap: balance`。
- **Headline**（700，`--text-lg` 1.125rem）：區塊標題 h2（最新比分、戰績、賽事），放在卡片**外**上方，與卡片間距 12px；右側可配一個 `--text-sm` 700 靛藍小連結。桌面 sidebar 站名也是這級但 800。
- **Title**（700，`--text-md` 1rem）：h3、隊名、球員名、導覽項、分段控制。
- **Body**（400，`--text-md` 1rem，行高 1.5）：正文與表格內容；最小 16px，不往下降。`--measure: 40rem` 保留給文字段落（目前無段落使用）。
- **Label**（600 或 700，`--text-sm` 0.875rem，附註灰）：日期、場館、欄名、位置、數據磚標籤、狀態標籤（700）。只給附註，不給正文。
- **Number MD**（800，`--num-md` 1.5rem）：比分冒號、戰績展開列的大數字、甜甜圈 88px 中心數字、單場數據的主要欄。
- **Number LG**（800，`--num-lg` 2.25rem，行高 1）：賽事卡局數比「3 : 1」、數據磚大數字（≥40rem）。

### Named Rules
**The Heavy Number Rule.** 任何「數字就是結論」的地方（比分、勝敗場、積分、PR 值）用 `--weight-num: 800` 加 tabular；敗方或次要的數字改 `text-muted` 而不是減字重。

**The 16px Floor Rule.** 正文與表格內容最小 16px；`--text-sm`（14px）只給日期、場館、欄名、位置這類附註與標籤。例外：隊色圓標無隊徽時退回的圓內簡稱屬裝飾文字（`aria-hidden`，名稱由旁邊文字承載），字級隨尺寸縮放（sm 10px／md 12px／lg 16px／xl 24px），不受 16px 下限約束。

## Layout

手機優先、單欄。內容欄（`.wrap`，含 `<main>` 與頁尾 `SiteFooter`）內距 16px（加安全區）、底部 48px 加分頁列高度與底部安全區，頁尾與主內容間距 48px；頁面內容由 h1 起頭，區塊 h2 在卡片外，列表卡片用 grid、間距 12px（`.cards`）。間距以 4px 為基準的七階（`--space-1..7`：4／8／12／16／24／32／48px），最常用的是 12px（元素間）、8px（內部）、16px（卡片內距）。`SiteFooter`（`<footer>`）每頁都有，上方以 1px `--line` 分隔、`--text-muted` 16px、連結帶底線；不收 props、自行 import `site.json`，固定三行（ADR 0022）：第一行是台北時間到分的資料更新時間（`<time datetime>`），後面接「版本」加建置時那個 commit 的 7 碼短碼（純文字、不做連結，整段不拆行；`npm run dev` 與拿不到 git 的本機建置顯示 `dev`，值由 `vite.config.ts` 注入成 `__BUILD_VERSION__`）；第二行是一句非官方與資料來源聲明；第三行是版權行加「關於本站」「通知」「TVL 官網」「回報錯誤或許願」四個連結（外部兩個開新分頁帶 `rel="noopener"`）。商標、授權與流量統計的完整說明在「關於本站」頁。

斷點只有三個：
- **≥40rem**：球隊列表變兩欄；數據磚內距從 12px 升到 16px、數字從 `--num-md` 升到 `--num-lg`。
- **≥48rem**（單場數據表）／**容器 ≥44rem**（戰績表，用 `@container standings`）：隱藏「詳細」展開鈕，直接顯示寬欄。球員頁逐場紀錄同樣是 48rem，但看容器寬度（`container-type: inline-size`，見「展開式明細表」）。三張表的門檻各自留在元件，共用的只有 `--wide-cols`／`--expander` 開關。
- **≥64rem**：頂部列與分頁列隱藏；`body` 變成 `grid-template-columns: var(--sidebar) minmax(0, 1fr)`（`--sidebar: 17rem`）；SiteHeader 的 `<header>` 變成 sticky、`100dvh` 高、可捲的左側 sidebar（內距 24px，右側 1px `--card-edge` 邊線，淺色模式透明）；內容欄 `.wrap` 內距 32px／48px、`max-inline-size: 72rem`、靠左貼 sidebar 不置中，頁尾隨內容欄落在 sidebar 右側。卡片內距升到 24px，h1 升到 1.75rem。首頁雙欄 `minmax(0,1fr) 22rem`（左：最新比分＋下一場＋各週比賽場館；右：戰績摘要）、賽事列表雙欄、球隊列表三欄。

導覽在兩種版型各輸出一套，CSS 只顯示其中一套（斷點 64rem，`+layout.svelte`）：<64rem 顯示頂部列 TopBar 與分頁列 TabBar，SiteHeader（側欄）`display: none`；≥64rem 顯示 SiteHeader（站名、非官方註記、組別 SegmentNav、賽季 SeasonSwitch、七項 SiteNav），TopBar 與 TabBar `display: none`。兩套共用 `nav.ts` 的 `NAV_ITEMS`（導覽項定義）、`SegmentNav` 與 `SeasonSwitch`；桌面 sidebar 的賽季 chip 改 `auto-fit minmax(3.75rem,1fr)` 網格，導覽項顯示圖示。

觸控目標 `--tap: 2.75rem`（44px）：chip、分頁列格、導覽項、展開鈕、返回鈕與返回連結全部 ≥44px。賽事列表與排行榜的吸頂列貼在 `--shell-top`（手機＝頂部列高＋上安全區，桌面 0），純色 `--bg` 底、不模糊，章節 `scroll-margin-block-start` 預留 `--shell-top` + 列高 + 16px。

### 手機殼層（<64rem）
安全區：`app.html` 設 `viewport-fit=cover`；`app.css` 定義 `--safe-top/right/bottom/left`（`env(safe-area-inset-*, 0px)`）。頂部列墊上安全區（高度 `--shell-top`＝`--topbar-h` 3.5rem + `--safe-top`），分頁列墊下安全區（高度 `--tabbar-h` 3.5rem + `--safe-bottom`），左右安全區加進各自的水平內距；內容欄底部加 `--tabbar-h` 與 `--safe-bottom`、錨點捲動 `scroll-padding-block-end` 同理。不設 `apple-mobile-web-app-status-bar-style`。層級 `--z-topbar`、`--z-tabbar` 都是 10，遮罩色 `--scrim`（淺色 rgba(38,43,74,0.45)、深色 rgba(0,0,0,0.6)）。

## Elevation & Depth

混合式：淺色模式靠一層極淡的雙層陰影分出卡片，深色模式陰影歸零、改用 1px `--line` 邊線（`--card-edge` 在淺色是 `transparent`、深色是 `var(--line)`，所以 `.card` 永遠帶 `border: 1px solid var(--card-edge)`，不必改元件）。卡片內的次級分層不再疊卡，只用 `--surface-2` 內嵌面板或 1px `--line` 細線。

### Shadow Vocabulary
- **Card**（`box-shadow: 0 6px 20px rgba(38, 43, 74, 0.07), 0 1px 2px rgba(38, 43, 74, 0.05)`；深色 `none`）：`.card`、手機頂部列、分段控制選中項。陰影色是 `text` 的靛藍黑，不是純黑。
- **Pop**（`box-shadow: 0 12px 32px rgba(38, 43, 74, 0.14)`；深色 `0 12px 32px rgba(0, 0, 0, 0.5)`）：可點卡片 hover 升起（配 `translateY(-2px)`）、ECharts tooltip。
- **Badge inset**（`inset 0 0 0 1px var(--line)`）：有隊徽的圓標用內描邊，不用外陰影。

### Named Rules
**The Lift-On-Hover Rule.** 陰影只在兩個狀態出現：靜止的 Card，與 hover 的 Pop。沒有第三級。hover 升起只在 `@media (hover: hover)` 與非 reduced-motion 下位移。

**The No Nesting Rule.** 卡片不包卡片。卡片裡要分區就用 `--surface-2` 面板（radius md）或 1px `--line` 線。

## Shapes

圓角三級加圓形：卡片 20px（`--radius-lg`）、內嵌面板與桌面導覽項 14px（`--radius-md`）、chip／標籤／分段控制／PR 條 999px（`--radius-full`），隊徽、名次圓點、背號圓點、甜甜圈是正圓。ECharts tooltip 12px、長條頂端 `[6, 6, 0, 0]`。`--radius-sm: 0.5rem` 只有離線細條使用（styleguide 頁的色票框不算）。

邊線極少：淺色模式卡片無邊線，表格只有列線（1px `--line`），有隊徽的圓標 1px 內描邊，深色模式卡片 1px 邊線。沒有彩色左邊條、沒有外框按鈕。Icon 全部是手寫 inline SVG：24 viewBox、`fill="none"`、`stroke="currentColor"`、stroke-width 1.75、round cap／join，預設 20px，集中在 `Icon.svelte`（home、calendar、trophy、shield、user、podium、chevron-left、chevron-down、arrow-up-right、map-pin、more、add-square、bell、close）；podium 是三階頒獎台，給導覽「排行榜」；add-square 是圓角方框內畫十字（rect 16px、rx 4），給「更多」面板的「加到主畫面」；bell 是鐘形加底部鈴舌，給「更多」面板的「通知」；close 是兩條交叉斜線，給首頁提示卡的關閉鈕。

## Components

**元件慣例：** 元件放在 `web/src/lib/components/`，一律使用 token、不寫死色值；新的按鈕或連結樣式先套 `web/src/app.css` 的全域元件 class（`.chip`、`.card`、`.tag`），元件內只寫與它不同的屬性（例如頂部列的賽季鈕套 `chip`，只改配色與字重）；審查時重寫了這些 class 已有樣式就退回。

### 卡片 Card
純白面、20px 圓角、Card 陰影（深色改邊線）、內距 16px（≥64rem 24px）。`a.card` 或 `MatchLink` 包起來時 hover `translateY(-2px)` + Pop 陰影，160ms ease-out。區塊 h2 放卡片外。戰績表的卡片內距縮為 8px／12px（容器 ≥44rem 時 12px／16px）讓表格貼邊。

### 內嵌面板 Panel／空狀態 EmptyState
`--surface-2` 底、14px 圓角、內距 16px；空狀態內距 32px／16px、置中、附註灰文字、標題與提示都是 16px，以一句話說明沒有什麼、可補一句能做什麼，不放插圖。

### Chip（賽季、月份與排行榜項目跳轉、指標切換）
藥丸形、透明底、附註灰 600、高 44px、左右內距 12px；hover 靛藍 tint；選中（`aria-current` 或 `aria-pressed="true"`）靛藍底白字。桌面 sidebar 的賽季 chip 縮為 36px 高、14px 700、置中。

### 分段控制 SegmentNav（組別）
軌道 `--surface-2` 藥丸形、內距 4px；兩個等寬項目各 36px 高、700；未選附註灰（hover 轉 `text`），選中白底（深色 `surface`）+ Card 陰影 + 1px `--card-edge` 內 outline + 靛藍文字。focus 時 outline 換回靛藍、offset 2px。標籤桌面用「男子組」「女子組」，手機頂部列用短標「男子」「女子」，項目至少 44px。

### 導覽 SiteNav（桌面側欄）
七項固定順序（`nav.ts` 的 `NAV_ITEMS`）：首頁、賽事、戰績、球隊、球員、排行榜、歷史紀錄；地標名稱「頁面」。≥64rem 直排，每項 44px 高、14px 圓角、圖示 20px + 文字、靠左；選中改成靛藍 tint 底 + 靛藍字，並以 `::after` 在 sidebar 右緣畫 3px 寬、上下內縮 8px 的靛藍指示條（絕對定位到 `-24px`，不是 border）。<64rem 隱藏，改由分頁列承擔。

### 頂部列 TopBar（手機）
`position: sticky` 貼頂、高 `--shell-top`、`--surface` 底、Card 陰影加 1px `--card-edge` 底線；左右內距 12px 加安全區。左側是站名連結「VStat 企排」（`--text-lg` 800，連到首頁），在單場、球隊、球員三種詳情頁換成返回鈕（通知頁也換成返回鈕，並在其右側加頁名，見「通知頁」）；右側是組別 SegmentNav（短標、14px）與賽季鈕。賽季鈕是套用 `chip` 的按鈕：靛藍 tint 底、靛藍 700 字、尾端 chevron-down 圖示，點開賽季面板；`aria-label` 為「切換賽季，目前 <賽季>」。歷史紀錄頁不屬於任何賽季，不顯示賽季鈕。`/`、404、styleguide 沒有賽季與組別，頂部列只有站名；通知頁同樣沒有賽季與組別，頂部列只有返回鈕與頁名。

### 分頁列 TabBar（手機）
固定在底部、`--surface` 底、頂緣 1px `--line`；`<nav aria-label="主要分頁">`（桌面側欄仍是「頁面」）。五格等寬，順序固定：首頁、賽事、戰績、球隊、更多；每格 ≥44px、上圖示 + 下文字 14px、附註灰。選中格（`aria-current="page"`）靛藍字 700，頂端畫 32px 寬、4px 高的靛藍藥丸尾（`::before`）。前四格是連結；「更多」是 `button`（`aria-haspopup="dialog"`），點開「更多」底部面板，球員、排行榜、歷史紀錄與通知頁都算「更多」選中。沒有賽季或組別的頁（`/`、404、styleguide）連到現行賽季與預設組別（男子組），不標目前頁。

### 底部面板 BottomSheet（「更多」與賽季共用）
原生 `<dialog>`，用 `showModal()` 開啟，Esc 關閉；遮罩由 dialog 本身撐滿視窗當背景（`--scrim`），`::backdrop` 設為透明——iOS 17.4 前 `::backdrop` 不繼承自訂屬性。內容是貼底的面板：`--surface` 底、上兩角 20px、Pop 陰影、最高 80dvh 可捲，內距 12px／16px，底部與左右加安全區。點遮罩或面板內任一連結即關閉，關閉後把焦點還給觸發鈕（Safari 點按鈕不會讓按鈕取得焦點，不靠瀏覽器還原）。「更多」面板（`aria-label="更多"`）放直排連結，順序固定：球員、排行榜、歷史紀錄、通知（bell 圖示，連到通知頁，一律出現），最後是只在手機瀏覽器分頁內才有的「加到主畫面」（add-square 圖示，同樣連到通知頁；獨立視窗與桌面瀏覽器不出現），每項 44px 高、14px 圓角、圖示 + 文字 16px 700，目前項靛藍 tint 底。連結清單下方依離線資料狀態放一行 14px 附註灰說明（上緣間距 12px、左右內距 12px）：備好時「可離線使用，資料更新至 M/D」，準備中「離線資料準備中」，其他狀態不顯示這一行。賽季面板（`aria-label="賽季"`）是 SeasonSwitch 的直排清單：每季一顆 `chip`，700、16px、選中靛藍底白字。

### 返回鈕（手機）
出現在單場、球隊、球員頁（`nav.ts` 的 `detailListOf` 判定）與通知頁，取代頂部列的站名；44px 圓形、24px chevron-left 圖示，`aria-label="返回"`，按下底色 `accent-tint`。它是 `<a href=上一層列表>`（賽事列表、球隊列表、球員列表；單場頁帶日期時落在該月份錨點，由 `links.ts` 組出；通知頁連到首頁 `/`），所以重新整理或直接開啟深層頁時回到上一層列表。站內導覽深度（`nextDepth`，只存記憶體、重新整理歸零）>0 時，左鍵單擊攔下改呼叫 `history.back()`，回到使用者真正來的頁；帶修飾鍵或非左鍵不攔，保留開新分頁。內文原本的「賽事列表」「球隊列表」「球員列表」返回連結在 <64rem 隱藏、≥64rem 保留。

### 通知頁（`/notifications/`）
頁名是 `nav.ts` 的 `NOTIFICATIONS_TITLE`「通知」。入口：「更多」面板的「通知」列與只在手機瀏覽器分頁內才有的「加到主畫面」列（兩列都連到這頁）、頁尾連結列的「通知」、首頁提示卡的「設定通知」連結。<64rem 頁面的 h1 視覺上隱藏（該頁自己的 `position: absolute`、1px、`clip-path` 樣式，`app.css` 沒有共用 class），只留給輔助科技，頁名改由頂部列顯示：返回鈕（見「返回鈕」）右側接 `--text-lg` 700 的頁名，不顯示組別與賽季控制。≥64rem 顯示 h1，桌面 sidebar 只留七項導覽，不含組別與賽季。內文不包卡片，直接排在內容欄上，段落間距 12px；瀏覽器知道能否推播之前（prerender 的 HTML）只有 h1。依瀏覽器能力分兩種版面：

- **不支援推播**（`push.support === false`，自我移除版也算不支援）：一行「加到主畫面後才能開啟通知」，接安裝說明（見下）。
- **支援推播**：由上而下是開關列、隱私說明、組別勾選、狀態文字，最後視環境補一段「加到主畫面」。

**開關列**：兩列，「賽果摘要」（說明「有新賽果進站時通知」）與「今日賽事」（說明「比賽日上午 10 點通知當天各場的開賽時間與賽前勝率」）。每列是兩欄 grid：左欄名稱 700 加下方說明（`--text-sm`、`text-muted`），右欄開關；列高至少 `--tap`、上下內距 12px、列間 1px `--line` 底線。開關是 `input[type=checkbox][role=switch]`、`aria-describedby` 指向說明，軌道 3rem × 1.75rem、`--radius-full`；關時軌道 `line`、旋鈕 `surface`，開時軌道 `accent`、旋鈕右移 1.25rem，160ms ease-out。失敗時把開關彈回原狀。

**隱私說明**：固定顯示（只要支援推播，不論開關狀態）的一段 `--text-sm`、`text-muted` 文字，說明本站會存這台裝置的推播位址（由 Apple、Google 等推播服務產生）與所選通知種類、組別，存放在 Cloudflare，不存姓名、帳號或任何能認出使用者的資料，兩種通知都關掉就刪除、推播服務回報位址失效時也刪除。

**組別勾選**：`<fieldset>` 加 legend「組別」（700），內有「男子組」「女子組」兩個核取方塊，每個至少 `--tap` 高、核取方塊與文字間距 8px、橫排可換行（間距 8px／24px）。只在已允許通知且至少一個開關為開時出現；兩個至少留一個，只剩一個勾著時那一格停用。

**狀態文字**：開關與組別下方一個 `<p role="status">`，最小高度 1.5em（有無文字都不讓版面跳動）。同一時間只顯示一則，優先序為：

1. 系統通知權限被拒（`denied`）：「你先前選了不允許通知。請到系統設定允許『VStat 企排』的通知，再回來開啟。」
2. 離線：「連上網路後才能更改」
3. 操作結果：開啟成功「已開啟」、失敗「目前無法開啟通知，請稍後再試」；沒有操作過就是空的。

權限被拒、離線與送出中（`push.busy`）三種狀態下所有開關與核取方塊一律 `opacity: 0.5`、`cursor: not-allowed`、停用。從系統設定改權限再切回頁面時，頁面會重新讀一次權限與推播訂閱。

**安裝說明**（不支援推播時直接顯示；支援推播且在手機瀏覽器分頁內時，放進 `section`，上方間距 24px，標題 h2「加到主畫面」）：依 `installGuide.ts` 判定的環境顯示不同說明。iOS Safari 是「點分享鈕、選『加入主畫面』、點『加入』」三步有序清單（清單左內距 32px）；iOS 其他瀏覽器與 Android 其他瀏覽器分別請改用 Safari、Chrome 開啟；Android Chrome 在可安裝時顯示 `class="chip install"` 的「安裝 VStat 企排」鈕（`accent` 底、`on-accent` 字，hover `accent-strong`），否則請從 Chrome 選單加入；獨立視窗顯示「已經從主畫面開啟 VStat 企排，不用再加一次。」；桌面瀏覽器請改用手機瀏覽器開啟。獨立視窗與桌面瀏覽器在支援推播時不顯示這一段。

### 首頁提示卡 PushPrompt
放在首頁 h1 與雙欄區塊之間（`[season]/[group]/+page.svelte`），套全域 `.card` 與 `.rise`（首屏進場），下方間距 24px。只在四個條件同時成立時渲染：從主畫面開啟（獨立視窗）、沒按過關閉也沒在獨立視窗裡進過通知頁、瀏覽器支援推播、系統通知權限還沒決定（`default`）且沒有推播訂閱；權限與訂閱每次掛載都重問瀏覽器，問完才決定顯不顯示，所以不會先閃一下再消失。內容：一行文字「想在有新賽果、比賽日早上收到通知嗎？」（高度至少 `--tap`）、一顆套用全域 `.chip` 的連結「設定通知」（`accent-tint` 底、`accent` 字、`--text-sm`、700，連到 `/notifications/`）、右側關閉鈕。關閉鈕是 `--tap` 見方的圓形（`--radius-full`），透明底、`text-muted` 的 close 圖示，`aria-label="關閉這則提示"`，hover 底色 `surface-2`、字色 `text`。<40rem 是兩欄 grid：文字與連結上下疊在左，關閉鈕佔右欄；≥40rem 改成文字、連結、關閉鈕同列。卡片內距上下 12px、右側 8px。按關閉鈕，或在獨立視窗裡進過通知頁，都會在瀏覽器儲存空間寫下同一個記號，之後不再出現（瀏覽器分頁內進通知頁不寫：iPhone 加到主畫面後的 app 讀得到 Safari 分頁留下的記號，#285）；讀寫失敗當作沒關過。

### 離線細條 OfflineBar
放在 `<main>` 最上面（`+layout.svelte`），只在離線時渲染一個 `<p role="status">`，線上時不輸出任何元素；不吸頂，跟著頁面捲走。`warn-tint` 底、`warn-ink` 字、14px 700、`--radius-sm` 圓角、內距 8px／12px、下方間距 16px，文字「離線中，資料更新至 M/D」（日期取 `site.json` 的 `generated_at`，台北時區）。

離線與否看向自己站台要 `_app/version.json` 的探測結果（5 秒沒回應算失敗），不看 `navigator.onLine`。探測的時機是頁面啟動、換頁、瀏覽器的 `online`／`offline` 事件、分頁回到前景；失敗後隔 5 秒、15 秒、60 秒自己再探測，之後每 60 秒一次，連得上就把細條收掉。分頁在背景時不重試，回到前景那一次探測會接手。規則在 `serviceWorkerState.svelte.ts` 的 `probeConnection`。

### 更新條 UpdateBar
`position: fixed`、`--z-tabbar` 層級，水平置中。<64rem 貼在分頁列正上方（`--tabbar-h` + `--safe-bottom` + 4px）；≥64rem 離視窗底 24px，從 sidebar 右緣起算在內容欄置中。外層 `<div role="status">` 常駐在 DOM 裡讓輔助技術報讀，`pointer-events: none` 不攔截點擊；有新版時才出現一顆套用全域 `.chip` 的按鈕「有新資料，點此更新」，`pointer-events: auto`，`accent` 底、`on-accent` 字、Pop 陰影，hover 換 `accent-strong`。

### 標籤 Tag
藥丸形、14px 700、`padding: 2px 10px`、`nowrap`。預設 `surface-2`／附註灰（階段、週次、黃金決勝局、超過 5 分鐘沒有換新的即時比分「HH:MM 的比分」）；`tag-win` 警示黃（賽事卡「勝」）、`tag-glory` 同樣使用 `warn-tint`／`warn-ink`（排行榜四個王的稱號）；`tag-pending` 靛藍 tint／靛藍（「未開打」「進行中」）；戰績表近五場 `.w`／`.l` 用 `win-tint`／`win`、`loss-tint`／`loss`，內距改 `0 8px`。

### 區塊連結 Section link
h2 同列右側，`--text-sm` 700 靛藍；hover `accent-strong` + underline。返回連結（「賽事列表」「球隊列表」「球員列表」，只在 ≥64rem 顯示）同色、600、44px 高、chevron 圖示。

### 數據磚 StatTile
20px 圓角、`--tile` 底色（`tile-1/2/3` 擇一，兩種模式同值）、白字；右上 96px 與左下 72px 兩個 `rgba(255,255,255,0.14)` 半透明圓用 `::before/::after` 溢出裁切。內容：標籤 14px 700 白 90% → 大數字 `--num-lg` 800 → 可選附註。只用在三個以內並列的數字（勝／敗／積分、三大項）；超過三個用白卡內清單。深色模式保留彩色面（底色不換）。

### 甜甜圈 WinRing
純 SVG 圓環，預設 56px，首頁下一場大卡 88px、小卡 40px；線寬 `max(5, size/8.8)`；軌道靛藍 tint、進度靛藍、圓端點；載入時 `stroke-dashoffset` 600ms ease-out 填入。中心數字 800（≥80px 用 `--num-md` 並顯示小字標籤）。只在賽前勝率與球隊頁勝率出現，不用 ECharts。

### 隊徽圓標 TeamBadge
正圓，四級：sm 32px、md 48px、lg 64px、xl 96px（賽事卡 md 放大到 56px）。有隊徽（`static/logos/{group}-{team_id}.png`）時白底 + 1px `--line` 內描邊，圖片 82% `object-fit: contain`；無隊徽或載入失敗退回隊色填色 + 黑或白簡稱（≤3 字單行、4 字 2+2、更長在中英交界斷行）。`aria-hidden`，名稱由旁邊文字承載。

### 賽事卡 MatchCard（簽名元件）
第一列 meta：左「日期 星期 時間 · 場館」附註灰 14px，右階段標籤。主體三欄 `minmax(0,1fr) auto minmax(0,1fr)`：左主隊、右客隊各為圓標（56px；lg 64px）上、隊名 700 下、置中，勝方旁加黃色「勝」標籤，敗方整欄轉附註灰。中欄已完賽顯示「3 : 1」（數字 `--num-lg` 800，敗方數字附註灰，冒號 `--num-md` 靛藍）；未開打顯示「未開打」標籤 + 時間。卡底 1px `--line` 線之後列各局比分（領先方 800 `text`），黃金決勝局以標籤標示；未開打則顯示甜甜圈 + 「主隊 62% – 38% 客隊」。整卡是連結時 hover 升起。

### 表格（戰績、逐局比分、單場數據、進階數據）
白卡內，`border-collapse`，16px；表頭 14px 600 附註灰、無底色、底線 1px `--line`（戰績表表頭內距 8px，寬版次要欄左右內距 6px）；主列 48px 高、列間 1px `--line`（最後一列不畫；戰績表展開中那一列也不畫底線）；數字欄右對齊，戰績表主要數字維持正文字色（勝場 800、敗場與積分 600），寬版次要數字 14px 600 附註灰；戰績前三名名次是 24px 靛藍 tint 圓點 + 靛藍 700 數字（第 4 名起無底、700 正文字色）；展開列底 `--surface-2`（戰績表展開列底角 14px、內距 12px／16px／16px），用 `dl` 兩欄顯示（戰績表局數比分布與近五場跨兩欄，值用 `--num-md` 800）。可橫捲時只包一層 `overflow-x: auto` 的 div。PR 值是 6px 高藥丸形進度條（軌道 tint、填色靛藍、最寬 7rem）+ 數字。

### 名次圓點 RankDot
24px 正圓、置中、tabular 數字。前三名靛藍 tint 底 + 靛藍 700 數字（與戰績表前三名同一規則）；第 4 名起無底、附註灰 600 數字——名次是附註，數值才是結論。不另給獎牌色、不加 icon。

### 名次表 `.rank-table`
排行榜卡與單場前三名的表格共用 `app.css` 的 `.rank-table`，表頭、列、名次欄、數值欄、球員入口與姓名的規格同下方排行榜卡，另外定下那一段沒寫的三個值：數值欄 72px 寬、表頭不換行、姓名行高 1.4。元件裡只寫與它不同的部分：排行榜卡的數值欄表頭可換行（比率榜項目名最長六個字）；單場前三名的數值大一級（`--text-lg`），球員欄是列標題（`th scope="row"`，字重 400），姓名下方放球隊簡稱。歷史紀錄的表格（RecordBoard）還是自己的一份，尚未改用。

### 兩種檢視的表 `SplitTable`／`.split-table`
球隊頁「對各隊戰績」用 `SplitTable.svelte`：由上而下是分段切換（這一頁的賽季名稱／「歷年累計」，`role="group"`、`aria-pressed`，預設前者，≥64rem 寬度上限 20rem 靠左）、表格卡片、DataNote 說明句（歷年累計的起訖賽季與計入範圍，兩種檢視都在）。目前的檢視沒有列時卡片換成 EmptyState，切換與說明照舊。表格由呼叫端以 snippet 給；選了哪一個不寫進網址，呼叫端用 `{#key}` 包住，換頁面資料就回到預設。卡片內距手機 8px／4px、≥40rem 左右 12px。表格骨架在 `app.css` 的 `:where(.split-table)`：欄寬隨內容、首欄靠左其餘靠右、欄名只在「–」之後折行、數字 800 tabular 不折行。對手欄最多兩行。分段切換的樣式是 `app.css` 的全域 `.segments`，球隊頁與排行榜共用。

球員頁「對各隊數據」（`PlayerOpponentSplits.svelte`）也用 `SplitTable`，但傳 `plain`：切換、說明與空狀態照舊，表格卡片的外框由呼叫端自己給。每個對手顯示出賽場數與九項：總得分、攻擊得分、攻擊成功率、攔網得分、發球得分、發球得分率、接發球／防守／舉球到位率；定義只有一份（`playerOpponents.ts` 的 `opponentStats`）。每一項是主要數字（16px／800 正文色；總得分照逐場紀錄的得分格用 `--num-md`／800）加一行附註（14px／600 `--text-muted`）：得分類附「場均」，比率附「得分或到位／次數」。比率是空值時顯示「—」、沒有附註；次數不到 10 次的比率改用 `--text-muted` 並接視覺隱藏文字「（次數不到 10 次）」，場均不做淡色。

同一份資料輸出兩種結構，用容器查詢切換，同一時間只看得到一種。容器 ≥55rem 是一張卡片裡的 `.split-table`：一個對手一列、十一欄，欄名只在項目名稱之後折行（「接發球｜到位率」）。以下是每個對手一張 `.card` 的清單：隊名（`h3`）與「出賽 N 場」，下面三欄三列的 `dl`，不需要展開。還沒對過的球隊，卡片縮成一行：只有隊名連結與「還沒對過」（樣式同出賽場數：14px／600 `--text-muted`），不畫 `dl`、上下內距各 `--space-2`；寬版的表不縮，那一列出賽與九項照樣是「—」。隊名是對手球隊頁連結，只有隊名可點，高度至少 `--tap`。

### 展開式明細表 `ExpandTable`／`.expand-table`
單場數據表（BoxScoreTable）、球員頁逐場紀錄（PlayerGameLog）與戰績表（StandingsTable）共用 `ExpandTable.svelte` 與 `app.css` 的 `.expand-table`（加在 `<table>` 上，緊接在 `.rank-table` 之後）：窄版只顯示主要欄位，其餘欄（單場數據表與逐場紀錄是五項技術次數／到位；戰績表是勝率、局數比分布、勝敗局、得失分與近五場）收進每列的展開列，寬版全部顯示。戰績表的「延長局」欄、展開列的對應項目與表下小註由 `extendedSets` 開關一起控制，只有完整戰績頁打開，首頁前四名小表不開。`ExpandTable` 擁有展開狀態（可多列同時展開）、展開鈕與 `aria-controls`／`aria-expanded` 接線、`Icon` `chevron-down` 圖示（展開時旋轉 180 度）、展開列與由表頭資料算出的 `colspan`（不含 `wide` 的欄數 + 1），且展開內容一律渲染。各表擁有表頭資料（`ExpandColumn[]`）、主列儲存格與展開內容兩個 snippet、寬窄查詢與自己的外觀；呼叫端碰到骨架元素（`table`、`thead th`、`tr.main`、`tr.detail`、`td.toggle`、`button`）的樣式從自己的外層元素以 `:global(...)` 指過去。共用樣式在 `app.css` 以 `:where(.expand-table)` 提供：表格骨架、表頭與儲存格預設內距、表頭字級、數字欄與得分格（`td.points`）、寬欄顯示開關（`.wide`、`.toggle`、`.detail`）、展開鈕尺寸與置中、展開列底色與 `dl` 骨架，特異度為 0，元件樣式一定蓋得過。視覺隱藏文字 `.sr` 是全站共用的 `:where(.sr)`（特異度同樣是 0），不限這種表。前兩張表的五個寬欄定義與「到位／總數」組字只有一份（`boxScore.ts` 的 `detailCols`）：接發球欄名預設「接發球」，單場數據表覆寫成「接發」；分母為 0 時單場數據表顯示「0／0」、逐場紀錄顯示「—」。

何時算寬由元件決定：共用樣式只提供開關 `--wide-cols`（寬欄的 display）與 `--expander`（展開鈕與展開列的 display），元件在自己的查詢裡對 `table` 設 `--wide-cols: table-cell; --expander: none`。單場數據表用 `@media (min-width: 48rem)`；逐場紀錄用 `@container (min-width: 48rem)`，因為球員頁在 1024px 出現側欄，表格可用寬度比 900px 時還小，要看容器而不是視窗；戰績表用 `@container standings (min-width: 44rem)`，因為它同時出現在完整戰績頁與首頁 22rem 右欄，需依容器寬度切換。

### 排行榜卡 LeaderBoard
每個統計項目一張卡，h2（項目名）在卡外。白卡內距縮為 8px／12px（≥64rem 12px／16px）讓表格貼邊；表頭「名次／球員／<項目>」14px 600 附註灰、底線 1px `--line`。列 48px、列線 1px `--line`（最後一列不畫）：名次欄 40px 寬置中放 RankDot；球員欄為 32px 隊徽圓標（sm）+ 姓名 700 `text` 連到球員頁（hover 靛藍 + underline offset 0.2em，過長省略）+ 位置 14px 附註灰；數值欄右對齊 800 tabular。球員入口涵蓋隊徽、姓名與位置，至少 44px 高；連結名稱為姓名，讀屏描述補當季隊名、位置與稱號。比率榜數值沿用進階數據格式，數值下附 14px／600／附註灰的「分子／分母」；h2 下附同樣字級的匯出門檻文字。門檻為出賽局數 ≥5（無局數時出賽場數 ≥2）且該項分母 ≥10；同值依分母較大者優先。總得分榜的數值下附同樣字級的一行分項「攻 N 攔 N 發 N」：畫面上每項一個字，完整項目名（攻擊得分、攔網得分、發球得分）以視覺隱藏文字交給讀屏軟體，三項各留固定字寬讓上下列對齊；數值欄加寬到放得下這一行（三個字 + 七位數字 + 間距，約 145px），名次欄縮為 32px，卡片左右內距固定 12px（視窗 ≤22.5rem 時 8px）；姓名可折行、不省略；「得分王」標籤移到數值同一行。單榜空狀態保留標題、門檻與項目 chip，卡內使用 EmptyState。預設只列前 10 名，第 10 名並列時全部顯示；超過時卡底加一顆 44px 全寬展開鈕（上緣 1px `--line`、透明底、14px 700 靛藍，同區塊連結樣式，hover `accent-strong` + underline），文案「展開全部（N 人）」／「收合」，`aria-expanded` + `aria-controls` 指向表格；收合時把該卡捲回吸頂項目列下方（`scroll-margin-block-start: calc(var(--tap) + 2 * var(--space-2) + var(--space-4))`，即 44px 列高 + 16px 上下留白 + 16px 間距）。頁面層：h1 下一行 14px 附註灰「統計至 X 月 X 日 · 共 N 場」，其後本季四王與榜單類型分段。格線間距 24px，≥40rem 兩欄、≥90rem 三欄：側欄在 64rem 出現後內容欄變窄，64rem 到 90rem 維持兩欄。總得分榜在兩欄與三欄版面都佔兩欄，卡片才放得下一行分項，列高維持 48px。卡片內容寬（扣掉左右內距）不到 20rem 時，稱號與「補算達標」標籤從姓名那一行移到位置那一行、排在位置右邊，名次欄、球員欄內距與隊徽間距比照總得分榜縮小（32px、4px、4px），列高不變；判斷看卡片不看視窗（容器查詢），實際落在視窗 ≤377px 的手機、640–747px 與 1024–1099px 的兩欄，以及三欄。姓名因此完整顯示或至少有五個字寬（80px）。缺位置就省略位置；隊名與隊徽均依當季資料，由 TeamBadge 處理無圖退回；榜單提供隊名 label，隊徽圖片 alt 或退回圓標的 `role="img"`／`aria-label` 承載當季簡稱。整組無數據時只顯示 EmptyState「本季尚無單場數據」，不顯示四王、分段與 chip。

### 球隊頁賽事折疊
球隊頁的賽事區塊依舊到新排序，預設只顯示 4 張賽事卡，收起的場次不放進頁面；挑法為最近已完賽 2 場加接下來 2 場，一邊不足 2 場時由另一邊補滿（延賽與進行中皆算接下來），整季 4 場以下全部顯示且不出現按鈕。超過 4 場時於卡片列表下方加一顆全寬展開鈕，樣式與操作沿用排行榜展開鈕（44px 高、上緣 1px `--line`、透明底、14px 700 靛藍，hover 變 `accent-strong` 加底線，`aria-expanded` 與 `aria-controls` 指向賽事列表），文案為「展開全部（N 場）」與「收合」，N 為全季場數，未賽場的勝率說明仍排在按鈕下方。展開時在原位置上方插入較早的場次並補償捲動差值使原本看到的卡片不移位，新出現的卡片不播進場動畫；收合時將賽事標題捲回吸頂頂部列下方（`scroll-margin-block-start: calc(var(--shell-top) + var(--space-4))`）並留住按鈕焦點，留下的 4 張卡片不重播進場動畫。展開狀態記在目前這筆瀏覽紀錄的 state 中，點進單場頁再按上一頁回來時首繪即維持展開並還原捲動位置，重新整理或經站內連結切換到別支球隊與賽季時回到折疊。

### 本季四王 SeasonChampions
h2「本季四王」在卡外；卡內四列各至少 56px，高亮稱號使用榮耀標籤，中間為球員名 700 與當季球隊簡稱附註灰，右側數字 `--num-md`／800／tabular，項目名為 14px 附註灰。單一得主整列可點到球員頁；並列時共用一個稱號標籤，各姓名分別連到自己的球員頁。≥64rem 改為四欄，每欄內數值在姓名下方靠右，沿用細線分隔。僅此首屏卡片套一次性 `.rise`，reduced-motion 下停用。

### 排行榜分段與項目列
計數榜／比率榜分段沿用 SegmentNav 的軌道、文字與選中狀態，兩個等寬按鈕各至少 44px 高，`role="group"` 標示「榜單類型」，按鈕以 `aria-pressed` 表達選中。預設計數榜；切換只顯示該類卡片與 chip，卡片展開狀態回到收合。項目 chip 是真實頁內連結（`#b-<key>`），吸頂列用不透明 `--bg`，可橫向捲動；捲動與點選時以 `aria-current="location"` 標示目前項目。有效錨點進站或歷史返回會切換到所屬分段並捲至卡片。該季無出賽局數時省略每局攔網卡與 chip；單榜無人達門檻仍保留 chip。分段正下方是位置單選列（`role="group"`「位置」，全部／主攻／攔中／副攻／舉球／自由六顆 `.chip`，可換行，以 `aria-pressed` 表達選中，預設全部）：選了位置，計數榜、比率榜與量率散點只留該位置的球員，名次改為位置內名次（並列規則不變），門檻與本季四王不變；網址以 `?pos=<代碼>` 記住所選位置（不新增瀏覽紀錄），切換分段時保留，切換組別或賽季回到全部。計數榜不列數值 0 的球員。篩選後沒人的卡照常顯示，卡內 EmptyState 在計數榜寫「這個位置的球員這項都是 0」，比率榜寫「這個位置沒有球員達到門檻」，只計舉球的榜寫「這張榜只計舉球（S）」；項目 chip 數量不變。量率散點的中位數虛線不隨位置重算，篩位置時說明寫「全部位置的兩軸中位數」。分段、chip 與展開控制均使用原生按鈕／連結，可由鍵盤操作並保留可見焦點。

### 球員列 PlayerCard
56px 高一列：40px `--surface-2` 背號圓點（800，缺值顯示「—」）+ 姓名 700 + 位置附註灰（缺值省略，不編造）；元件本身不含連結，由 `PlayerLink` 整卡連到球員頁，hover／active 靛藍 tint 底、14px 圓角。

### 資料備註 DataNote
`role="note"`，警示黃 tint 底、ink 字、16px、14px 圓角、內距 12px／16px，無左邊條。

### 各週比賽場館 VenueWeeks
- **位置與版面**：排在首頁「下一場賽事」之後，桌機雙欄（≥64rem）在左欄最後（無最新比分或無下一場賽事時仍在左欄最後，不用 CSS `order` 調順序，由 `grid-template-areas` 落位）；該組該季沒有任何一場對得到場館表時整格不渲染。卡片上方為兩欄 `minmax(0, 1fr) 8.25rem`（132px，≥48rem 改 `12.5rem`／200px），左欄放週次清單與展開鈕，右欄放斜放立體的場館小地圖 `VenueMap` 貼齊卡片內容上緣並以 CSS 黏性定位跟捲（`align-self: start; position: sticky; inset-block-start: calc(var(--shell-top) + var(--space-4))`）；資訊區塊與文字清單在下方佔整格寬。
- **週次清單**：`role="group"`「比賽週清單」。第一列「整季」，接著是各比賽週原生按鈕（≥44px、`--surface-2` 底、hover `accent-tint`、選中 `accent-tint` 底加 `accent` 邊線、`aria-pressed`；選中列內的焦點週標籤改 `--surface` 底維持對比）。每列含第 N 週、焦點週標記（`tag-pending`「焦點週」，不寫「本週」）、比賽日日期、館的短名稱與縣市（對不到寫原始寫法、沒填寫「場館未定」，兩者皆不寫縣市）。預設列 3 週（以所選週置中，選「整季」時以焦點週置中，頭尾補滿）；≥4 週時週次清單下方提供全寬展開鈕（「全部 N 週」／「只看前後週」，沿用排行榜展開鈕樣式：44px 高、上緣 1px `--line`、透明底、14px 700 靛藍，hover `accent-strong` + 底線，`aria-expanded`，無內層捲動）。所選非焦點週且有焦點週時，區塊標題右側顯示「回到焦點週」按鈕（≥44px 高、14px 700 靛藍）。
- **場館小地圖 VenueMap**：`role="group"`「場館地圖」，比例依輪廓 `width / height` 填滿右欄並以 `overflow: clip` 與 `container-type: inline-size` 建立舞台。舞台內的 `.world` 先放大 1.7 倍再於 `transform` 以 `scale3d(zoom / 1.7)` 縮回，使拉近時線條不糊，並搭配 `perspective(682cqi)`、水平轉 `rotateZ(-10deg)` 與向後傾 `rotateX`（整座島 50°、選週拉近時 54°）做出斜放立體視角與鏡頭移動（`translate` 對準 `camera.x`/`camera.y`）。厚度由 12 層 `<svg>`（與頂面共用 `<defs>` 裡的 `<path>` 定義）以每層 `1.93cqi` 由下往上疊出，側面皆填 `var(--text-muted)`；頂面為本島輪廓（`--surface-2` 填色、`1.5px` `--text-muted` 描邊）與畫面上固定 0.75 px 的 `--line` 縣市界線（`calc(0.75px * var(--res) / var(--zoom))`、`vector-effect: non-scaling-stroke`，切換週次時 `stroke-width` 同步 800ms 過渡）。這一季用到的館依座標百分比定位成 `--tap`（44px）見方透明原生按鈕，並於自身 `transform` 反向轉正（`rotateZ(10deg) rotateX(-tilt)`）、乘回 `1.7 / zoom` 與透視補償倍率、朝鏡頭推出（一般 16px、所選 48px 使重疊處位於最上層）確保擺正後觸控範圍不小於 44px；拉近時圓心落在地圖範圍外的圓點設 `tabindex="-1"`，Tab 不會停在看不到的圓點上；它們仍然有名稱、點得到，也都能從下方清單選到；內含 `<span class="mark" aria-hidden="true">`：一般 `normal` 為 12px 空心圓（`--surface` 底、`2px solid --text`）、`dimmed` 為 8px `--text-muted` 實心圓、`selected` 為 12px `--accent` 實心圓加 `--surface` 間隔與 `--accent` 外圈；相近場館合併為 `cluster`（20px `--text` 實心圓、`--surface` 700 數字，`dimmed` 改 `--text-muted` 底），`aria-label` 為「N 個場館：…」或正式名稱。`:focus-visible` 於 `.mark` 外畫 2px `--accent` 外框。`dot.label` 不為空時於按鈕外以 `--text-sm` 700、`--surface` 底標示短名稱（同樣反向轉正、朝鏡頭推 52px，置於圓點下方並依畫面上水平位置 `sx` 橫移 `--shift` 使標籤不超出地圖左右邊界，`pointer-events: none`）。訪客切換週次或回到焦點週時，`.world.animate` 與圓點／館名套用 `800ms ease-in-out` 過渡；載入與校正焦點週不播，`prefers-reduced-motion: reduce` 下停用過渡且島照樣斜放。
- **資訊區塊**：`aria-live="polite"`（切換不移動焦點；上緣 1px `--line` 分隔），依序顯示：點合併圓點時列「這裡有 N 個場館，選一個：」與各館 `.chip` 按鈕（正式名稱加 `--text-muted` 縣市，無「清除選取」鈕；從合併清單選館後焦點移至「清除選取」按鈕，其餘路徑不移焦點）；從地圖或下方清單點選的單一場館（附「已選場館」列與「清除選取」鈕）；所選週次的場館（正式名稱、縣市、本季週數場數、套 `.chip` 的 Google 地圖座標連結「在地圖 App 開啟」另開分頁帶 `rel="noopener"`、各比賽週原生 `<details>` 預設展開所選週並標 `tag-pending`「所選週」，展開看賽事連到單場頁）；對不到或沒填的週次（原始寫法或「場館未定」加警示色 `warn-tint`／`warn-ink` 提示「地圖上還沒有這個場館」，無地圖連結，原生 `<details>` 預設展開該週賽事連到單場頁）；或「整季」提示文字（「點選上方任一比賽週或地圖上的圓點，或展開下方場館與賽事清單，查看各館賽事與地圖連結。」）。切換週次或點「回到焦點週」會清掉單一場館與合併圓點選取。
- **文字清單**：最下方原生 `<details>`「場館與賽事清單（N 館）」，沒有 JavaScript 也看得到；每個館提供套 `.chip` 的點選按鈕（`aria-pressed`）、縣市、地圖連結（「在地圖 App 開啟」，另開分頁 `rel="noopener"`）與各週賽事連結，最後列未對到與「場館未定」賽事。

### 圖表 Chart（ECharts）
- **主題與掛載**：`web/src/lib/chart/theme.ts` 匯出 `chartTheme(mode)`，序列色同 `series-1..5`；背景透明；長條 `barMaxWidth 18`、頂端圓角 6；折線 `smooth 0.3`、線寬 2.5、圓點 6；軸線與刻度不畫、數值軸 splitLine 用 `line` 實線、類別軸不畫格線且標籤不抽稀（`interval: 0`，類別過多時由呼叫端縮減或改橫向長條）；軸標籤附註灰 12px、圖例圓點 14px、tooltip 白卡 12px 圓角／Pop 陰影／無邊線／16px 字，手機不縮小字級。`Chart.svelte` 在瀏覽器端延遲載入並註冊 `tvl-light`／`tvl-dark`，隨系統淺深模式重建主題、隨容器寬度 `ResizeObserver` resize；序列有隊伍語意時由呼叫端改用 `teamPalette().chart`。
- **設定合約（`spec.ts`）**：各圖設定一律經 `web/src/lib/chart/spec.ts` 的 `chartOption(spec)` 產生，`Chart.svelte` 與 `ChartFrame.svelte` 只收它回傳的 `ChartOption`（裸物件過不了 `npm run check`）。各圖只交代 `series`、兩軸、`legend`、`narrow`、`tooltip.lines`（呼叫規則見 `spec.ts` 檔頭）。
- **圖例與響應式 `media`**：圖例固定放底部；底部留白由圖表層依圖例折行高度（`legend.ts`）與橫軸是否有 `name` 自動計算，各圖不寫 `grid.bottom`。圖表層唯一的窄螢幕斷點是容器寬度 480px（`NARROW_MAX`，看容器不看視窗）；各圖只在 `narrow` 寫和寬圖不同的值，寬圖對應值須在主設定同路徑（`grid.left`／`right` 除外），缺少時 `chartOption` 直接丟錯。`media` 由圖表層依圖例行數切點與 481 切成互不重疊區段合成，各圖不得自己寫 `media`。
- **Tooltip 跳脫與測試接縫**：`tooltip.ts` 固定 `confine: true` 避免超出手機畫面，各圖只回純文字行（粗體用 `{ bold }` 標記），由圖表層逐行跳脫 HTML 後以 `<br/>` 串接；各圖不寫 HTML 也不自行跳脫。e2e 測試只驗容器（`[role="img"]`）存在與互動切換時 canvas 重繪，不驗圖內繪製細節。

### 動效
只有四種：hover／focus 的 160ms ease-out 過渡（背景、文字色、位移、陰影）；首屏卡片的一次性 `.rise` 進場（`opacity 0 → 1`、`translateY(8px) → 0`，240ms `cubic-bezier(0.2, 0.7, 0.2, 1)`，`animation-delay: calc(var(--i) * 40ms)`，`--i` 最多 6）；甜甜圈的 600ms 填入；場館地圖切換週次時的鏡頭移動：800ms ease-in-out，只在訪客自己切換週次時發生，頁面載入時不播；`prefers-reduced-motion: reduce` 下直接跳到定位，島照樣斜放。`prefers-reduced-motion: reduce` 下 `.rise` 停用、hover 不位移、所有 transition／animation 時長歸 0.01ms。

## Do's and Don'ts

### Do:
- **Do** 把區塊 h2 放在卡片外、上方，與卡片間距 12px；右側連結用 14px 700 靛藍。
- **Do** 用 `--surface-2` 面板或 1px `--line` 線做卡內分區；卡片不巢狀。
- **Do** 數字結論用 800 + tabular；敗方或次要數字改 `text-muted`。
- **Do** 改任何色值或設計 token 後跑 `npm run test:unit`（涵蓋 `tokens.test.ts` 的 4.5:1／1.5:1／3:1 與 JS 同步檢查、`color.test.ts` 與 `teamPalette.test.ts` 的全隊隊色對比）；兩套模式鍵名要一致。
- **Do** 新 icon 加進 `Icon.svelte`，遵守 24 viewBox、stroke 1.75、round cap／join、`currentColor`。
- **Do** 隊徽放 `static/logos/{group}-{team_id}.png`，交給 TeamBadge 退回；顏色區分處一定有簡稱文字。
- **Do** 可點的東西至少 44px 高（`--tap`），hover 升起只在 `(hover: hover)` 下做。
- **Do** 改動版面、字級或元件後跑 `npm run test:e2e`（`e2e/styleguide.e2e.ts` 會在手機視窗驗 `/styleguide/` 無橫向捲動、正文 ≥16px、展開收合可用、深色模式背景切換、隊色圓標不溢出與圖表容器存在），必要時在淺、深模式下實看 `/styleguide/`（隨站台公開部署；球隊為真實資料，比分、戰績、球員與圖表數字為示意資料，頁首已標明）。
- **Do** 文案依 `CONTEXT.md` 詞彙（戰績、賽事、組別、賽季、週登錄），全繁體中文、句式口語；缺值就顯示缺值（如「—」或省略），不插補、不編造。
- **Do** 保留 `:focus-visible` 的 2px `--accent` 外框（`outline-offset: 2px`），並確保所有展開收合與互動控制都能以鍵盤操作。

### Don't:
- **Don't** 把靛藍拿來當資料色或裝飾；資料色只從 `series-*` 拿，介面上只用前三條；顏色代表球隊時才用 `teamPalette().chart`。
- **Don't** 在卡片上加隊色或任何彩色左邊條。
- **Don't** 在 `app.css`、`chart/theme.ts`、`color.ts SURFACE` 以外寫死色值；元件一律 `var(--token)`。
- **Don't** 載網路字型、加 icon 套件、用 emoji 或 unicode 符號當 icon。
- **Don't** 讓正文或表格內容小於 16px；`--text-sm` 只給附註與標籤。
- **Don't** 用 ECharts 畫甜甜圈，用 `WinRing`；數據磚超過三個並列就改回白卡清單。
- **Don't** 改隊色；對比不足時用 `teamPalette()` 的衍生值處理文字與圖表色，不換色。
- **Don't** 為每個區塊加入場動畫；`.rise` 只給首屏卡片，最多六張。
