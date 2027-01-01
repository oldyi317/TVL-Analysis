<script lang="ts">
	import SiteHead from '#lib/components/SiteHead.svelte';
	import {
		ABOUT_TITLE,
		ANALYTICS_NOTICE,
		CONTACT_EMAIL,
		COPYRIGHT_NOTICE,
		GITHUB_URL,
		ISSUES_URL,
		TRADEMARK_NOTICE
	} from '#lib/legal.js';
	import { notificationsLink } from '#lib/links.js';
</script>

<SiteHead title="{ABOUT_TITLE}｜VStat 企排" />

<article class="about">
	<h1>{ABOUT_TITLE}</h1>
	<p>VStat 企排是台灣企業排球聯賽（TVL）的球迷自製數據站，整理賽事比分、球隊與球員數據，並提供賽前勝率。</p>

	<section>
		<h2>資料來源</h2>
		<p>比賽與球員數據整理自 TVL 企業排球聯賽官網與其技術統計系統。本站為球迷自製的非官方網站，與聯賽及各球隊無關。</p>
		<p>原始數據屬原主辦單位，本站只做整理與呈現。</p>
		<p>首頁地圖的台灣輪廓與縣市界線，是本站用下列政府開放資料裁切、簡化而成：</p>
		<p>內政部國土測繪中心 2025 直轄市、縣市界線(TWD97經緯度) 1140318</p>
		<p>
			此開放資料依政府資料開放授權條款 (Open Government Data License)
			進行公眾釋出，使用者於遵守本條款各項規定之前提下，得利用之。
		</p>
		<p>
			政府資料開放授權條款：<a href="https://data.gov.tw/license" target="_blank" rel="noopener">
				https://data.gov.tw/license
			</a>
		</p>
	</section>

	<section>
		<h2>數據有誤時</h2>
		<p>本站照官網數據呈現，不自行更改原始數據。官網有誤時本站會跟著錯，直到官網更正。</p>
		<p>
			本站自己抓取或計算的錯誤，歡迎到 <a href={ISSUES_URL} target="_blank" rel="noopener">GitHub</a> 回報，會修正。
		</p>
	</section>

	<section>
		<h2>賽前勝率</h2>
		<p>賽前勝率是統計模型的估計，僅供參考，不構成投注建議。</p>
	</section>

	<section>
		<h2>引用與轉載</h2>
		<p>本站自製的內容（版面、圖表、排行榜、進階數據與賽前勝率）由本站保留權利。</p>
		<p>歡迎引用站上的圖表與數字：註明出處「VStat 企排」並附上連結即可，不必事先詢問。</p>
		<p>整站或大量搬運、商業使用，請先來信。</p>
		<p>程式碼以 MIT 授權公開於 <a href={GITHUB_URL} target="_blank" rel="noopener">GitHub</a>。</p>
	</section>

	<section>
		<h2>商標</h2>
		<p>{TRADEMARK_NOTICE}</p>
	</section>

	<section>
		<h2>給主辦單位、球隊與球員</h2>
		<p>若對本站內容有疑慮，請來信 <a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a>，會盡快處理。</p>
	</section>

	<section>
		<h2>隱私</h2>
		<p>{ANALYTICS_NOTICE}</p>
		<p>
			本站自己會在你的裝置上存三樣東西：你上次選的組別、通知相關的設定、離線時用的頁面與資料快取。本站不使用
			cookie。清除瀏覽器裡本站的網站資料，這些就會刪掉。
		</p>
		<p>
			開啟通知時，本站會另外存下這台裝置的推播位址與你選的通知種類，細節寫在<a href={notificationsLink}>通知頁</a>。
		</p>
	</section>

	<section>
		<h2>聯絡</h2>
		<p>回報錯誤或許願：<a href={ISSUES_URL} target="_blank" rel="noopener">GitHub Issues</a></p>
		<p>其他事項：<a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a></p>
	</section>

	<p class="meta">{COPYRIGHT_NOTICE}　最後修訂 2027-01-01</p>
</article>

<style>
	.about {
		max-inline-size: var(--measure);
	}

	h1 {
		margin-block: var(--space-2) var(--space-4);
	}

	section {
		margin-block-start: var(--space-5);
	}

	h2 {
		margin-block: 0 var(--space-2);
	}

	p {
		margin-block: 0 var(--space-3);
	}

	section p:last-child {
		margin-block-end: 0;
	}

	a {
		color: var(--accent);
		text-decoration: underline;
	}

	a:hover {
		color: var(--accent-strong);
	}

	.meta {
		margin-block: var(--space-6) 0;
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	/* 窄螢幕的頂部列已經顯示頁名：h1 只留給輔助科技 */
	@media (max-width: 63.999rem) {
		h1 {
			position: absolute;
			inline-size: 1px;
			block-size: 1px;
			overflow: hidden;
			clip-path: inset(50%);
			white-space: nowrap;
		}
	}
</style>
