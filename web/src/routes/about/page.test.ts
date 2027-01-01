import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import SiteFooter from '#lib/components/SiteFooter.svelte';
import { ANALYTICS_NOTICE, COPYRIGHT_NOTICE, TRADEMARK_NOTICE } from '#lib/legal.js';
import Page from './+page.svelte';

function stripTags(html: string): string {
	return html.replace(/<[^>]+>/g, '').replace(/[ \t\r\n]+/g, ' ').trim();
}

describe('/about/ 頁', () => {
	const context = new Map([['__request__', { page: { url: new URL('/about/', 'http://localhost') } }]]);
	const { head, body } = render(Page, { context });

	it('title 是「關於本站｜VStat 企排」', () => {
		expect(head).toContain('<title>關於本站｜VStat 企排</title>');
	});

	it('只有一個 h1「關於本站」', () => {
		expect([...body.matchAll(/<h1[^>]*>([^<]*)<\/h1>/g)].map((m) => m[1])).toEqual(['關於本站']);
	});

	it('8 個 h2 標題依序排列', () => {
		expect([...body.matchAll(/<h2[^>]*>([^<]*)<\/h2>/g)].map((m) => m[1])).toEqual([
			'資料來源',
			'數據有誤時',
			'賽前勝率',
			'引用與轉載',
			'商標',
			'給主辦單位、球隊與球員',
			'隱私',
			'聯絡'
		]);
	});

	it('每一段文案逐字相符', () => {
		const paragraphs = [...body.matchAll(/<p[^>]*>([\s\S]*?)<\/p>/g)].map((m) => stripTags(m[1]));
		expect(paragraphs).toHaveLength(22);
		expect(paragraphs.slice(0, -1)).toEqual([
			'VStat 企排是台灣企業排球聯賽（TVL）的球迷自製數據站，整理賽事比分、球隊與球員數據，並提供賽前勝率。',
			'比賽與球員數據整理自 TVL 企業排球聯賽官網與其技術統計系統。本站為球迷自製的非官方網站，與聯賽及各球隊無關。',
			'原始數據屬原主辦單位，本站只做整理與呈現。',
			'首頁地圖的台灣輪廓與縣市界線，是本站用下列政府開放資料裁切、簡化而成：',
			'內政部國土測繪中心 2025 直轄市、縣市界線(TWD97經緯度) 1140318',
			'此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，使用者於遵守本條款各項規定之前提下，得利用之。',
			'政府資料開放授權條款：https://data.gov.tw/license',
			'本站照官網數據呈現，不自行更改原始數據。官網有誤時本站會跟著錯，直到官網更正。',
			'本站自己抓取或計算的錯誤，歡迎到 GitHub 回報，會修正。',
			'賽前勝率是統計模型的估計，僅供參考，不構成投注建議。',
			'本站自製的內容（版面、圖表、排行榜、進階數據與賽前勝率）由本站保留權利。',
			'歡迎引用站上的圖表與數字：註明出處「VStat 企排」並附上連結即可，不必事先詢問。',
			'整站或大量搬運、商業使用，請先來信。',
			'程式碼以 MIT 授權公開於 GitHub。',
			'隊徽與球隊名稱之商標屬中華民國排球協會、企業排球聯賽及各球團所有，本站僅作賽事資訊識別之用。',
			'若對本站內容有疑慮，請來信 contact@vstat.tw，會盡快處理。',
			'本站用 Cloudflare Web Analytics 統計造訪次數、看了哪些頁、從哪個網站連進來與裝置種類。它不使用 cookie，不在你的裝置上存任何東西，也不做裝置識別。',
			'本站自己會在你的裝置上存三樣東西：你上次選的組別、通知相關的設定、離線時用的頁面與資料快取。本站不使用 cookie。清除瀏覽器裡本站的網站資料，這些就會刪掉。',
			'開啟通知時，本站會另外存下這台裝置的推播位址與你選的通知種類，細節寫在通知頁。',
			'回報錯誤或許願：GitHub Issues',
			'其他事項：contact@vstat.tw'
		]);
		expect(paragraphs.at(-1)).toMatch(/^© 2026(–\d{4})? VStat 企排　最後修訂 2027-01-01$/);
	});

	it('四類連結皆存在，外部連結帶 target="_blank" 與 noopener', () => {
		const mailtoMatches =
			body.match(/<a[^>]*href="mailto:contact@vstat\.tw"[^>]*>contact@vstat\.tw<\/a>/g) ?? [];
		expect(mailtoMatches).toHaveLength(2);

		expect(body).toMatch(/<a[^>]*href="https:\/\/github\.com\/oldyi317\/TVL-Analysis"[^>]*>GitHub<\/a>/);
		expect(body).toMatch(/<a[^>]*href="https:\/\/github\.com\/oldyi317\/TVL-Analysis\/issues"[^>]*>GitHub<\/a>/);
		expect(body).toMatch(/<a[^>]*href="https:\/\/github\.com\/oldyi317\/TVL-Analysis\/issues"[^>]*>GitHub Issues<\/a>/);
		expect(body).toMatch(/<a[^>]*href="\/notifications\/"[^>]*>通知頁<\/a>/);
		expect(body).toMatch(
			/<a[^>]*href="https:\/\/data\.gov\.tw\/license"[^>]*>https:\/\/data\.gov\.tw\/license<\/a>/
		);

		const external = body.match(/<a [^>]*href="https?:[^>]*>/g) ?? [];
		expect(external).toHaveLength(4);
		for (const tag of external) {
			expect(tag).toContain('target="_blank"');
			expect(tag).toMatch(/rel="[^"]*noopener[^"]*"/);
		}
	});

	it('與 SiteFooter 共用同一法律常數來源', () => {
		const footerHtml = render(SiteFooter).body;
		expect(footerHtml).toContain(COPYRIGHT_NOTICE);
		expect(body).toContain(COPYRIGHT_NOTICE);

		for (const notice of [TRADEMARK_NOTICE, ANALYTICS_NOTICE]) {
			expect(body).toContain(notice);
			expect(footerHtml).not.toContain(notice);
		}

		const footerParagraphs = [...footerHtml.matchAll(/<p[^>]*>([\s\S]*?)<\/p>/g)].map((m) => stripTags(m[1]));
		const footerCopyright = (footerParagraphs.at(-1) ?? '').split(' · ')[0];
		const aboutMeta = stripTags(body.match(/<p[^>]*class="[^"]*\bmeta\b[^"]*"[^>]*>([\s\S]*?)<\/p>/)![1]);
		expect(footerCopyright).toBe(COPYRIGHT_NOTICE);
		expect(footerCopyright).toBe(aboutMeta.split('　')[0]);
		expect(aboutMeta.startsWith(`${footerCopyright}　`)).toBe(true);
	});
});
