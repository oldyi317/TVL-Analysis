import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import siteJson from '#lib/data/site.json';
import { formatTaipeiMinute } from '#lib/datetime.js';
import SiteFooter from './SiteFooter.svelte';

describe('SiteFooter', () => {
	const html = render(SiteFooter).body;

	it('顯示資料更新時間（台北時間到分）', () => {
		expect(html).toContain('資料更新時間');
		expect(html).toContain(formatTaipeiMinute(siteJson.generated_at));
	});

	it('資料來源段一字不改', () => {
		expect(html).toContain(
			'資料來源：TVL 企業排球聯賽官網與其技術統計系統。本站為球迷自製的非官方網站，數據僅供參考，與聯賽及各球隊無關。'
		);
	});

	it('新版商標與授權段含商標權利人說明與 GitHub 連結', () => {
		expect(html).toContain(
			'隊徽與球隊名稱之商標屬中華民國排球協會、企業排球聯賽及各球團所有，本站僅作賽事資訊識別之用。程式碼以 MIT 授權公開於'
		);
		expect(html).toMatch(/<a[^>]*href="https:\/\/github\.com\/oldyi317\/TVL-Analysis"[^>]*>GitHub<\/a>。/);
	});

	it('瀏覽統計段說明 Cloudflare Web Analytics 與無 cookie 做法', () => {
		expect(html).toContain(
			'本站用 Cloudflare Web Analytics 統計造訪次數、看了哪些頁、從哪個網站連進來與裝置種類。它不使用 cookie，不在你的裝置上存任何東西，也不做裝置識別。'
		);
	});

	it('有四個頁尾連結，外部三個開新分頁並帶 noopener，站內有通知與關於本站', () => {
		expect(html).toMatch(/<a[^>]*href="https:\/\/github\.com\/oldyi317\/TVL-Analysis\/issues"[^>]*>回報錯誤或許願<\/a>/);
		expect(html).toMatch(/<a[^>]*href="https:\/\/tvl\.ctvba\.org\.tw[^"]*"[^>]*>TVL 官網<\/a>/);
		expect(html).toMatch(/<a[^>]*href="\/notifications\/"[^>]*>通知<\/a>/);
		expect(html).toMatch(/<a[^>]*href="\/about\/"[^>]*>關於本站<\/a>/);

		const external = html.match(/<a [^>]*href="https?:[^>]*>/g) ?? [];
		expect(external).toHaveLength(3);
		for (const tag of external) {
			expect(tag).toContain('target="_blank"');
			expect(tag).toMatch(/rel="[^"]*noopener[^"]*"/);
		}
	});

	it('最後一行顯示版權聲明', () => {
		expect(html).toMatch(/<p[^>]*>© 2026(–\d{4})? VStat 企排<\/p>/);
	});
});
