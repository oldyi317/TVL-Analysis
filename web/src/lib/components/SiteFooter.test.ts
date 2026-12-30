import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import siteJson from '#lib/data/site.json';
import { formatTaipeiMinute } from '#lib/datetime.js';
import SiteFooter from './SiteFooter.svelte';

function stripTags(html: string): string {
	return html.replace(/<[^>]+>/g, '').replace(/[ \t\r\n]+/g, ' ').trim();
}

describe('SiteFooter', () => {
	const html = render(SiteFooter).body;
	const paragraphs = [...html.matchAll(/<p[^>]*>([\s\S]*?)<\/p>/g)].map((m) => m[1]);

	it('頁尾只有 3 個 <p>', () => {
		expect(paragraphs).toHaveLength(3);
	});

	it('第一行是資料更新時間（台北時間到分）接版本號，純文字不做連結（測試不是建置，版本是 dev）', () => {
		const first = paragraphs[0] ?? '';
		expect(stripTags(first)).toBe(
			`資料更新時間 ${formatTaipeiMinute(siteJson.generated_at)} · 版本 dev`
		);
		expect(first).not.toContain('<a');
	});

	it('第二行為精簡非官方與資料來源聲明', () => {
		expect(stripTags(paragraphs[1] ?? '')).toBe(
			'球迷自製非官方網站，數據整理自 TVL 官網，與聯賽及各球隊無關。'
		);
	});

	it('第三行包含版權聲明及依序排列的四個連結，外部兩個開新分頁並帶 noopener', () => {
		const third = paragraphs[2] ?? '';
		expect(stripTags(third)).toMatch(/^© 2026(–\d{4})? VStat 企排/);

		const links = [...third.matchAll(/<a [^>]*href="([^"]*)"[^>]*>([^<]*)<\/a>/g)];
		expect(links.map((m) => [m[2], m[1]])).toEqual([
			['關於本站', '/about/'],
			['通知', '/notifications/'],
			['TVL 官網', 'https://tvl.ctvba.org.tw/'],
			['回報錯誤或許願', 'https://github.com/oldyi317/TVL-Analysis/issues']
		]);

		const external = third.match(/<a [^>]*href="https?:[^>]*>/g) ?? [];
		expect(external).toHaveLength(2);
		for (const tag of external) {
			expect(tag).toContain('target="_blank"');
			expect(tag).toMatch(/rel="[^"]*noopener[^"]*"/);
		}
	});

	it('不再包含商標整段與 Cloudflare Web Analytics', () => {
		expect(html).not.toContain('中華民國排球協會');
		expect(html).not.toContain('Cloudflare Web Analytics');
	});
});
