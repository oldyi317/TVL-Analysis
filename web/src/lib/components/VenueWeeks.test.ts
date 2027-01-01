import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { VenueEntry } from '#lib/data/types.js';
import outline from '#lib/taiwanOutline.json';
import type { VenueWeekMatch } from '#lib/venueWeeks.js';
import VenueWeeks from './VenueWeeks.svelte';

const TAIPEI: VenueEntry = {
	name: '臺北體育館',
	short_name: '台北館',
	county: '臺北市',
	lat: 25.0518,
	lon: 121.5512
};

const XINZHUANG: VenueEntry = {
	name: '新北市立新莊體育館',
	short_name: '新莊館',
	county: '新北市',
	lat: 25.0413,
	lon: 121.4487
};

const KAOHSIUNG: VenueEntry = {
	name: '高雄市鳳山體育館',
	short_name: '鳳山館',
	county: '高雄市',
	lat: 22.6219,
	lon: 120.3547
};

const VENUES: readonly VenueEntry[] = [TAIPEI, XINZHUANG, KAOHSIUNG];

function stripComments(html: string): string {
	return html.replace(/<!--[\s\S]*?-->/g, '');
}

function textOf(html: string): string {
	return html
		.replace(/<[^>]+>/g, ' ')
		.replace(/\s+/g, ' ')
		.trim();
}

function makeMatch(overrides: Partial<VenueWeekMatch> = {}): VenueWeekMatch {
	return {
		game_id: 1,
		date: '2026-01-10',
		weekday: '六',
		start_time: '15:00',
		venue: TAIPEI.name,
		stage: '例行賽',
		week: 1,
		home: { name: '屏東台電', short_name: '台電' },
		away: { name: '臺北鯨華', short_name: '鯨華' },
		sets: [],
		...overrides
	};
}

function numberedWeekButtons(html: string): string[] {
	return [...html.matchAll(/<button[^>]*class="[^"]*\bweek-row\b[^"]*"[^>]*>[\s\S]*?<\/button>/g)]
		.map((m) => m[0])
		.filter((btn) => !btn.includes('all-row'));
}

function dotButtons(html: string): string[] {
	return [...html.matchAll(/<button[^>]*class="[^"]*\bdot\b[^"]*"[^>]*>[\s\S]*?<\/button>/g)].map((m) => m[0]);
}

function sectionOf(html: string, className: string, nextRegex: RegExp): string {
	const startMatch = html.match(new RegExp(`<[^>]*class="[^"]*\\b${className}\\b[^"]*"[^>]*>`));
	if (!startMatch || startMatch.index === undefined) return '';
	const rest = html.slice(startMatch.index);
	const endMatch = rest.slice(startMatch[0].length).match(nextRegex);
	if (!endMatch || endMatch.index === undefined) return rest;
	return rest.slice(0, startMatch[0].length + endMatch.index);
}

describe('VenueWeeks SSR', () => {
	it('所選那一週的寫法對不到場館表時：該列寫原始寫法（無縣市）、資訊區塊提示無地圖資料且無地圖連結、仍有該週賽事連結', () => {
		const matches = [
			makeMatch({ game_id: 101, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 102, date: '2026-01-10', week: 2, venue: '暫借校區體育館' })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-08',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		const weekRows = numberedWeekButtons(html);
		expect(weekRows).toHaveLength(2);
		expect(weekRows[1]).toContain('aria-pressed="true"');
		expect(textOf(weekRows[1])).toContain('暫借校區體育館');
		expect(textOf(weekRows[1])).not.toContain('臺北市');
		expect(textOf(weekRows[1])).not.toContain('新北市');

		const detailHtml = sectionOf(html, 'detail-panel', /<details class="[^"]*\btext-list\b/);
		expect(textOf(detailHtml)).toContain('暫借校區體育館');
		expect(textOf(detailHtml)).toContain('地圖上還沒有這個場館');
		expect(detailHtml).not.toContain('google.com/maps');
		expect(detailHtml).toContain('/2025-26/men/matches/102/');
		expect(textOf(detailHtml)).toContain('1/10 15:00 台電 對 鯨華');
	});

	it.each([null, '場館未定'])(
		'所選那一週沒填場館（%s）時：該列寫「場館未定」、資訊區塊顯示「場館未定」與「地圖上還沒有這個場館」、無地圖連結',
		(rawVenue) => {
			const matches = [
				makeMatch({ game_id: 201, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
				makeMatch({ game_id: 202, date: '2026-01-10', week: 2, venue: rawVenue })
			];
			const html = stripComments(
				render(VenueWeeks, {
					props: {
						matches,
						venues: VENUES,
						today: '2026-01-08',
						season: '2025-26',
						group: 'women'
					}
				}).body
			);

			const weekRows = numberedWeekButtons(html);
			expect(weekRows[1]).toContain('aria-pressed="true"');
			expect(textOf(weekRows[1])).toContain('場館未定');

			const detailHtml = sectionOf(html, 'detail-panel', /<details class="[^"]*\btext-list\b/);
			expect(textOf(detailHtml)).toContain('場館未定');
			expect(textOf(detailHtml)).toContain('地圖上還沒有這個場館');
			expect(detailHtml).not.toContain('google.com/maps');
			expect(detailHtml).toContain('/2025-26/women/matches/202/');
		}
	);

	it('沒有任何一場對得到場館表時：整格不輸出任何 HTML', () => {
		const matches = [
			makeMatch({ game_id: 301, date: '2026-01-03', week: 1, venue: '未知場館甲' }),
			makeMatch({ game_id: 302, date: '2026-01-10', week: 2, venue: null })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-01',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);
		expect(html.trim()).toBe('');
	});

	it('整季只有一個館且不滿四週：正常輸出週次清單、沒有展開鈕、資訊區塊與文字清單皆有該館與地圖連結', () => {
		const matches = [
			makeMatch({ game_id: 401, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 402, date: '2026-01-10', week: 2, venue: TAIPEI.name }),
			makeMatch({ game_id: 403, date: '2026-01-17', week: 3, venue: TAIPEI.name })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-08',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		const weekRows = numberedWeekButtons(html);
		expect(weekRows).toHaveLength(3);
		expect(html).not.toContain('class="expand-btn');
		expect(html).not.toContain('只看前後週');

		const mapUrl = 'https://www.google.com/maps/search/?api=1&amp;query=25.0518,121.5512';
		const detailHtml = sectionOf(html, 'detail-panel', /<details class="[^"]*\btext-list\b/);
		expect(detailHtml).toContain(TAIPEI.name);
		expect(detailHtml).toContain(mapUrl);

		const textListHtml = sectionOf(html, 'text-list', /<\/section>/);
		expect(textListHtml).toContain(TAIPEI.name);
		expect(textListHtml).toContain(mapUrl);
		expect(textListHtml).toContain('場館與賽事清單（1 館）');
	});

	it('無 JS 的 SSR 輸出含週次清單、焦點週標記（無「本週」）、aria-pressed、aria-live="polite" 及完整場館與賽事清單', () => {
		const matches = [
			makeMatch({ game_id: 501, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 502, date: '2026-01-10', week: 2, venue: XINZHUANG.name }),
			makeMatch({ game_id: 503, date: '2026-01-17', week: 3, venue: '校外體育館' }),
			makeMatch({ game_id: 504, date: '2026-01-24', week: 4, venue: null })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-09',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		expect(html).toContain('各週比賽場館');
		expect(html).toContain('焦點週');
		expect(html).not.toContain('本週');
		expect(html).toContain('aria-pressed="true"');
		expect(html).toContain('aria-pressed="false"');
		expect(html).toContain('aria-live="polite"');
		expect(html).toContain('class="expand-btn');
		expect(textOf(html)).toContain('全部 4 週');

		const textListHtml = sectionOf(html, 'text-list', /<\/section>/);
		expect(textListHtml).toMatch(/^<details class="[^"]*\btext-list\b/);
		expect(textListHtml).toContain('場館與賽事清單（2 館）');
		expect(textListHtml).toContain(TAIPEI.name);
		expect(textListHtml).toContain(XINZHUANG.name);
		expect(textListHtml).toContain('校外體育館');
		expect(textListHtml).toContain('場館未定');
		expect(textListHtml).toContain('/2025-26/men/matches/501/');
		expect(textListHtml).toContain('/2025-26/men/matches/502/');
		expect(textListHtml).toContain('/2025-26/men/matches/503/');
		expect(textListHtml).toContain('/2025-26/men/matches/504/');
	});

	it('歷史賽季（今天晚於全部賽事）：預設選「整季」且沒有「回到焦點週」按鈕', () => {
		const matches = [
			makeMatch({
				game_id: 601,
				date: '2025-01-03',
				week: 1,
				venue: TAIPEI.name,
				sets: [
					[25, 20],
					[25, 18],
					[25, 22]
				]
			}),
			makeMatch({
				game_id: 602,
				date: '2025-01-10',
				week: 2,
				venue: XINZHUANG.name,
				sets: [
					[25, 20],
					[25, 18],
					[25, 22]
				]
			})
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-01',
					season: '2024-25',
					group: 'men'
				}
			}).body
		);

		const allRow = html.match(/<button[^>]*class="[^"]*\ball-row\b[^"]*"[^>]*>[\s\S]*?<\/button>/)?.[0] ?? '';
		expect(allRow).toContain('aria-pressed="true"');
		expect(textOf(allRow)).toBe('整季');
		expect(html).not.toContain('回到焦點週');
		expect(html).not.toContain('焦點週');
		expect(textOf(html)).toContain(
			'點選上方任一比賽週或地圖上的圓點，或展開下方場館與賽事清單，查看各館賽事與地圖連結。'
		);
	});

	it('小地圖選中焦點週時：輸出輪廓與界線路徑、該季各館圓點按鈕、焦點館為 selected 附短名稱且其餘 dimmed', () => {
		const matches = [
			makeMatch({ game_id: 701, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 702, date: '2026-01-10', week: 2, venue: KAOHSIUNG.name })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-10',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		const landUse = html.match(/<use[^>]*class="[^"]*\bland\b[^"]*"[^>]*>/)?.[0] ?? '';
		const landHref = landUse.match(/href="#([^"]+)"/)?.[1] ?? '';
		const landPath = landHref && html.match(new RegExp(`<path[^>]*id="${landHref}"[^>]*>`))?.[0];
		const bordersPath = html.match(/<path[^>]*class="[^"]*\bborders\b[^"]*"[^>]*>/)?.[0] ?? '';
		expect(landPath).toContain(`d="${outline.land}"`);
		expect(bordersPath).toContain(`d="${outline.borders}"`);

		const dots = dotButtons(html);
		expect(dots).toHaveLength(2);
		const taipeiDot = dots.find((d) => d.includes(`aria-label="${TAIPEI.name}"`));
		const kaohsiungDot = dots.find((d) => d.includes(`aria-label="${KAOHSIUNG.name}"`));
		expect(taipeiDot).toBeDefined();
		expect(kaohsiungDot).toBeDefined();
		expect(taipeiDot).toContain('data-state="dimmed"');
		expect(taipeiDot).toContain('tabindex="-1"');
		expect(taipeiDot).not.toMatch(/\binert\b/);
		expect(kaohsiungDot).toContain('data-state="selected"');
		expect(kaohsiungDot).not.toMatch(/\btabindex=/);
		expect(kaohsiungDot).not.toMatch(/\binert\b/);

		const labelMatch = html.match(/<span[^>]*class="[^"]*\bdot-label\b[^"]*"[^>]*>([\s\S]*?)<\/span>/);
		expect(labelMatch).not.toBeNull();
		expect(textOf(labelMatch![1])).toBe(KAOHSIUNG.short_name);
		const shiftMatch = labelMatch![0].match(/--shift:\s*([^;%]+)%/);
		expect(shiftMatch).not.toBeNull();
		expect(Number(shiftMatch![1])).toBeCloseTo(-50, 6);

		const worldMatch = html.match(/<div[^>]*class="[^"]*\bworld\b[^"]*"[^>]*>/);
		expect(worldMatch).not.toBeNull();
		expect(Number(worldMatch![0].match(/--cx:\s*([^;"]+)/)?.[1])).toBeCloseTo(0.1762331, 6);
		expect(Number(worldMatch![0].match(/--cy:\s*([^;"]+)/)?.[1])).toBeCloseTo(0.7812397, 6);
		expect(Number(worldMatch![0].match(/--zoom:\s*([^;"]+)/)?.[1])).toBeCloseTo(1.7, 6);
		expect(html.split(outline.land)).toHaveLength(2);
	});

	it('小地圖無焦點週（今天在最後一場之後）：圓點皆為 normal、沒有 selected 與 .dot-label', () => {
		const matches = [
			makeMatch({ game_id: 801, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 802, date: '2026-01-10', week: 2, venue: KAOHSIUNG.name })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-02-01',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		const dots = dotButtons(html);
		expect(dots).toHaveLength(2);
		for (const dot of dots) {
			expect(dot).toContain('data-state="normal"');
		}
		expect(html).not.toContain('data-state="selected"');
		expect(html).not.toContain('dot-label');

		const worldMatch = html.match(/<div[^>]*class="[^"]*\bworld\b[^"]*"[^>]*>/);
		expect(worldMatch).not.toBeNull();
		expect(Number(worldMatch![0].match(/--cx:\s*([^;"]+)/)?.[1])).toBeCloseTo(0.5, 6);
		expect(Number(worldMatch![0].match(/--cy:\s*([^;"]+)/)?.[1])).toBeCloseTo(0.5, 6);
		expect(Number(worldMatch![0].match(/--zoom:\s*([^;"]+)/)?.[1])).toBeCloseTo(1, 6);
	});

	it('小地圖所選週寫法對不到場館表時：沒有 selected，其餘的館皆為 dimmed', () => {
		const matches = [
			makeMatch({ game_id: 901, date: '2026-01-03', week: 1, venue: TAIPEI.name }),
			makeMatch({ game_id: 902, date: '2026-01-10', week: 2, venue: KAOHSIUNG.name }),
			makeMatch({ game_id: 903, date: '2026-01-17', week: 3, venue: '未知場館' })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: VENUES,
					today: '2026-01-17',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		const dots = dotButtons(html);
		expect(dots).toHaveLength(2);
		for (const dot of dots) {
			expect(dot).toContain('data-state="dimmed"');
		}
		expect(html).not.toContain('data-state="selected"');
		expect(html).not.toContain('dot-label');

		const worldMatch = html.match(/<div[^>]*class="[^"]*\bworld\b[^"]*"[^>]*>/);
		expect(worldMatch).not.toBeNull();
		expect(Number(worldMatch![0].match(/--cx:\s*([^;"]+)/)?.[1])).toBeCloseTo(0.5, 6);
		expect(Number(worldMatch![0].match(/--cy:\s*([^;"]+)/)?.[1])).toBeCloseTo(0.5, 6);
		expect(Number(worldMatch![0].match(/--zoom:\s*([^;"]+)/)?.[1])).toBeCloseTo(1, 6);
	});

	it('小地圖兩個座標很近的假場館：合成一顆且 aria-label 為「2 個場館：甲、乙」並顯示數字 2', () => {
		const closeVenues: VenueEntry[] = [
			{ name: '甲', short_name: '甲', county: '臺北市', lat: 25.05, lon: 121.55 },
			{ name: '乙', short_name: '乙', county: '臺北市', lat: 25.051, lon: 121.551 }
		];
		const matches = [
			makeMatch({ game_id: 1001, date: '2026-01-03', week: 1, venue: '甲' }),
			makeMatch({ game_id: 1002, date: '2026-01-10', week: 2, venue: '乙' })
		];
		const html = stripComments(
			render(VenueWeeks, {
				props: {
					matches,
					venues: closeVenues,
					today: '2026-02-01',
					season: '2025-26',
					group: 'men'
				}
			}).body
		);

		const dots = dotButtons(html);
		expect(dots).toHaveLength(1);
		expect(dots[0]).toContain('data-kind="cluster"');
		expect(dots[0]).toContain('aria-label="2 個場館：甲、乙"');
		expect(textOf(dots[0])).toBe('2');
	});
});
