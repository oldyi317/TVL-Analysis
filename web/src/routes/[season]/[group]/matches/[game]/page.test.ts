import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { BoxRow } from '#lib/boxScore.js';
import { seasons, seasonTeam, teams } from '#lib/site.js';
import MatchPage from './+page.svelte';
import type { PageProps } from './$types';

const season = seasons[0];
const [homeRaw, awayRaw] = teams.filter((t) => t.group === 'men');
const home = seasonTeam(homeRaw, season.cup_id);
const away = seasonTeam(awayRaw, season.cup_id);

const context = new Map([
	['__request__', { page: { url: new URL('http://localhost/22/men/matches/1/') } }]
]);

function boxRow(player_id: number, name: string): BoxRow {
	return {
		player_id,
		name,
		number: player_id,
		position: 'OH',
		total_points: 10,
		attack_points: 8,
		attack_total: 18,
		block_points: 1,
		serve_points: 1,
		serve_total: 8,
		receive_excellent: 4,
		receive_total: 8,
		dig_excellent: 3,
		dig_total: 6,
		set_excellent: 0,
		set_total: 0
	};
}

function sectionOf(html: string, label: string): string {
	return html.match(new RegExp(`<section[^>]*aria-label="${label}"[^>]*>[\\s\\S]*?<\\/section>`))?.[0] ?? '';
}

function renderPage(over: Partial<PageProps['data']> & { match: PageProps['data']['match'] }) {
	const props: PageProps = {
		params: { season: season.name, group: 'men', game: String(over.match.game_id) },
		form: null,
		data: {
			season,
			group: 'men',
			pregame: null,
			postgame: null,
			topPerformers: [],
			boxScore: null,
			...over
		}
	};
	return render(MatchPage, { props, context }).body.replace(/<!--[\s\S]*?-->/g, '');
}

const playedMatch = (golden_set: [number, number] | null): PageProps['data']['match'] => ({
	game_id: 1,
	date: '2026-03-22',
	weekday: '日',
	start_time: '15:00',
	venue: '臺北市立大學天母校區體育館',
	stage: '總決賽',
	week: 19,
	home,
	away,
	sets: [
		[25, 20],
		[20, 25],
		[25, 18],
		[22, 25],
		[15, 13]
	],
	golden_set
});

describe('黃金決勝局', () => {
	it('有黃金決勝局與其數據時，逐局表出現黃金決勝局列，並另成「黃金決勝局數據」標題與兩張表', () => {
		const html = renderPage({
			match: playedMatch([15, 12]),
			boxScore: {
				home: [boxRow(1, '主隊正賽')],
				away: [boxRow(2, '客隊正賽')],
				golden_set: {
					home: [boxRow(11, '主隊決勝局')],
					away: [boxRow(12, '客隊決勝局')]
				}
			}
		});

		expect(html).toMatch(
			/<tr class="golden[^"]*">\s*<th scope="row"[^>]*><span class="tag[^"]*">黃金決勝局<\/span><\/th>[\s\S]*?15[\s\S]*?12[\s\S]*?<\/tr>/
		);
		expect(html).toMatch(/<h2[^>]*>黃金決勝局數據<\/h2>/);
		const goldenTables = [...html.matchAll(/<table[^>]*aria-label="[^"]*黃金決勝局數據"/g)];
		expect(goldenTables).toHaveLength(2);
		expect(html).toContain(`aria-label="${home.short_name} 黃金決勝局數據"`);
		expect(html).toContain(`aria-label="${away.short_name} 黃金決勝局數據"`);
	});

	it('沒有黃金決勝局時，逐局表與單場數據都不出現黃金決勝局區塊', () => {
		const html = renderPage({
			match: playedMatch(null),
			boxScore: {
				home: [boxRow(1, '主隊正賽')],
				away: [boxRow(2, '客隊正賽')],
				golden_set: null
			}
		});

		expect(html).not.toContain('黃金決勝局');
		expect(html).not.toContain('黃金決勝局數據');
		expect(html).not.toContain('class="golden');
	});
});

describe('未開打賽事賽前對戰比較', () => {
	it('至少一隊本季沒有單場數據時顯示空狀態、不畫圖，並顯示交手戰績', () => {
		const unplayedMatch: PageProps['data']['match'] = {
			game_id: 2,
			date: '2026-04-01',
			weekday: '三',
			start_time: '18:00',
			venue: '臺北市立大學天母校區體育館',
			stage: '例行賽',
			week: 1,
			home,
			away,
			sets: [],
			golden_set: null
		};

		const noH2h = renderPage({
			match: unplayedMatch,
			pregame: { comparison: null, record: [0, 0] }
		});
		const pregameSection = sectionOf(noH2h, '兩隊球隊指標對照');
		expect(pregameSection).toContain('至少一隊本季尚無單場數據');
		expect(pregameSection).not.toContain('role="img"');
		expect(pregameSection).not.toContain('以表格檢視');
		expect(noH2h).toMatch(/<p class="record[^"]*">本季尚未交手<\/p>/);

		const withH2h = renderPage({
			match: unplayedMatch,
			pregame: { comparison: null, record: [2, 1] }
		});
		expect(withH2h).toMatch(/<p class="record[^"]*">本季交手 3 場：[^<]+ 2 勝，[^<]+ 1 勝<\/p>/);
	});
});
