import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { TeamAdvanced, TeamMetric, TeamScoring } from '#lib/data/types.js';
import { seasons, seasonTeam, teams } from '#lib/site.js';
import TeamPage from './+page.svelte';
import type { PageProps } from './$types';

const season = seasons[0];
const team = teams.find((t) => t.group === 'men')!;
const st = seasonTeam(team, season.cup_id);

const context = new Map([
	['__request__', { page: { url: new URL('http://localhost/22/men/teams/1/') } }]
]);

function sectionOf(html: string, label: string): string {
	return html.match(new RegExp(`<section[^>]*aria-label="${label}"[^>]*>[\\s\\S]*?<\\/section>`))?.[0] ?? '';
}

function renderPage(over: Partial<PageProps['data']> = {}) {
	const props: PageProps = {
		params: { season: season.name, group: 'men', team: String(team.team_id) },
		data: {
			season,
			group: 'men',
			team,
			seasonTeam: st,
			formerNames: [],
			standing: undefined,
			matches: [],
			roster: undefined,
			comparison: undefined,
			teamNames: { [team.team_id]: st.short_name },
			...over
		}
	};
	return render(TeamPage, { props, context }).body.replace(/<!--[\s\S]*?-->/g, '');
}

describe('球隊頁稀有狀態', () => {
	it('只有賽季報名名單、沒有週登錄時顯示「賽季報名名單」、「尚無週登錄資料」與球員卡', () => {
		const html = renderPage({
			roster: {
				kind: 'season',
				week_label: null,
				week_start_date: null,
				players: [
					{ player_id: 1, name: '王小明', number: 5, position: 'OH' },
					{ player_id: 2, name: '陳大華', number: null, position: null }
				]
			}
		});

		for (const heading of ['戰績', '賽事', '賽季報名名單']) {
			expect(html).toMatch(new RegExp(`<h2[^>]*>${heading}<\\/h2>`));
		}
		expect(html).not.toMatch(/<h2[^>]*>週登錄<\/h2>/);
		expect(html).toContain('尚無週登錄資料');

		const list = html.match(/<ul class="players[^"]*">([\s\S]*?)<\/ul>/)?.[1] ?? '';
		expect([...list.matchAll(/<li/g)]).toHaveLength(2);
		expect(list).toContain('王小明');
		expect(list).toContain('陳大華');
	});

	it('該季沒有單場數據時，四個進階圖都顯示空狀態且不畫圖', () => {
		const html = renderPage({ comparison: undefined });
		for (const title of ['得分來源組成', '每局與場均得分對照組內各隊', '球隊指標對照組內各隊', '球隊逐場趨勢']) {
			const section = sectionOf(html, title);
			expect(section).not.toBe('');
			expect(section).toContain('本季尚無單場數據');
			expect(section).not.toContain('role="img"');
			expect(section).not.toContain('以表格檢視');
		}
		const scoringSection = sectionOf(html, '每局與場均得分對照組內各隊');
		expect(scoringSection).not.toContain('<button');
		expect(scoringSection).not.toContain('<table');
	});
});

describe('球隊得分量區塊', () => {
	const metric = (value: number | null, rank: number | null): TeamMetric => ({
		numerator: 0,
		denominator: value === null ? 0 : 10,
		value,
		rank
	});

	const makeScoring = (perSet: number, perGame: number, rank: number): TeamScoring => ({
		points_per_set: metric(perSet, rank),
		attack_points_per_set: metric(14, rank),
		blocks_per_set: metric(2.5, rank),
		serve_points_per_set: metric(1.5, rank),
		opponent_error_points_per_set: metric(5.15, rank),
		points_per_game: metric(perGame, rank),
		attack_points_per_game: metric(48, rank),
		blocks_per_game: metric(9, rank),
		serve_points_per_game: metric(5, rank),
		opponent_error_points_per_game: metric(19.2, rank)
	});

	const makeTeam = (team_id: number, perSet: number, perGame: number, rank: number): TeamAdvanced => ({
		team_id,
		games: 5,
		points: { attack: 240, block: 45, serve: 25, opponent_error: 96, total: 406 },
		metrics: {
			attack_success_rate: metric(45, rank),
			serve_point_rate: metric(8, rank),
			receive_excellent_rate: metric(50, rank),
			dig_excellent_rate: metric(48, rank),
			set_excellent_rate: metric(40, rank),
			blocks_per_set: metric(2.5, rank)
		},
		scoring: makeScoring(perSet, perGame, rank),
		trend: []
	});

	it('位於得分來源組成下方與球隊指標對照組內各隊上方，預設每局並顯示結論與說明', () => {
		const self = makeTeam(team.team_id, 23.15, 81.2, 1);
		const other = makeTeam(team.team_id + 1, 20.5, 75.0, 2);
		const html = renderPage({
			comparison: { team: self, teams: [self, other] },
			teamNames: { [self.team_id]: st.short_name, [other.team_id]: '對手隊' }
		});

		const sourcesIdx = html.indexOf('aria-label="得分來源組成"');
		const scoringIdx = html.indexOf('aria-label="每局與場均得分對照組內各隊"');
		const metricsIdx = html.indexOf('aria-label="球隊指標對照組內各隊"');
		expect(sourcesIdx).toBeGreaterThan(-1);
		expect(scoringIdx).toBeGreaterThan(sourcesIdx);
		expect(metricsIdx).toBeGreaterThan(scoringIdx);

		const section = sectionOf(html, '每局與場均得分對照組內各隊');
		expect(section).toContain('aria-label="得分量基準"');
		expect(section).toMatch(/<button[^>]*aria-pressed="true"[^>]*>每局<\/button>/);
		expect(section).toMatch(/<button[^>]*aria-pressed="false"[^>]*>場均<\/button>/);
		expect(section).toContain('每局得分 23.15 分，組內第 1 / 2');
		expect(section).toContain('場均會受一場打幾局影響，跨隊比以每局為準');
	});
});
