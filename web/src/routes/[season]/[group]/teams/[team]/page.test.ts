import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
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

	it('該季沒有單場數據時，三個進階圖都顯示空狀態且不畫圖', () => {
		const html = renderPage({ comparison: undefined });
		for (const title of ['得分來源組成', '球隊指標對照組內各隊', '球隊逐場趨勢']) {
			const section = sectionOf(html, title);
			expect(section).not.toBe('');
			expect(section).toContain('本季尚無單場數據');
			expect(section).not.toContain('role="img"');
			expect(section).not.toContain('以表格檢視');
		}
	});
});
