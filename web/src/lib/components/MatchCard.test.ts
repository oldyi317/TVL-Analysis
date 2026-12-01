import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { StyleMatch } from '#lib/match.js';
import { seasons, seasonTeam, teams } from '#lib/site.js';
import MatchCard from './MatchCard.svelte';

const cupId = seasons[0].cup_id;
const [homeRaw, awayRaw] = teams.filter((t) => t.group === 'men');
const home = seasonTeam(homeRaw, cupId);
const away = seasonTeam(awayRaw, cupId);

function renderCard(golden_set: StyleMatch['golden_set']) {
	const match: StyleMatch = {
		date: '2026-03-22',
		weekday: '日',
		start_time: '15:00',
		venue: '臺北市立大學天母校區體育館',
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
	};
	return render(MatchCard, { props: { match } }).body.replace(/<!--[\s\S]*?-->/g, '');
}

describe('MatchCard 黃金決勝局', () => {
	it('有黃金決勝局時顯示「黃金決勝局 x-y」', () => {
		const html = renderCard([15, 12]);
		expect(html).toContain('class="golden');
		const text = html.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ');
		expect(text).toContain('黃金決勝局 15-12');
	});

	it('沒有黃金決勝局時不顯示黃金決勝局標示', () => {
		const html = renderCard(null);
		expect(html).not.toContain('黃金決勝局');
		expect(html).not.toContain('class="golden');
	});
});
