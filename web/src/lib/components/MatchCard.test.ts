import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { CardScore } from '#lib/currentScores.js';
import type { StyleMatch } from '#lib/match.js';
import { seasons, seasonTeam, teams } from '#lib/site.js';
import MatchCard from './MatchCard.svelte';

const cupId = seasons[0].cup_id;
const [homeRaw, awayRaw] = teams.filter((t) => t.group === 'men');
const home = seasonTeam(homeRaw, cupId);
const away = seasonTeam(awayRaw, cupId);

function stripComments(html: string) {
	return html.replace(/<!--[\s\S]*?-->/g, '');
}

function textOf(html: string) {
	return html
		.replace(/<[^>]+>/g, '')
		.replace(/\s+/g, ' ')
		.trim();
}

function unplayedMatch(overrides: Partial<StyleMatch> = {}): StyleMatch {
	return {
		game_id: 351,
		date: '2026-12-12',
		weekday: '六',
		start_time: '15:00',
		venue: '屏東縣立體育館',
		home,
		away,
		sets: [],
		golden_set: null,
		home_win_prob: 0.62,
		...overrides
	};
}

function scoreFixture(overrides: Partial<CardScore> = {}): CardScore {
	return {
		group: 'men',
		game_id: 351,
		status: 'ongoing',
		sets: [
			[25, 20],
			[20, 25],
			[14, 12]
		],
		home_sets_won: 1,
		away_sets_won: 1,
		golden_set: false,
		fetched_at: '2026-12-12T15:42:00+08:00',
		...overrides
	};
}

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
	return stripComments(render(MatchCard, { props: { match } }).body);
}

describe('MatchCard 黃金決勝局', () => {
	it('有黃金決勝局時顯示「黃金決勝局 x-y」', () => {
		const html = renderCard([15, 12]);
		expect(html).toContain('class="golden');
		expect(textOf(html)).toContain('黃金決勝局 15-12');
	});

	it('沒有黃金決勝局時不顯示黃金決勝局標示', () => {
		const html = renderCard(null);
		expect(html).not.toContain('黃金決勝局');
		expect(html).not.toContain('class="golden');
	});
});

describe('MatchCard 即時比分', () => {
	it('沒傳即時比分時與未開打原樣相同，不顯示進行中或更新時間', () => {
		const withoutProp = stripComments(render(MatchCard, { props: { match: unplayedMatch() } }).body);
		const withUndefined = stripComments(
			render(MatchCard, { props: { match: unplayedMatch(), currentScore: undefined } }).body
		);
		expect(withoutProp).toBe(withUndefined);
		expect(withoutProp).toContain('未開打');
		expect(withoutProp).toContain('賽前勝率');
		expect(withoutProp).not.toContain('進行中');
		expect(withoutProp).not.toContain('比分取自官網');
	});

	it('進行中顯示標籤、目前局數、勝局數、各局比分與更新時間，不顯示賽前勝率與讀屏自動播報', () => {
		const html = stripComments(
			render(MatchCard, { props: { match: unplayedMatch(), currentScore: scoreFixture() } }).body
		);
		const text = textOf(html);
		expect(html).toContain('tag-pending');
		expect(text).toContain('進行中');
		expect(text).toContain('第 3 局');
		expect(text).toContain('1 : 1');
		expect(text).toContain('25-20');
		expect(text).toContain('20-25');
		expect(text).toContain('14-12');
		expect(text).toContain('比分取自官網，15:42 更新');
		expect(text).not.toContain('未開打');
		expect(html).not.toContain('aria-label="賽前勝率"');
		expect(html).not.toContain('role="group"');
		expect(html).not.toContain('aria-live');
		expect(html).not.toContain('role="status"');
		expect(html).not.toContain('role="alert"');
	});

	it('進行中為黃金決勝局時顯示「黃金決勝局」', () => {
		const html = stripComments(
			render(MatchCard, {
				props: {
					match: unplayedMatch(),
					currentScore: scoreFixture({ sets: [[10, 8]], home_sets_won: 0, away_sets_won: 0, golden_set: true })
				}
			}).body
		);
		const text = textOf(html);
		expect(text).toContain('進行中');
		expect(text).toContain('黃金決勝局');
		expect(text).toContain('10-8');
	});

	it('打完且為黃金決勝局時顯示黃金決勝局標籤、比分、勝方與更新時間', () => {
		const html = stripComments(
			render(MatchCard, {
				props: {
					match: unplayedMatch(),
					currentScore: scoreFixture({
						status: 'finished',
						sets: [[15, 12]],
						home_sets_won: 1,
						away_sets_won: 0,
						golden_set: true,
						fetched_at: '2026-12-12T17:20:00+08:00'
					})
				}
			}).body
		);
		const text = textOf(html);
		expect(html).toContain('tag-win');
		expect(html).toContain('class="golden');
		expect(text).toContain('勝');
		expect(text).toContain('1 : 0');
		expect(text).toContain('黃金決勝局 15-12');
		expect(text).toContain('比分取自官網，17:20 更新');
	});

	it('打完但站上尚無賽果時顯示勝方標示、勝局數、各局比分與更新時間', () => {
		const html = stripComments(
			render(MatchCard, {
				props: {
					match: unplayedMatch(),
					currentScore: scoreFixture({
						status: 'finished',
						sets: [
							[25, 20],
							[25, 18],
							[25, 22]
						],
						home_sets_won: 3,
						away_sets_won: 0,
						fetched_at: '2026-12-12T16:45:00+08:00'
					})
				}
			}).body
		);
		const text = textOf(html);
		expect(html).toContain('tag-win');
		expect(text).toContain('勝');
		expect(text).toContain('3 : 0');
		expect(text).toContain('25-20');
		expect(text).toContain('比分取自官網，16:45 更新');
		expect(text).not.toContain('進行中');
		expect(html).not.toContain('aria-label="賽前勝率"');
		expect(html).not.toContain('role="group"');
	});

	it('站上已有賽果時傳入即時比分仍然忽略', () => {
		const playedMatch = unplayedMatch({
			sets: [
				[25, 18],
				[25, 20],
				[25, 21]
			]
		});
		const html = stripComments(render(MatchCard, { props: { match: playedMatch, currentScore: scoreFixture() } }).body);
		const text = textOf(html);
		expect(text).toContain('3 : 0');
		expect(text).not.toContain('進行中');
		expect(text).not.toContain('比分取自官網');
	});

	it('showSets={false} 時進行中與打完但站上無賽果仍顯示各局比分，站上有賽果後隱藏', () => {
		const ongoingHtml = stripComments(
			render(MatchCard, {
				props: { match: unplayedMatch(), showSets: false, currentScore: scoreFixture() }
			}).body
		);
		expect(textOf(ongoingHtml)).toContain('14-12');

		const finishedHtml = stripComments(
			render(MatchCard, {
				props: {
					match: unplayedMatch(),
					showSets: false,
					currentScore: scoreFixture({
						status: 'finished',
						home_sets_won: 3,
						away_sets_won: 0,
						sets: [
							[25, 20],
							[25, 18],
							[25, 22]
						]
					})
				}
			}).body
		);
		expect(textOf(finishedHtml)).toContain('25-20');

		const playedHtml = stripComments(
			render(MatchCard, {
				props: {
					match: unplayedMatch({
						sets: [
							[25, 20],
							[25, 18],
							[25, 22]
						]
					}),
					showSets: false,
					currentScore: scoreFixture()
				}
			}).body
		);
		expect(textOf(playedHtml)).not.toContain('25-20');
	});

	it('進行中且 stale 為 true 時顯示灰色時間標籤與沒有新比分提示，不顯示進行中與賽前勝率', () => {
		const html = stripComments(
			render(MatchCard, {
				props: { match: unplayedMatch(), currentScore: scoreFixture({ stale: true }) }
			}).body
		);
		const text = textOf(html);
		expect(html).toContain('<article');
		expect(html).toContain('class="sets');
		expect(text).toContain('1 : 1');
		expect(text).toContain('第 3 局');
		expect(text).toContain('25-20');
		expect(text).toContain('20-25');
		expect(text).toContain('14-12');
		expect(html).toContain('<span class="tag">15:42 的比分</span>');
		expect(text).toContain('比分取自官網，15:42 之後沒有新的比分');
		expect(html).not.toContain('tag-pending');
		expect(text).not.toContain('進行中');
		expect(text).not.toContain('更新');
		expect(html).not.toContain('aria-label="賽前勝率"');
		expect(html).not.toContain('role="group"');
		expect(html).not.toContain('aria-live');
		expect(html).not.toContain('role="status"');
		expect(html).not.toContain('role="alert"');
	});

	it('打完且 stale 為 true 時與不帶 stale 的畫面相同', () => {
		const finished = scoreFixture({
			status: 'finished',
			sets: [
				[25, 20],
				[25, 18],
				[25, 22]
			],
			home_sets_won: 3,
			away_sets_won: 0,
			fetched_at: '2026-12-12T16:45:00+08:00'
		});
		const withoutStale = stripComments(
			render(MatchCard, { props: { match: unplayedMatch(), currentScore: finished } }).body
		);
		const withStale = stripComments(
			render(MatchCard, {
				props: { match: unplayedMatch(), currentScore: { ...finished, stale: true } }
			}).body
		);
		expect(withStale).toBe(withoutStale);
		const text = textOf(withStale);
		expect(withStale).toContain('tag-win');
		expect(text).toContain('勝');
		expect(text).toContain('比分取自官網，16:45 更新');
		expect(text).not.toContain('之後沒有新的比分');
	});

	it('showSets={false} 時停住的卡片仍顯示各局比分', () => {
		const html = stripComments(
			render(MatchCard, {
				props: { match: unplayedMatch(), showSets: false, currentScore: scoreFixture({ stale: true }) }
			}).body
		);
		const text = textOf(html);
		expect(text).toContain('25-20');
		expect(text).toContain('14-12');
	});
});
