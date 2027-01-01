import type { Page, Route } from '@playwright/test';
import { formatTaipeiHourMinute } from '../src/lib/datetime.js';
import { unplayedMatches, WIN_PROB_NOTE } from '../src/lib/match.js';
import { BASE, currentMatches, currentSeason, expect, setVisibility, skipIf, test } from './helpers.js';

const SCORE_ENDPOINT = 'https://score.vstat.tw/scores';
const CORS_HEADERS = { 'access-control-allow-origin': '*' };

type RawMatch = {
	game_id: number;
	date: string;
	start_time: string | null;
	home_team_id: number;
	away_team_id: number;
	sets: [number, number][];
};

const menMatches = currentMatches('men') as RawMatch[];
const orderedUnplayed = {
	men: unplayedMatches(menMatches),
	women: unplayedMatches(currentMatches('women') as RawMatch[])
};
const unplayedMen = orderedUnplayed.men.filter((m) => m.start_time !== null);
const homeFirst = orderedUnplayed.men[0] ?? null;

// 同組別同一天接連兩場未開打賽事（比分服務只回當天的賽事）
const homePair = (() => {
	for (const group of ['men', 'women'] as const) {
		const [first, second] = orderedUnplayed[group];
		if (first?.start_time && second?.start_time && first.date === second.date) {
			return { group, first, second, timeMs: atOffsetMs(second.date, second.start_time, 5) };
		}
	}
	return null;
})();

// 挑最早那場有開賽時間且同日沒有更早場次的未開打賽事，方便同時測開賽前與進行中
const target = (() => {
	if (unplayedMen.length === 0) return null;
	const byDate = new Map<string, RawMatch[]>();
	for (const m of menMatches) {
		const list = byDate.get(m.date) ?? [];
		list.push(m);
		byDate.set(m.date, list);
	}
	for (const m of unplayedMen) {
		const dayList = byDate.get(m.date) ?? [];
		const earliest = dayList.reduce((a, b) => ((a.start_time ?? '99:99') <= (b.start_time ?? '99:99') ? a : b));
		if (earliest.game_id === m.game_id) return m;
	}
	return unplayedMen[0];
})();

const nonMatchDate = (() => {
	const dates = new Set(menMatches.map((m) => m.date));
	for (let day = 1; day <= 31; day++) {
		const d = `2026-12-${String(day).padStart(2, '0')}`;
		if (!dates.has(d)) return d;
	}
	return '2026-08-01';
})();

function atOffsetMs(date: string, time: string, offsetMinutes: number): number {
	return Date.parse(`${date}T${time}:00+08:00`) + offsetMinutes * 60_000;
}

function taipeiIso(ms: number): string {
	return new Date(ms + 8 * 3600_000).toISOString().slice(0, 19) + '+08:00';
}

function makeScoreItem(
	gameId: number,
	status: 'ongoing' | 'finished',
	sets: [number, number][],
	homeWon: number,
	awayWon: number,
	fetchedMs: number,
	group: 'men' | 'women' = 'men',
	goldenSet = false
) {
	return {
		group,
		game_id: gameId,
		status,
		sets,
		home_sets_won: homeWon,
		away_sets_won: awayWon,
		golden_set: goldenSet,
		fetched_at: taipeiIso(fetchedMs)
	};
}

function makePayload(nowMs: number, nextReadSeconds: number | null, matches: ReturnType<typeof makeScoreItem>[]) {
	return {
		version: 1,
		generated_at: taipeiIso(nowMs),
		next_read_seconds: nextReadSeconds,
		matches
	};
}

function cardOnHome(page: Page, gameId: number) {
	return page.locator(`section.next a.card-link[href$="/matches/${gameId}/"]`);
}

function cardOnList(page: Page, gameId: number) {
	return page.locator(`a.card-link[href$="/matches/${gameId}/"]`);
}

function fulfillScores(route: Route, json: unknown, status = 200) {
	return status === 200
		? route.fulfill({ status, headers: CORS_HEADERS, json })
		: route.fulfill({ status, headers: CORS_HEADERS, body: 'error' });
}

type ScoreContext = { route: Route; count: number; match: RawMatch; t0: number };
type SetupOptions = {
	match?: RawMatch | null;
	url?: (m: RawMatch) => string;
	offsetMinutes?: number;
	offsetSeconds?: number;
	timeMs?: number;
	requireTarget?: boolean;
	// 要測連線探測本身的測試才設：探測真的打到 preview
	realProbe?: boolean;
	respond: (ctx: ScoreContext) => Promise<void>;
};

async function setupScorePage(page: Page, options: SetupOptions) {
	const picked = options.match === undefined ? target : options.match;
	if (options.requireTarget !== false) {
		skipIf(!picked || !picked.start_time, '季節', '現行賽季沒有帶開賽時間的未開打賽事');
	}
	const match = picked!;
	const t0 =
		options.timeMs ??
		atOffsetMs(match.date, match.start_time!, options.offsetMinutes ?? 10) + (options.offsetSeconds ?? 0) * 1000;
	const errors: string[] = [];
	page.on('pageerror', (err) => errors.push(err.message));
	let requestCount = 0;

	await page.clock.install({ time: t0 });
	// 探測的 5 秒上限走真實時間：機器忙時向 preview 要 version.json 會逾時，頁面變成離線就不讀比分（#443）
	if (!options.realProbe) {
		await page.route('**/_app/version.json', (route) => route.fulfill({ path: 'build/_app/version.json' }));
	}
	await page.route(SCORE_ENDPOINT, async (route) => {
		expect(route.request().method()).toBe('GET');
		requestCount++;
		await options.respond({ route, count: requestCount, match, t0 });
	});

	const url = options.url ? options.url(match) : `${BASE}/${currentSeason}/men/matches/`;
	await page.goto(url);
	return { match, t0, errors, count: () => requestCount };
}

test('比賽日打開賽事列表會讀一次並把卡片變成進行中，照回應秒數再讀換新比分', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		respond: ({ route, count: c, match: m, t0 }) => {
			const payload =
				c === 1
					? makePayload(t0, 20, [
							makeScoreItem(
								m.game_id,
								'ongoing',
								[
									[25, 20],
									[10, 8]
								],
								1,
								0,
								t0
							)
						])
					: makePayload(t0 + 20_000, 20, [
							makeScoreItem(
								m.game_id,
								'ongoing',
								[
									[25, 20],
									[21, 18]
								],
								1,
								0,
								t0 + 20_000
							)
						]);
			return fulfillScores(route, payload);
		}
	});
	await expect.poll(count).toBe(1);

	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('第 2 局');
	await expect(card).toContainText('10-8');
	await expect(card.getByRole('group', { name: '賽前勝率' })).toHaveCount(0);
	await expect(card.locator('[aria-live], [role="status"], [role="alert"]')).toHaveCount(0);

	await page.clock.fastForward(20_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('21-18');
	expect(errors).toEqual([]);
});

test('分頁切到背景後不再讀，切回來立刻讀', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		respond: ({ route, match: m, t0 }) =>
			fulfillScores(route, makePayload(t0, 15, [makeScoreItem(m.game_id, 'ongoing', [[12, 10]], 0, 0, t0)]))
	});
	await expect.poll(count).toBe(1);
	await expect(cardOnList(page, match.game_id)).toContainText('進行中');

	await setVisibility(page, 'hidden');
	await page.clock.fastForward(60_000);
	expect(count()).toBe(1);

	await setVisibility(page, 'visible');
	await expect.poll(count).toBe(2);
	expect(errors).toEqual([]);
});

test('離線時不讀，恢復連線後立刻再讀', async ({ page, context }) => {
	const { match, errors, count } = await setupScorePage(page, {
		realProbe: true,
		respond: ({ route, match: m, t0 }) =>
			fulfillScores(route, makePayload(t0, 15, [makeScoreItem(m.game_id, 'ongoing', [[15, 13]], 0, 0, t0)]))
	});
	await expect.poll(count).toBe(1);
	await expect(cardOnList(page, match.game_id)).toContainText('進行中');

	// 無對外網卡的沙箱裡 navigator.onLine 一開始就是 false，setOffline 不會自己送事件
	const wasOnline = await page.evaluate(() => navigator.onLine);
	await context.setOffline(true);
	if (!wasOnline) await page.evaluate(() => window.dispatchEvent(new Event('offline')));
	await expect(page.getByText(/^離線中/)).toBeVisible();

	await page.clock.fastForward(60_000);
	expect(count()).toBe(1);

	await context.setOffline(false);
	if (!wasOnline) await page.evaluate(() => window.dispatchEvent(new Event('online')));
	await expect.poll(count).toBe(2);
	expect(errors).toEqual([]);
});

test('開站時連線探測失敗、之後連得上：不靠任何事件，「離線中」自己收掉並重新讀比分（#443）', async ({ page }) => {
	let down = true;
	await page.route('**/_app/version.json', (route) => (down ? route.abort() : route.continue()));
	const { match, errors, count } = await setupScorePage(page, {
		realProbe: true,
		respond: ({ route, match: m, t0 }) =>
			fulfillScores(route, makePayload(t0, 15, [makeScoreItem(m.game_id, 'ongoing', [[15, 13]], 0, 0, t0)]))
	});
	await expect(page.getByText(/^離線中/)).toBeVisible();
	const before = count();

	down = false;
	// 機器慢時重試可能在放行前就失敗過、改排較長的間隔：一次推 60 秒，推到細條收掉為止
	await expect(async () => {
		await page.clock.fastForward(60_000);
		await expect(page.getByText(/^離線中/)).toHaveCount(0, { timeout: 1_000 });
	}).toPass({ timeout: 20_000 });
	await expect.poll(count).toBeGreaterThan(before);
	await expect(cardOnList(page, match.game_id)).toContainText('進行中');
	expect(errors).toEqual([]);
});

test('讀取失敗時卡片保留上一次的比分、畫面沒有錯誤訊息，60 秒後再試', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		respond: ({ route, count: c, match: m, t0 }) => {
			if (c === 1) {
				return fulfillScores(
					route,
					makePayload(t0, 15, [
						makeScoreItem(
							m.game_id,
							'ongoing',
							[
								[25, 22],
								[8, 6]
							],
							1,
							0,
							t0
						)
					])
				);
			}
			if (c === 2) return fulfillScores(route, null, 500);
			return fulfillScores(
				route,
				makePayload(t0 + 75_000, 15, [
					makeScoreItem(
						m.game_id,
						'ongoing',
						[
							[25, 22],
							[19, 17]
						],
						1,
						0,
						t0 + 75_000
					)
				])
			);
		}
	});
	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('8-6');

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('8-6');
	await expect(page.locator('main')).not.toContainText(/錯誤|失敗|500/);

	await page.clock.fastForward(59_000);
	expect(count()).toBe(2);
	await page.clock.fastForward(1_000);
	await expect.poll(count).toBe(3);
	await expect(card).toContainText('19-17');
	expect(errors).toEqual([]);
});

test('回應不合格式時當作失敗，卡片維持原樣且沒有錯誤', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		respond: ({ route }) => fulfillScores(route, { version: 99, bad: true })
	});
	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('未開打');
	await expect(card).not.toContainText('進行中');
	await expect(page.locator('main')).not.toContainText(/錯誤|失敗/);

	await page.clock.fastForward(60_000);
	await expect.poll(count).toBe(2);
	expect(errors).toEqual([]);
});

test('某一場從回應清單消失時保留上一次的比分', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		respond: ({ route, count: c, match: m, t0 }) => {
			const matches =
				c === 1
					? [
							makeScoreItem(
								m.game_id,
								'ongoing',
								[
									[25, 20],
									[11, 9]
								],
								1,
								0,
								t0
							)
						]
					: [];
			return fulfillScores(route, makePayload(t0 + (c - 1) * 15_000, 15, matches));
		}
	});
	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('11-9');

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('11-9');
	expect(errors).toEqual([]);
});

test('回應表示不用再讀之後就停', async ({ page }) => {
	const { errors, count } = await setupScorePage(page, {
		respond: ({ route, t0 }) => fulfillScores(route, makePayload(t0, null, []))
	});
	await expect.poll(count).toBe(1);

	await page.clock.fastForward(120_000);
	await setVisibility(page, 'hidden');
	await setVisibility(page, 'visible');
	expect(count()).toBe(1);
	expect(errors).toEqual([]);
});

test('沒有賽事正在打的日子完全不讀', async ({ page }) => {
	const { errors, count } = await setupScorePage(page, {
		requireTarget: false,
		timeMs: Date.parse(`${nonMatchDate}T15:00:00+08:00`),
		respond: ({ route, t0 }) => fulfillScores(route, makePayload(t0, 15, []))
	});
	await page.clock.fastForward(120_000);
	expect(count()).toBe(0);
	expect(errors).toEqual([]);
});

test('單場頁進行中時卡片顯示各局比分與更新時間、隱藏賽前勝率說明，賽前對戰比較維持原樣', async ({ page }) => {
	const { errors, count } = await setupScorePage(page, {
		url: (m) => `${BASE}/${currentSeason}/men/matches/${m.game_id}/`,
		respond: ({ route, match: m, t0 }) =>
			fulfillScores(
				route,
				makePayload(t0, 15, [
					makeScoreItem(
						m.game_id,
						'ongoing',
						[
							[25, 19],
							[16, 14]
						],
						1,
						0,
						t0
					)
				])
			)
	});
	await expect.poll(count).toBe(1);

	const card = page.locator('article.card');
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('25-19');
	await expect(card).toContainText('16-14');
	await expect(card).toContainText('比分取自官網');
	await expect(card.getByRole('group', { name: '賽前勝率' })).toHaveCount(0);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);
	await expect(page.getByRole('heading', { level: 2, name: '賽前對戰比較' })).toBeVisible();
	expect(errors).toEqual([]);
});

for (const kind of ['賽事列表', '單場頁'] as const) {
	test(`即時比分說打完、站上還沒有賽果時顯示最後比分與小字（${kind}）`, async ({ page }) => {
		const { match, errors } = await setupScorePage(page, {
			offsetMinutes: 90,
			url: (m) =>
				kind === '賽事列表'
					? `${BASE}/${currentSeason}/men/matches/`
					: `${BASE}/${currentSeason}/men/matches/${m.game_id}/`,
			respond: ({ route, match: m, t0 }) =>
				fulfillScores(
					route,
					makePayload(t0, null, [
						makeScoreItem(
							m.game_id,
							'finished',
							[
								[25, 20],
								[25, 18],
								[25, 21]
							],
							3,
							0,
							t0
						)
					])
				)
		});

		const card = kind === '賽事列表' ? cardOnList(page, match.game_id) : page.locator('article.card');
		await expect(card).toContainText('勝');
		await expect(card).toContainText('3 : 0');
		await expect(card).toContainText('25-20');
		await expect(card).toContainText('比分取自官網');
		await expect(card).not.toContainText('進行中');
		expect(errors).toEqual([]);
	});
}

test('球隊頁在比賽日不讀即時比分，卡片維持原樣', async ({ page }) => {
	const { errors, count } = await setupScorePage(page, {
		url: (m) => `${BASE}/${currentSeason}/men/teams/${m.home_team_id}/`,
		respond: ({ route, match: m, t0 }) =>
			fulfillScores(route, makePayload(t0, 15, [makeScoreItem(m.game_id, 'ongoing', [[10, 5]], 0, 0, t0)]))
	});
	await page.clock.fastForward(60_000);
	expect(count()).toBe(0);
	await expect(page.locator('main')).not.toContainText('進行中');
	await expect(page.locator('main')).not.toContainText('比分取自官網');
	expect(errors).toEqual([]);
});

test('首頁在比賽日顯示進行中標題與各局比分、收起賽前勝率說明，照回應秒數換新且與賽事列表一致', async ({ page }) => {
	const { match, t0, errors, count } = await setupScorePage(page, {
		match: homeFirst,
		url: () => `${BASE}/${currentSeason}/men/`,
		respond: ({ route, count: c, match: m, t0: start }) => {
			const payload =
				c === 1
					? makePayload(start, 20, [
							makeScoreItem(
								m.game_id,
								'ongoing',
								[
									[25, 20],
									[10, 8]
								],
								1,
								0,
								start
							)
						])
					: makePayload(start + 20_000, 20, [
							makeScoreItem(
								m.game_id,
								'ongoing',
								[
									[25, 20],
									[21, 18]
								],
								1,
								0,
								start + 20_000
							)
						]);
			return fulfillScores(route, payload);
		}
	});
	await expect.poll(count).toBe(1);

	await expect(page.getByRole('region', { name: '進行中' })).toBeVisible();
	await expect(page.getByRole('region', { name: '下一場' })).toHaveCount(0);
	await expect(page.getByRole('region', { name: '今日賽事' })).toHaveCount(0);

	const card = cardOnHome(page, match.game_id);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('第 2 局');
	await expect(card).toContainText('10-8');
	await expect(card).toContainText('比分取自官網');
	await expect(card.getByRole('group', { name: '賽前勝率' })).toHaveCount(0);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);

	await page.clock.fastForward(20_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('21-18');

	const homeCardText = ((await card.locator('article.card').textContent()) ?? '').replace(/\s+/g, ' ').trim();
	await page.clock.setFixedTime(t0 + 20_000);
	await page.goto(`${BASE}/${currentSeason}/men/matches/`);
	await expect.poll(count).toBe(3);
	const listCard = cardOnList(page, match.game_id).locator('article.card');
	await expect(listCard).toContainText('21-18');
	const listCardText = ((await listCard.textContent()) ?? '').replace(/\s+/g, ' ').trim();
	expect(homeCardText).toBe(listCardText);
	expect(errors).toEqual([]);
});

test('首頁標題隨卡片狀態在「下一場」、「進行中」、「今日賽事」切換，停住時仍隱藏賽前勝率說明', async ({ page }) => {
	const { match, t0, errors, count } = await setupScorePage(page, {
		match: homeFirst,
		offsetMinutes: 0,
		offsetSeconds: -30,
		url: () => `${BASE}/${currentSeason}/men/`,
		respond: ({ route, count: c, match: m, t0: base }) => {
			if (c === 1) {
				const start = base + 35_000;
				return fulfillScores(
					route,
					makePayload(start, 15, [
						makeScoreItem(
							m.game_id,
							'ongoing',
							[
								[25, 19],
								[16, 14]
							],
							1,
							0,
							start
						)
					])
				);
			}
			return fulfillScores(route, null, 500);
		}
	});
	const hhmm = formatTaipeiHourMinute(taipeiIso(t0 + 35_000));

	expect(count()).toBe(0);
	await expect(page.getByRole('region', { name: '下一場' })).toBeVisible();
	const card = cardOnHome(page, match.game_id);
	await expect(card).toContainText('未開打');
	await expect(card.getByRole('group', { name: '賽前勝率' })).toBeVisible();
	await expect(page.getByText(WIN_PROB_NOTE)).toBeVisible();

	await page.clock.fastForward(35_000);
	await expect.poll(count).toBe(1);
	await expect(page.getByRole('region', { name: '進行中' })).toBeVisible();
	await expect(page.getByRole('region', { name: '下一場' })).toHaveCount(0);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('16-14');
	await expect(card.getByRole('group', { name: '賽前勝率' })).toHaveCount(0);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);

	await page.clock.fastForward(240_000);
	await expect.poll(count).toBe(2);
	await expect(page.getByRole('region', { name: '進行中' })).toBeVisible();

	await page.clock.fastForward(60_000);
	await expect(page.getByRole('region', { name: '今日賽事' })).toBeVisible();
	await expect(page.getByRole('region', { name: '進行中' })).toHaveCount(0);
	await expect(page.getByRole('region', { name: '下一場' })).toHaveCount(0);
	await expect(card).toContainText(`${hhmm} 的比分`);
	await expect(card).toContainText(`比分取自官網，${hhmm} 之後沒有新的比分`);
	await expect(card.getByRole('group', { name: '賽前勝率' })).toHaveCount(0);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('首頁即時比分表示打完後換成同組別的下一場；全部打完時那一塊不顯示', async ({ page }) => {
	skipIf(
		orderedUnplayed.men.length < 2 || !orderedUnplayed.men[0]?.start_time,
		'季節',
		'現行賽季男子組未開打賽事不足兩場或首場無開賽時間'
	);
	const [first, second] = orderedUnplayed.men;
	const { errors, count } = await setupScorePage(page, {
		match: first,
		url: () => `${BASE}/${currentSeason}/men/`,
		respond: ({ route, count: c, t0 }) => {
			if (c === 1) {
				return fulfillScores(
					route,
					makePayload(t0, 15, [
						makeScoreItem(
							first.game_id,
							'ongoing',
							[
								[25, 20],
								[24, 22]
							],
							1,
							0,
							t0
						)
					])
				);
			}
			if (c === 2) {
				return fulfillScores(
					route,
					makePayload(t0 + 15_000, 15, [
						makeScoreItem(
							first.game_id,
							'finished',
							[
								[25, 20],
								[25, 22],
								[25, 19]
							],
							3,
							0,
							t0 + 15_000
						)
					])
				);
			}
			return fulfillScores(
				route,
				makePayload(
					t0 + 30_000,
					null,
					orderedUnplayed.men.map((item) =>
						makeScoreItem(
							item.game_id,
							'finished',
							[
								[25, 20],
								[25, 18],
								[25, 21]
							],
							3,
							0,
							t0 + 30_000
						)
					)
				)
			);
		}
	});
	await expect.poll(count).toBe(1);
	await expect(page.getByRole('region', { name: '進行中' })).toBeVisible();
	await expect(cardOnHome(page, first.game_id)).toBeVisible();
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(2);
	await expect(page.getByRole('region', { name: '下一場' })).toBeVisible();
	const nextCard = cardOnHome(page, second.game_id);
	await expect(nextCard).toBeVisible();
	await expect(nextCard).toContainText('未開打');
	await expect(nextCard.getByRole('group', { name: '賽前勝率' })).toBeVisible();
	await expect(page.getByText(WIN_PROB_NOTE)).toBeVisible();
	await expect(page.locator(`a.card-link[href$="/matches/${first.game_id}/"]`)).toHaveCount(0);

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(3);
	await expect(page.locator('section.next')).toHaveCount(0);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('首頁前一場比分停住、後一場已有即時比分時顯示後一場', async ({ page }) => {
	skipIf(!homePair, '季節', '現行賽季沒有同組別同一天兩場未開打賽事');
	const { group, first, second, timeMs } = homePair!;
	const staleFetchedMs = timeMs - 6 * 60_000;
	const hhmm = formatTaipeiHourMinute(taipeiIso(staleFetchedMs));
	const { errors, count } = await setupScorePage(page, {
		match: first,
		timeMs,
		url: () => `${BASE}/${currentSeason}/${group}/`,
		respond: ({ route, count: c }) => {
			if (c === 1) {
				return fulfillScores(
					route,
					makePayload(timeMs, 15, [
						makeScoreItem(
							first.game_id,
							'ongoing',
							[
								[25, 22],
								[18, 16]
							],
							1,
							0,
							staleFetchedMs,
							group
						)
					])
				);
			}
			const now = timeMs + 15_000;
			return fulfillScores(
				route,
				makePayload(now, 15, [
					makeScoreItem(
						first.game_id,
						'ongoing',
						[
							[25, 22],
							[18, 16]
						],
						1,
						0,
						staleFetchedMs,
						group
					),
					makeScoreItem(second.game_id, 'ongoing', [[12, 9]], 0, 0, now, group)
				])
			);
		}
	});

	await expect.poll(count).toBe(1);
	await expect(page.getByRole('region', { name: '今日賽事' })).toBeVisible();
	const firstCard = cardOnHome(page, first.game_id);
	await expect(firstCard).toContainText(`${hhmm} 的比分`);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(2);
	await expect(page.getByRole('region', { name: '進行中' })).toBeVisible();
	await expect(page.getByRole('region', { name: '今日賽事' })).toHaveCount(0);
	const secondCard = cardOnHome(page, second.game_id);
	await expect(secondCard).toContainText('進行中');
	await expect(secondCard).toContainText('12-9');
	await expect(cardOnHome(page, first.game_id)).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('沒有賽事的日子首頁完全不讀比分服務', async ({ page }) => {
	const { errors, count } = await setupScorePage(page, {
		requireTarget: false,
		timeMs: Date.parse(`${nonMatchDate}T15:00:00+08:00`),
		url: () => `${BASE}/${currentSeason}/men/`,
		respond: ({ route, t0 }) => fulfillScores(route, makePayload(t0, 15, []))
	});
	await page.clock.fastForward(120_000);
	expect(count()).toBe(0);
	expect(errors).toEqual([]);
});

test('首頁讀取失敗時卡片保留上一次的比分、畫面沒有錯誤訊息，60 秒後再試', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		match: homeFirst,
		url: () => `${BASE}/${currentSeason}/men/`,
		respond: ({ route, count: c, match: m, t0 }) => {
			if (c === 1) {
				return fulfillScores(
					route,
					makePayload(t0, 15, [
						makeScoreItem(
							m.game_id,
							'ongoing',
							[
								[25, 22],
								[8, 6]
							],
							1,
							0,
							t0
						)
					])
				);
			}
			if (c === 2) return fulfillScores(route, null, 500);
			return fulfillScores(
				route,
				makePayload(t0 + 75_000, 15, [
					makeScoreItem(
						m.game_id,
						'ongoing',
						[
							[25, 22],
							[19, 17]
						],
						1,
						0,
						t0 + 75_000
					)
				])
			);
		}
	});
	await expect.poll(count).toBe(1);
	const card = cardOnHome(page, match.game_id);
	await expect(card).toContainText('8-6');

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('8-6');
	await expect(page.locator('main')).not.toContainText(/錯誤|失敗/);
	await expect(page.locator('section.next')).not.toContainText(/錯誤|失敗|500/);
	await expect(page.getByRole('alert')).toHaveCount(0);

	await page.clock.fastForward(60_000);
	await expect.poll(count).toBe(3);
	await expect(card).toContainText('19-17');
	expect(errors).toEqual([]);
});

for (const [group, label] of [
	['men', '男子組'],
	['women', '女子組']
] as const) {
	test(`${label}首頁不因另一組別的即時比分而改變`, async ({ page }) => {
		const otherGroup = group === 'men' ? 'women' : 'men';
		const first = orderedUnplayed[group][0] ?? null;
		const { match, errors, count } = await setupScorePage(page, {
			match: first,
			url: () => `${BASE}/${currentSeason}/${group}/`,
			respond: ({ route, match: m, t0 }) =>
				fulfillScores(
					route,
					makePayload(t0, 15, [makeScoreItem(m.game_id, 'ongoing', [[15, 12]], 0, 0, t0, otherGroup)])
				)
		});
		await expect.poll(count).toBe(1);
		await expect(page.getByRole('region', { name: '下一場' })).toBeVisible();
		const card = cardOnHome(page, match.game_id);
		await expect(card).toContainText('未開打');
		await expect(card.getByRole('group', { name: '賽前勝率' })).toBeVisible();
		await expect(page.getByText(WIN_PROB_NOTE)).toBeVisible();
		await expect(page.locator('main')).not.toContainText('進行中');
		await expect(page.locator('main')).not.toContainText('比分取自官網');
		expect(errors).toEqual([]);
	});
}

test('用鍵盤把焦點放在卡片連結上，比分換新之後焦點仍是同一個連結', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		respond: ({ route, count: c, match: m, t0 }) => {
			const score: [number, number] = c === 1 ? [12, 10] : [18, 15];
			return fulfillScores(
				route,
				makePayload(t0 + (c - 1) * 15_000, 15, [makeScoreItem(m.game_id, 'ongoing', [score], 0, 0, t0)])
			);
		}
	});
	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('12-10');

	await card.focus();
	await expect(card).toBeFocused();
	await card.evaluate((el) => {
		(window as unknown as { __focusedEl?: Element }).__focusedEl = el;
	});

	await page.clock.fastForward(15_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('18-15');
	const sameElement = await page.evaluate(
		() => document.activeElement === (window as unknown as { __focusedEl?: Element }).__focusedEl
	);
	expect(sameElement).toBe(true);
	expect(errors).toEqual([]);
});

test('開賽前打開頁面，時間到了自己開始讀並更新卡片', async ({ page }) => {
	const { match, errors, count } = await setupScorePage(page, {
		offsetMinutes: 0,
		offsetSeconds: -30,
		respond: ({ route, match: m, t0 }) =>
			fulfillScores(
				route,
				makePayload(t0 + 35_000, 15, [makeScoreItem(m.game_id, 'ongoing', [[3, 2]], 0, 0, t0 + 35_000)])
			)
	});
	expect(count()).toBe(0);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('未開打');

	await page.clock.fastForward(35_000);
	await expect.poll(count).toBe(1);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('3-2');
	expect(errors).toEqual([]);
});

test('賽事列表沒有其他未開打賽事時，進行中的卡片不顯示賽前勝率與說明文字', async ({ page }) => {
	const { match, errors } = await setupScorePage(page, {
		respond: ({ route, t0 }) =>
			fulfillScores(
				route,
				makePayload(
					t0,
					null,
					orderedUnplayed.men.map((item) => makeScoreItem(item.game_id, 'ongoing', [[10, 8]], 0, 0, t0))
				)
			)
	});
	await expect(cardOnList(page, match.game_id)).toContainText('進行中');
	await expect(page.getByRole('group', { name: '賽前勝率' })).toHaveCount(0);
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('賽事列表讀不到比分服務滿五分鐘後卡片轉成停住，恢復後回到進行中', async ({ page }) => {
	let elapsed = 0;
	let recovered = false;
	const { match, t0, errors, count } = await setupScorePage(page, {
		respond: ({ route, count: c, match: m, t0: start }) => {
			if (c === 1) {
				return fulfillScores(
					route,
					makePayload(start, 15, [
						makeScoreItem(
							m.game_id,
							'ongoing',
							[
								[25, 20],
								[10, 8]
							],
							1,
							0,
							start
						)
					])
				);
			}
			if (!recovered) return fulfillScores(route, null, 500);
			const now = start + elapsed;
			return fulfillScores(
				route,
				makePayload(now, 15, [
					makeScoreItem(
						m.game_id,
						'ongoing',
						[
							[25, 20],
							[21, 18]
						],
						1,
						0,
						now
					)
				])
			);
		}
	});
	const hhmm = formatTaipeiHourMinute(taipeiIso(t0));
	const advance = async (ms: number) => {
		elapsed += ms;
		await page.clock.fastForward(ms);
	};

	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('進行中');

	// 假時鐘裝上後時間照常流動，門檻前留一分鐘；剛好五分鐘的邊界由 currentScoresState.test.ts 鎖
	await advance(240_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('進行中');

	await advance(60_000);
	await expect(card).not.toContainText('進行中');
	await expect(card).toContainText(`${hhmm} 的比分`);
	await expect(card).toContainText(`比分取自官網，${hhmm} 之後沒有新的比分`);
	await expect(card).toContainText('10-8');

	await expect.poll(count).toBe(3);
	recovered = true;
	await advance(60_000);
	await expect.poll(count).toBe(4);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('21-18');
	await expect(card).not.toContainText('之後沒有新的比分');
	expect(errors).toEqual([]);
});

test('賽事列表比分服務照常回應但 fetched_at 停住，滿五分鐘轉成停住，有新比分後恢復', async ({ page }) => {
	let elapsed = 0;
	let recovered = false;
	const { match, t0, errors, count } = await setupScorePage(page, {
		respond: ({ route, match: m, t0: start }) => {
			const now = start + elapsed;
			const fetchedMs = recovered ? now : start;
			const sets: [number, number][] = recovered
				? [
						[25, 20],
						[22, 19]
					]
				: [
						[25, 20],
						[10, 8]
					];
			return fulfillScores(route, makePayload(now, 15, [makeScoreItem(m.game_id, 'ongoing', sets, 1, 0, fetchedMs)]));
		}
	});
	const hhmm = formatTaipeiHourMinute(taipeiIso(t0));
	const advance = async (ms: number) => {
		elapsed += ms;
		await page.clock.fastForward(ms);
	};

	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('進行中');

	await advance(240_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('進行中');

	await advance(60_000);
	await expect.poll(count).toBe(3);
	await expect(card).not.toContainText('進行中');
	await expect(card).toContainText(`${hhmm} 的比分`);
	await expect(card).toContainText(`比分取自官網，${hhmm} 之後沒有新的比分`);

	recovered = true;
	await advance(15_000);
	await expect.poll(count).toBe(4);
	await expect(card).toContainText('進行中');
	await expect(card).toContainText('22-19');
	await expect(card).not.toContainText('之後沒有新的比分');
	expect(errors).toEqual([]);
});

test('單場頁讀不到比分服務滿五分鐘後轉成停住，賽前勝率說明仍隱藏', async ({ page }) => {
	const { t0, errors, count } = await setupScorePage(page, {
		url: (m) => `${BASE}/${currentSeason}/men/matches/${m.game_id}/`,
		respond: ({ route, count: c, match: m, t0: start }) => {
			if (c === 1) {
				return fulfillScores(
					route,
					makePayload(start, 15, [
						makeScoreItem(
							m.game_id,
							'ongoing',
							[
								[25, 19],
								[16, 14]
							],
							1,
							0,
							start
						)
					])
				);
			}
			return fulfillScores(route, null, 500);
		}
	});
	const hhmm = formatTaipeiHourMinute(taipeiIso(t0));

	await expect.poll(count).toBe(1);
	const card = page.locator('article.card');
	await expect(card).toContainText('進行中');
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);

	await page.clock.fastForward(240_000);
	await expect.poll(count).toBe(2);
	await expect(card).toContainText('進行中');

	await page.clock.fastForward(60_000);
	await expect(card).not.toContainText('進行中');
	await expect(card).toContainText(`${hhmm} 的比分`);
	await expect(card).toContainText(`比分取自官網，${hhmm} 之後沒有新的比分`);
	await expect(card).toContainText('16-14');
	await expect(page.getByText(WIN_PROB_NOTE)).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('打完的比分經過十分鐘後仍是打完的樣子', async ({ page }) => {
	const { match, t0, errors, count } = await setupScorePage(page, {
		offsetMinutes: 90,
		respond: ({ route, match: m, t0: start }) =>
			fulfillScores(
				route,
				makePayload(start, null, [
					makeScoreItem(
						m.game_id,
						'finished',
						[
							[25, 20],
							[25, 18],
							[25, 21]
						],
						3,
						0,
						start
					)
				])
			)
	});
	const hhmm = formatTaipeiHourMinute(taipeiIso(t0));

	await expect.poll(count).toBe(1);
	const card = cardOnList(page, match.game_id);
	await expect(card).toContainText('勝');
	await expect(card).toContainText(`比分取自官網，${hhmm} 更新`);

	await page.clock.fastForward(10 * 60_000);
	await expect(card).toContainText('勝');
	await expect(card).toContainText(`比分取自官網，${hhmm} 更新`);
	await expect(card).not.toContainText('之後沒有新的比分');
	await expect(card).not.toContainText('進行中');
	expect(errors).toEqual([]);
});
