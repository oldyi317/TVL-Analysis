import { readFileSync } from 'node:fs';
import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';
import { describe, expect, it } from 'vitest';
import {
	parseCurrentScores,
	readPlan,
	resolveHomeMatch,
	resolveMatchCard,
	scoreKey,
	staleAtMs,
	type CardMatchInput,
	type CardScore
} from './currentScores.js';

const schema = JSON.parse(readFileSync(new URL('../../schema/current_scores.schema.json', import.meta.url), 'utf8'));
const ajv = new Ajv2020({ allErrors: true });
addFormats(ajv);
const validateSchema = ajv.compile(schema);

function validItem(overrides: Record<string, unknown> = {}) {
	return {
		group: 'men',
		game_id: 351,
		status: 'ongoing',
		sets: [
			[25, 20],
			[14, 16]
		],
		home_sets_won: 1,
		away_sets_won: 0,
		golden_set: false,
		fetched_at: '2026-12-12T15:04:50+08:00',
		...overrides
	};
}

function validResponse(overrides: Record<string, unknown> = {}) {
	return {
		version: 1,
		generated_at: '2026-12-12T15:05:00+08:00',
		next_read_seconds: 15,
		matches: [validItem()],
		...overrides
	};
}

function without(source: Record<string, unknown>, key: string) {
	const copy = { ...source };
	delete copy[key];
	return copy;
}

function expectAgreement(data: unknown, expected: boolean) {
	const schemaValid = Boolean(validateSchema(data));
	const parsed = parseCurrentScores(data);
	expect(schemaValid).toBe(expected);
	expect(parsed !== null).toBe(schemaValid);
}

describe('parseCurrentScores 與 schema 判定一致', () => {
	it('合法的進行中回應', () => {
		const sample = validResponse();
		expectAgreement(sample, true);
		expect(parseCurrentScores(sample)).toEqual(sample);
	});

	it.each<[string, unknown, boolean]>([
		['空清單與 next_read_seconds=null', validResponse({ next_read_seconds: null, matches: [] }), true],
		[
			'女子組且打完五局',
			validResponse({
				matches: [
					validItem({
						group: 'women',
						status: 'finished',
						sets: [
							[25, 20],
							[20, 25],
							[25, 22],
							[23, 25],
							[15, 13]
						],
						home_sets_won: 3,
						away_sets_won: 2
					})
				]
			}),
			true
		],
		[
			'黃金決勝局',
			validResponse({
				matches: [
					validItem({ status: 'finished', sets: [[15, 12]], home_sets_won: 1, away_sets_won: 0, golden_set: true })
				]
			}),
			true
		],
		['非物件（null）', null, false],
		['非物件（陣列）', [], false],
		['非物件（字串）', 'ok', false],
		['缺 version', without(validResponse(), 'version'), false],
		['缺 generated_at', without(validResponse(), 'generated_at'), false],
		['缺 next_read_seconds', without(validResponse(), 'next_read_seconds'), false],
		['缺 matches', without(validResponse(), 'matches'), false],
		['version 不是 1（2）', validResponse({ version: 2 }), false],
		['version 不是 1（字串）', validResponse({ version: '1' }), false],
		['generated_at 非 +08:00', validResponse({ generated_at: '2026-12-12T07:05:00Z' }), false],
		['generated_at 月份不合法', validResponse({ generated_at: '2026-13-01T15:05:00+08:00' }), false],
		['next_read_seconds 小於 15', validResponse({ next_read_seconds: 14 }), false],
		['next_read_seconds 為浮點數', validResponse({ next_read_seconds: 15.5 }), false],
		['next_read_seconds 為字串', validResponse({ next_read_seconds: '15' }), false],
		['matches 不是陣列', validResponse({ matches: {} }), false],
		['場次缺 group', validResponse({ matches: [without(validItem(), 'group')] }), false],
		['場次缺 game_id', validResponse({ matches: [without(validItem(), 'game_id')] }), false],
		['場次缺 status', validResponse({ matches: [without(validItem(), 'status')] }), false],
		['場次缺 sets', validResponse({ matches: [without(validItem(), 'sets')] }), false],
		['場次缺 home_sets_won', validResponse({ matches: [without(validItem(), 'home_sets_won')] }), false],
		['場次缺 away_sets_won', validResponse({ matches: [without(validItem(), 'away_sets_won')] }), false],
		['場次缺 golden_set', validResponse({ matches: [without(validItem(), 'golden_set')] }), false],
		['場次缺 fetched_at', validResponse({ matches: [without(validItem(), 'fetched_at')] }), false],
		['group 不在列舉裡', validResponse({ matches: [validItem({ group: 'mixed' })] }), false],
		['game_id 非整數（字串）', validResponse({ matches: [validItem({ game_id: '351' })] }), false],
		['game_id 非整數（小數）', validResponse({ matches: [validItem({ game_id: 351.5 })] }), false],
		['status 不在列舉裡', validResponse({ matches: [validItem({ status: 'pending' })] }), false],
		['sets 是空的', validResponse({ matches: [validItem({ sets: [] })] }), false],
		[
			'sets 超過五局',
			validResponse({
				matches: [
					validItem({
						sets: [
							[25, 20],
							[20, 25],
							[25, 20],
							[20, 25],
							[15, 13],
							[15, 10]
						]
					})
				]
			}),
			false
		],
		['單局比分長度不為 2', validResponse({ matches: [validItem({ sets: [[25]] })] }), false],
		['單局比分超過 2 欄', validResponse({ matches: [validItem({ sets: [[25, 20, 0]] })] }), false],
		['單局比分為負數', validResponse({ matches: [validItem({ sets: [[-1, 20]] })] }), false],
		['單局比分為小數', validResponse({ matches: [validItem({ sets: [[25.5, 20]] })] }), false],
		['home_sets_won 超過 3', validResponse({ matches: [validItem({ home_sets_won: 4 })] }), false],
		['away_sets_won 超過 3', validResponse({ matches: [validItem({ away_sets_won: 4 })] }), false],
		['away_sets_won 為負數', validResponse({ matches: [validItem({ away_sets_won: -1 })] }), false],
		['golden_set 非布林', validResponse({ matches: [validItem({ golden_set: 0 })] }), false],
		[
			'fetched_at 非 +08:00',
			validResponse({ matches: [validItem({ fetched_at: '2026-12-12T15:04:50+09:00' })] }),
			false
		]
	])('%s', (_name, sample, expected) => {
		expectAgreement(sample, expected);
	});
});

describe('parseCurrentScores 刻意放寬的檢查', () => {
	it.each([
		['頂層多出未知欄位', validResponse({ extra: 1 })],
		['場次多出未知欄位', validResponse({ matches: [validItem({ extra: true })] })]
	])('%s 時 schema 拒絕，手寫檢查接受並忽略多出欄位', (_name, sample) => {
		expect(Boolean(validateSchema(sample))).toBe(false);
		expect(parseCurrentScores(sample)).toEqual(validResponse());
	});
});

function sampleMatch(overrides: Partial<CardMatchInput> = {}): CardMatchInput {
	return {
		game_id: 351,
		group: 'men',
		date: '2026-12-12',
		start_time: '15:00',
		sets: [],
		golden_set: null,
		...overrides
	};
}

function sampleScore(overrides: Partial<CardScore> = {}): CardScore {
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
		fetched_at: '2026-12-12T15:42:10+08:00',
		...overrides
	};
}

describe('resolveMatchCard', () => {
	it('未開打且沒有即時比分時維持未開打並顯示賽前勝率', () => {
		expect(resolveMatchCard(sampleMatch(), undefined)).toEqual({
			kind: 'pending',
			homeSets: 0,
			awaySets: 0,
			winner: null,
			sets: [],
			goldenScore: null,
			currentSetLabel: null,
			updatedAt: null,
			showWinProb: true
		});
	});

	it('進行中顯示局數、勝局數、各局比分與台北 HH:MM，不顯示賽前勝率', () => {
		const score = sampleScore();
		expect(resolveMatchCard(sampleMatch(), score)).toEqual({
			kind: 'ongoing',
			homeSets: 1,
			awaySets: 1,
			winner: null,
			sets: [
				[25, 20],
				[20, 25],
				[14, 12]
			],
			goldenScore: null,
			currentSetLabel: '第 3 局',
			updatedAt: '15:42',
			showWinProb: false
		});
	});

	it('首局剛開、還沒得分時顯示進行中的第 1 局 0–0', () => {
		const score = sampleScore({ sets: [[0, 0]], home_sets_won: 0, away_sets_won: 0 });
		expect(resolveMatchCard(sampleMatch(), score)).toMatchObject({
			kind: 'ongoing',
			homeSets: 0,
			awaySets: 0,
			sets: [[0, 0]],
			currentSetLabel: '第 1 局'
		});
	});

	it('即時比分說打完而站上還沒有賽果時顯示賽果樣式、勝方與更新時間，不顯示賽前勝率', () => {
		const score = sampleScore({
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
		expect(resolveMatchCard(sampleMatch(), score)).toEqual({
			kind: 'finished',
			homeSets: 3,
			awaySets: 0,
			winner: 'home',
			sets: [
				[25, 20],
				[25, 18],
				[25, 22]
			],
			goldenScore: null,
			currentSetLabel: null,
			updatedAt: '16:45',
			showWinProb: false
		});
		const tied = sampleScore({ status: 'finished', home_sets_won: 2, away_sets_won: 2 });
		expect(resolveMatchCard(sampleMatch(), tied).winner).toBeNull();
	});

	it('站上已有賽果時一律用站上資料，忽略即時比分', () => {
		const match = sampleMatch({
			sets: [
				[20, 25],
				[21, 25],
				[19, 25]
			],
			golden_set: [15, 12]
		});
		const score = sampleScore({ status: 'ongoing', sets: [[10, 10]], home_sets_won: 0, away_sets_won: 0 });
		expect(resolveMatchCard(match, score)).toEqual({
			kind: 'played',
			homeSets: 0,
			awaySets: 3,
			winner: 'away',
			sets: [
				[20, 25],
				[21, 25],
				[19, 25]
			],
			goldenScore: [15, 12],
			currentSetLabel: null,
			updatedAt: null,
			showWinProb: false
		});
	});

	it('黃金決勝局進行中標為「黃金決勝局」，打完時將比分放到 goldenScore 並判勝方', () => {
		const ongoing = resolveMatchCard(
			sampleMatch(),
			sampleScore({ status: 'ongoing', sets: [[9, 7]], home_sets_won: 0, away_sets_won: 0, golden_set: true })
		);
		expect(ongoing.kind).toBe('ongoing');
		expect(ongoing.currentSetLabel).toBe('黃金決勝局');
		expect(ongoing.sets).toEqual([[9, 7]]);
		expect(ongoing.goldenScore).toBeNull();

		const finished = resolveMatchCard(
			sampleMatch(),
			sampleScore({ status: 'finished', sets: [[13, 15]], home_sets_won: 0, away_sets_won: 1, golden_set: true })
		);
		expect(finished.kind).toBe('finished');
		expect(finished.winner).toBe('away');
		expect(finished.sets).toEqual([]);
		expect(finished.goldenScore).toEqual([13, 15]);
	});

	it('即時比分的賽事編號或組別對不上時忽略', () => {
		const wrongGame = resolveMatchCard(sampleMatch(), sampleScore({ game_id: 999 }));
		const wrongGroup = resolveMatchCard(sampleMatch(), sampleScore({ group: 'women' }));
		expect(wrongGame.kind).toBe('pending');
		expect(wrongGroup.kind).toBe('pending');
	});

	it('進行中且 stale 為 true 時回傳 kind 為 stale，其餘欄位與進行中相同', () => {
		const score = sampleScore({ stale: true });
		expect(resolveMatchCard(sampleMatch(), score)).toEqual({
			kind: 'stale',
			homeSets: 1,
			awaySets: 1,
			winner: null,
			sets: [
				[25, 20],
				[20, 25],
				[14, 12]
			],
			goldenScore: null,
			currentSetLabel: '第 3 局',
			updatedAt: '15:42',
			showWinProb: false
		});
	});

	it('進行中且 stale 為 false 時回傳 kind 為 ongoing', () => {
		expect(resolveMatchCard(sampleMatch(), sampleScore({ stale: false })).kind).toBe('ongoing');
	});

	it('打完且 stale 為 true 時與不帶 stale 結果相同且 kind 為 finished', () => {
		const finished = sampleScore({
			status: 'finished',
			sets: [
				[25, 20],
				[25, 18],
				[25, 22]
			],
			home_sets_won: 3,
			away_sets_won: 0
		});
		const withStale = resolveMatchCard(sampleMatch(), { ...finished, stale: true });
		expect(withStale).toEqual(resolveMatchCard(sampleMatch(), finished));
		expect(withStale.kind).toBe('finished');
	});

	it('站上已有賽果時即使傳入 stale 為 true 的進行中比分仍回傳 played', () => {
		const match = sampleMatch({
			sets: [
				[25, 20],
				[25, 18],
				[25, 22]
			]
		});
		expect(resolveMatchCard(match, sampleScore({ stale: true })).kind).toBe('played');
	});
});

describe('readPlan', () => {
	it('還沒到表定開賽時間時預約到開賽那一刻', () => {
		const now = new Date('2026-12-12T14:59:59+08:00');
		expect(readPlan([sampleMatch()], now)).toEqual({ kind: 'wait', delayMs: 1000 });
	});

	it('表定時間已到時回報立即讀取', () => {
		const now = new Date('2026-12-12T15:00:00+08:00');
		expect(readPlan([sampleMatch()], now)).toEqual({ kind: 'read' });
	});

	it('站上已有賽果時不讀也不預約', () => {
		const now = new Date('2026-12-12T18:00:00+08:00');
		const match = sampleMatch({
			sets: [
				[20, 25],
				[21, 25],
				[19, 25]
			],
			golden_set: [15, 12]
		});
		expect(readPlan([match], now)).toEqual({ kind: 'none' });
	});

	it('台北日期在 UTC 換日前後判斷正確', () => {
		// 2026-12-11T23:30:00Z = 台北 2026-12-12 07:30（同日但未到 15:00）
		expect(readPlan([sampleMatch()], new Date('2026-12-11T23:30:00Z'))).toEqual({
			kind: 'wait',
			delayMs: 7.5 * 60 * 60 * 1000
		});
		// 2026-12-12T16:00:00Z = 台北 2026-12-13 00:00（隔天，即使距 22:00 開賽未滿 5 小時也不屬於當天）
		const lateMatch = sampleMatch({ date: '2026-12-12', start_time: '22:00' });
		expect(readPlan([lateMatch], new Date('2026-12-12T15:59:59Z'))).toEqual({ kind: 'read' });
		expect(readPlan([lateMatch], new Date('2026-12-12T16:00:00Z'))).toEqual({ kind: 'none' });
	});

	it('距表定開賽剛好五小時可讀、超過五小時不可讀', () => {
		expect(readPlan([sampleMatch()], new Date('2026-12-12T20:00:00+08:00'))).toEqual({ kind: 'read' });
		expect(readPlan([sampleMatch()], new Date('2026-12-12T20:00:00.001+08:00'))).toEqual({ kind: 'none' });
	});

	it('start_time 是 null 時不讀也不預約', () => {
		const match = sampleMatch({ start_time: null });
		expect(readPlan([match], new Date('2026-12-12T15:30:00+08:00'))).toEqual({ kind: 'none' });
	});

	it('找出今天尚未開賽的最近一場毫秒數，略過已過讀取時窗、已完賽、其他日子與沒有開賽時間', () => {
		const now = new Date('2026-12-12T16:30:00+08:00');
		const matches = [
			sampleMatch({ game_id: 1, date: '2026-12-12', start_time: '11:00' }),
			sampleMatch({ game_id: 2, date: '2026-12-12', start_time: '16:45', sets: [[25, 20]] }),
			sampleMatch({ game_id: 3, date: '2026-12-12', start_time: '20:00' }),
			sampleMatch({ game_id: 4, date: '2026-12-12', start_time: '17:00' }),
			sampleMatch({ game_id: 5, date: '2026-12-13', start_time: '16:40' }),
			sampleMatch({ game_id: 6, date: '2026-12-12', start_time: null })
		];
		expect(readPlan(matches, now)).toEqual({ kind: 'wait', delayMs: 30 * 60 * 1000 });
	});

	it('今天沒有可讀或待開賽場次時回 none，略過別天尚未開賽的場次', () => {
		const now = new Date('2026-12-12T18:00:00+08:00');
		expect(
			readPlan(
				[sampleMatch({ start_time: '12:00' }), sampleMatch({ game_id: 2, date: '2026-12-13', start_time: '15:00' })],
				now
			)
		).toEqual({ kind: 'none' });
	});

	it('同一天一場已到時間、一場還沒到時優先立即讀取', () => {
		const now = new Date('2026-12-12T13:30:00+08:00');
		const matches = [
			sampleMatch({ game_id: 1, start_time: '14:00' }),
			sampleMatch({ game_id: 2, start_time: '13:00' })
		];
		expect(readPlan(matches, now)).toEqual({ kind: 'read' });
	});

	it('讀取時窗與比分服務設定檔的 SCORES_WINDOW_HOURS 一致', () => {
		const config = JSON.parse(readFileSync(new URL('../../../score/wrangler.json', import.meta.url), 'utf8')) as {
			vars?: { SCORES_WINDOW_HOURS?: unknown };
		};
		const hours = config.vars?.SCORES_WINDOW_HOURS;
		expect(typeof hours).toBe('number');
		expect(hours).toBeGreaterThan(0);

		const match = sampleMatch({ date: '2026-12-12', start_time: '12:00' });
		const startMs = Date.parse('2026-12-12T12:00:00+08:00');
		const windowMs = (hours as number) * 60 * 60 * 1000;
		expect(readPlan([match], new Date(startMs + windowMs))).toEqual({ kind: 'read' });
		expect(readPlan([match], new Date(startMs + windowMs + 1))).toEqual({ kind: 'none' });
	});
});

describe('scoreKey', () => {
	it('scoreKey 組合組別與賽事編號', () => {
		expect(scoreKey('men', 351)).toBe('men:351');
		expect(scoreKey('women', 293)).toBe('women:293');
	});
});

describe('staleAtMs', () => {
	it('fetchedAt 與 generatedAt 相同時從收到時刻往後五分鐘算停住', () => {
		expect(staleAtMs('2026-12-19T19:41:40+08:00', '2026-12-19T19:41:40+08:00', 1_000_000)).toBe(1_300_000);
	});

	it('generatedAt 比 fetchedAt 晚四分鐘時扣除已放的四分鐘', () => {
		expect(staleAtMs('2026-12-19T19:41:40+08:00', '2026-12-19T19:45:40+08:00', 1_000_000)).toBe(1_060_000);
	});

	it('generatedAt 比 fetchedAt 晚超過五分鐘時回傳早於收到時刻的時間', () => {
		expect(staleAtMs('2026-12-19T19:41:40+08:00', '2026-12-19T20:00:00+08:00', 1_000_000)).toBe(200_000);
	});

	it('日期與時間用空白分隔時結果與 T 相同', () => {
		expect(staleAtMs('2026-12-19 19:41:40+08:00', '2026-12-19 19:45:40+08:00', 1_000_000)).toBe(1_060_000);
	});
});

function homeMatchFixture(
	game_id: number,
	overrides: Partial<CardMatchInput & { game_id: number }> = {}
): CardMatchInput & { game_id: number } {
	return {
		game_id,
		group: 'men',
		date: '2026-12-19',
		start_time: '13:00',
		sets: [],
		golden_set: null,
		...overrides
	};
}

function scoresOf(table: Record<number, CardScore>) {
	return (gameId: number): CardScore | undefined => table[gameId];
}

describe('resolveHomeMatch', () => {
	it('沒有即時比分時挑最早的未開打賽事，標題為「下一場」且顯示賽前勝率；無未開打時回 null', () => {
		const played = homeMatchFixture(350, {
			date: '2026-12-12',
			sets: [
				[25, 20],
				[25, 18],
				[25, 21]
			]
		});
		const laterDay = homeMatchFixture(353, { date: '2026-12-20', start_time: '13:00' });
		const noTime = homeMatchFixture(354, { date: '2026-12-19', start_time: null });
		const secondToday = homeMatchFixture(352, { date: '2026-12-19', start_time: '15:00' });
		const firstToday = homeMatchFixture(351, { date: '2026-12-19', start_time: '13:00' });

		expect(resolveHomeMatch([played, laterDay, noTime, secondToday, firstToday], scoresOf({}))).toEqual({
			match: firstToday,
			heading: '下一場',
			showWinProb: true
		});
		expect(resolveHomeMatch([noTime, secondToday], scoresOf({}))?.match).toBe(secondToday);
		expect(resolveHomeMatch([played], scoresOf({}))).toBeNull();
		expect(resolveHomeMatch([], scoresOf({}))).toBeNull();
	});

	it('最早的未開打賽事進行中時，標題為「進行中」、帶上即時比分且不顯示賽前勝率；另一組別的比分不影響', () => {
		const first = homeMatchFixture(351, { start_time: '13:00' });
		const second = homeMatchFixture(352, { start_time: '15:00' });
		const ongoing = sampleScore({ game_id: 351, status: 'ongoing', stale: false });

		expect(resolveHomeMatch([first, second], scoresOf({ 351: ongoing }))).toEqual({
			match: first,
			heading: '進行中',
			showWinProb: false
		});

		const wrongGroup = sampleScore({ game_id: 351, group: 'women', status: 'ongoing' });
		expect(resolveHomeMatch([first, second], scoresOf({ 351: wrongGroup }))).toEqual({
			match: first,
			heading: '下一場',
			showWinProb: true
		});
	});

	it('即時比分表示打完後換成同組別的下一場；後面沒有下一場時回 null', () => {
		const first = homeMatchFixture(351, { start_time: '13:00' });
		const second = homeMatchFixture(352, { start_time: '15:00' });
		const nextWeek = homeMatchFixture(353, { date: '2026-12-26', start_time: '13:00' });
		const firstDone = sampleScore({
			game_id: 351,
			status: 'finished',
			sets: [
				[25, 20],
				[25, 18],
				[25, 22]
			],
			home_sets_won: 3,
			away_sets_won: 0
		});
		const secondOngoing = sampleScore({ game_id: 352, status: 'ongoing' });
		const secondDone = sampleScore({
			...firstDone,
			game_id: 352
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstDone }))).toEqual({
			match: second,
			heading: '下一場',
			showWinProb: true
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstDone, 352: secondOngoing }))).toEqual({
			match: second,
			heading: '進行中',
			showWinProb: false
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstDone, 352: secondDone }))).toEqual({
			match: nextWeek,
			heading: '下一場',
			showWinProb: true
		});

		expect(resolveHomeMatch([first], scoresOf({ 351: firstDone }))).toBeNull();
		expect(resolveHomeMatch([first, second], scoresOf({ 351: firstDone, 352: secondDone }))).toBeNull();
	});

	it('比分停住但後面場次還沒有即時比分（或停住的是當天最後一場）時留在該場，標題為「今日賽事」且不顯示賽前勝率', () => {
		const first = homeMatchFixture(351, { start_time: '13:00' });
		const second = homeMatchFixture(352, { start_time: '15:00' });
		const nextWeek = homeMatchFixture(353, { date: '2026-12-26', start_time: '13:00' });
		const firstStale = sampleScore({ game_id: 351, status: 'ongoing', stale: true });
		const secondStale = sampleScore({ game_id: 352, status: 'ongoing', stale: true });
		const secondWrongGroup = sampleScore({ game_id: 352, group: 'women', status: 'ongoing' });

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstStale }))).toEqual({
			match: first,
			heading: '今日賽事',
			showWinProb: false
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstStale, 352: secondWrongGroup }))).toEqual({
			match: first,
			heading: '今日賽事',
			showWinProb: false
		});

		expect(resolveHomeMatch([second, nextWeek], scoresOf({ 352: secondStale }))).toEqual({
			match: second,
			heading: '今日賽事',
			showWinProb: false
		});
	});

	it('前一場比分停住、同組別後面場次已有即時比分時換到後面；進行中未停住的不跳過', () => {
		const first = homeMatchFixture(351, { start_time: '13:00' });
		const second = homeMatchFixture(352, { start_time: '15:00' });
		const nextWeek = homeMatchFixture(353, { date: '2026-12-26', start_time: '13:00' });
		const firstStale = sampleScore({ game_id: 351, status: 'ongoing', stale: true });
		const firstOngoing = sampleScore({ game_id: 351, status: 'ongoing', stale: false });
		const secondOngoing = sampleScore({ game_id: 352, status: 'ongoing', stale: false });
		const secondStale = sampleScore({ game_id: 352, status: 'ongoing', stale: true });
		const secondDone = sampleScore({
			game_id: 352,
			status: 'finished',
			sets: [
				[25, 20],
				[25, 18],
				[25, 22]
			],
			home_sets_won: 3,
			away_sets_won: 0
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstStale, 352: secondOngoing }))).toEqual({
			match: second,
			heading: '進行中',
			showWinProb: false
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstStale, 352: secondStale }))).toEqual({
			match: second,
			heading: '今日賽事',
			showWinProb: false
		});

		expect(resolveHomeMatch([first, second, nextWeek], scoresOf({ 351: firstStale, 352: secondDone }))).toEqual({
			match: nextWeek,
			heading: '下一場',
			showWinProb: true
		});

		expect(resolveHomeMatch([first, second], scoresOf({ 351: firstStale, 352: secondDone }))).toBeNull();

		expect(resolveHomeMatch([first, second], scoresOf({ 351: firstOngoing, 352: secondOngoing }))).toEqual({
			match: first,
			heading: '進行中',
			showWinProb: false
		});
	});
});
