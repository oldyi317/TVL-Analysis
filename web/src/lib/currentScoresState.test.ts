import { setImmediate as flush } from 'node:timers/promises';
import { describe, expect, it } from 'vitest';
import type { CurrentScore, CurrentScores } from '#lib/data/types.js';
import type { CardMatchInput } from './currentScores.js';
import { createCurrentScoresState, type CurrentScoresAdapter } from './currentScoresState.svelte.js';

const match: CardMatchInput = {
	group: 'men',
	game_id: 351,
	date: '2026-12-19',
	start_time: '14:00',
	sets: []
};
const startMs = Date.parse('2026-12-19T14:00:00+08:00');

function score(points: number, gameId = 351): CurrentScore {
	return {
		group: 'men',
		game_id: gameId,
		status: 'ongoing',
		sets: [[points, 7]],
		home_sets_won: 0,
		away_sets_won: 0,
		golden_set: false,
		fetched_at: '2026-12-19T14:05:00+08:00'
	};
}

function response(matches: CurrentScore[], next: number | null = 15) {
	const body: CurrentScores = {
		version: 1,
		generated_at: '2026-12-19T14:05:00+08:00',
		next_read_seconds: next,
		matches
	};
	return { status: 200, json: async () => body };
}

type ReadResponse = Awaited<ReturnType<CurrentScoresAdapter['read']>>;
type PendingRead = PromiseWithResolvers<ReadResponse> & { signal: AbortSignal };

function createHarness(options: {
	nowMs?: number;
	visible?: boolean;
	offline?: boolean;
	matches?: CardMatchInput[];
} = {}) {
	let nowMs = options.nowMs ?? startMs + 300_000;
	let visible = options.visible ?? true;
	let offline = options.offline ?? false;
	const listeners = new Set<() => void>();
	const timers = new Map<unknown, { due: number; cb: () => void }>();
	const reads: PendingRead[] = [];

	const adapter: CurrentScoresAdapter = {
		now: () => new Date(nowMs),
		setTimer(cb, delayMs) {
			const handle = Symbol();
			timers.set(handle, { due: nowMs + delayMs, cb });
			return handle;
		},
		clearTimer(handle) {
			timers.delete(handle);
		},
		visible: () => visible,
		offline: () => offline,
		onVisibilityChange(cb) {
			listeners.add(cb);
			return () => listeners.delete(cb);
		},
		read(signal) {
			const read = { signal, ...Promise.withResolvers<ReadResponse>() };
			reads.push(read);
			return read.promise;
		}
	};

	function advance(ms: number) {
		const end = nowMs + ms;
		while (timers.size) {
			const [handle, timer] = [...timers].sort((a, b) => a[1].due - b[1].due)[0];
			if (timer.due > end) break;
			timers.delete(handle);
			nowMs = timer.due;
			timer.cb();
		}
		nowMs = end;
	}

	const state = createCurrentScoresState(adapter);
	const stop = state.watch(options.matches ?? [match]);
	expect(reads).toHaveLength(0);
	expect(timers.size).toBe(0);
	state.reevaluate();
	return {
		state,
		stop,
		reads,
		listeners,
		timers,
		advance,
		delays: () => [...timers.values()].map((timer) => timer.due - nowMs),
		setVisible(value: boolean) {
			visible = value;
			for (const cb of [...listeners]) cb();
		},
		setOffline(value: boolean) {
			offline = value;
		}
	};
}

describe('即時比分輪詢', () => {
	it('開賽後立刻讀一次，照回應的秒數再讀', async () => {
		const h = createHarness();
		expect(h.reads).toHaveLength(1);
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.state.of('men', 351)).toEqual(score(8));
		expect(h.delays()).toEqual([15_000]);
		h.advance(14_999);
		expect(h.reads).toHaveLength(1);
		h.advance(1);
		expect(h.reads).toHaveLength(2);
		expect(h.delays()).toEqual([]);
	});

	it('分頁在背景時不讀也不計時，切回前景就讀，切走取消計時', async () => {
		const h = createHarness({ visible: false });
		expect(h.reads).toHaveLength(0);
		expect(h.delays()).toEqual([]);
		h.setVisible(true);
		expect(h.reads).toHaveLength(1);
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.delays()).toEqual([15_000]);
		h.setVisible(false);
		expect(h.delays()).toEqual([]);
	});

	it('離線時不讀也不計時，恢復連線後重新評估就讀', () => {
		const h = createHarness({ offline: true });
		expect(h.reads).toHaveLength(0);
		expect(h.delays()).toEqual([]);
		h.setOffline(false);
		h.state.reevaluate();
		expect(h.reads).toHaveLength(1);
	});

	it.each<[string, (read: PendingRead) => void]>([
		['連不上', (read) => read.reject(new Error('連線失敗'))],
		['狀態碼為 500', (read) => read.resolve({ ...response([score(9)]), status: 500 })],
		['狀態碼為 201', (read) => read.resolve({ ...response([score(9)]), status: 201 })],
		['JSON 損壞', (read) => read.resolve({
			status: 200,
			json: async () => { throw new SyntaxError(); }
		})],
		['格式不合', (read) => read.resolve(response([score(9)], 14))]
	])('%s 時保留比分，60 秒後再試', async (_, fail) => {
		const h = createHarness();
		h.reads[0].resolve(response([score(8)]));
		await flush();
		h.advance(15_000);
		fail(h.reads[1]);
		await flush();
		expect(h.state.of('men', 351)).toEqual(score(8));
		expect(h.delays()).toEqual([60_000]);
		h.advance(59_999);
		expect(h.reads).toHaveLength(2);
		h.advance(1);
		expect(h.reads).toHaveLength(3);
	});

	it('只更新回應裡的場次，其他場次保留上一次的比分', async () => {
		const h = createHarness({ matches: [match, { ...match, game_id: 352 }] });
		h.reads[0].resolve(response([score(8), score(5, 352)]));
		await flush();
		h.advance(15_000);
		h.reads[1].resolve(response([score(9)]));
		await flush();
		expect(h.state.of('men', 351)).toEqual(score(9));
		expect(h.state.of('men', 352)).toEqual(score(5, 352));
	});

	it('收到不用再讀的回應仍更新比分，之後切回前景或恢復連線都不再讀', async () => {
		const h = createHarness();
		h.reads[0].resolve(response([score(8)], null));
		await flush();
		expect(h.state.of('men', 351)).toEqual(score(8));
		expect(h.delays()).toEqual([]);
		h.setVisible(false);
		h.setVisible(true);
		h.setOffline(true);
		h.state.reevaluate();
		h.setOffline(false);
		h.state.reevaluate();
		expect(h.reads).toHaveLength(1);
		expect(h.delays()).toEqual([]);
	});

	it('換來源會清掉舊計時與監聽，前一批已停止也能重新讀，比分留著', async () => {
		const h = createHarness();
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.delays()).toEqual([15_000]);
		h.stop();
		expect(h.delays()).toEqual([]);
		expect(h.listeners.size).toBe(0);

		const stop = h.state.watch([{ ...match, game_id: 352 }]);
		expect(h.listeners.size).toBe(1);
		expect(h.reads).toHaveLength(1);
		h.state.reevaluate();
		h.reads[1].resolve(response([score(6, 352)], null));
		await flush();
		stop();
		h.state.watch([match]);
		h.state.reevaluate();
		expect(h.reads).toHaveLength(3);
		expect(h.listeners.size).toBe(1);
		expect(h.state.of('men', 351)).toEqual(score(8));
		expect(h.state.of('men', 352)).toEqual(score(6, 352));
	});

	it('只有明天的賽事，不讀也不計時', () => {
		const h = createHarness({ matches: [{ ...match, date: '2026-12-20' }] });
		expect(h.reads).toHaveLength(0);
		expect(h.delays()).toEqual([]);
	});

	it('開賽前打開，計時到表定開賽的那一毫秒才讀', () => {
		const h = createHarness({ nowMs: startMs - 32_123 });
		expect(h.delays()).toEqual([32_123]);
		h.advance(32_122);
		expect(h.reads).toHaveLength(0);
		h.advance(1);
		expect(h.reads).toHaveLength(1);
		expect(h.delays()).toEqual([]);
	});

	it('女子組查不到男子組同編號的比分', async () => {
		const h = createHarness();
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.state.of('men', 351)).toEqual(score(8));
		expect(h.state.of('women', 351)).toBeUndefined();
	});
});

describe('讀取、計時與事件交錯', () => {
	it.each<[string, (h: ReturnType<typeof createHarness>) => void]>([
		['切到背景', (h) => h.setVisible(false)],
		['離線', (h) => {
			h.setOffline(true);
			h.state.reevaluate();
		}]
	])('讀取途中%s，取消讀取，晚到的回應不改比分也不計時', async (_, interrupt) => {
		const h = createHarness();
		h.reads[0].resolve(response([score(8)]));
		await flush();
		h.advance(15_000);
		interrupt(h);
		expect(h.reads[1].signal.aborted).toBe(true);
		h.reads[1].resolve(response([score(9)]));
		await flush();
		expect(h.reads).toHaveLength(2);
		expect(h.state.of('men', 351)).toEqual(score(8));
		expect(h.delays()).toEqual([]);
	});

	it('讀取途中過了讀取時窗，重新評估會取消讀取，之後不再讀也不計時', async () => {
		const h = createHarness();
		h.advance(5 * 3600_000);
		h.state.reevaluate();
		expect(h.reads).toHaveLength(1);
		expect(h.reads[0].signal.aborted).toBe(true);
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.state.of('men', 351)).toBeUndefined();
		expect(h.delays()).toEqual([]);
	});

	it('讀取途中換來源，舊回應晚到不併入，也不動新一批的計時', async () => {
		const h = createHarness();
		h.stop();
		expect(h.reads[0].signal.aborted).toBe(true);
		expect(h.listeners.size).toBe(0);
		h.state.watch([{ ...match, game_id: 352 }]);
		h.state.reevaluate();
		h.reads[1].resolve(response([score(7, 352)], 30));
		await flush();
		h.advance(1000);
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.state.of('men', 351)).toBeUndefined();
		expect(h.state.of('men', 352)).toEqual(score(7, 352));
		expect(h.delays()).toEqual([29_000]);
	});

	it('讀取途中重新評估，第二次先成功，第一次晚到仍只採用第二次的比分和計時', async () => {
		const h = createHarness();
		h.state.reevaluate();
		expect(h.reads).toHaveLength(2);
		expect(h.reads[0].signal.aborted).toBe(true);
		expect(h.reads[1].signal.aborted).toBe(false);
		h.reads[1].resolve(response([score(9)], 30));
		await flush();
		h.reads[0].resolve(response([score(8)]));
		await flush();
		expect(h.state.of('men', 351)).toEqual(score(9));
		expect(h.delays()).toEqual([30_000]);
	});

	it('前一次取消後先回來，切到背景仍能取消第二次讀取', async () => {
		const h = createHarness();
		h.state.reevaluate();
		h.reads[0].reject(new Error('已取消'));
		await flush();
		expect(h.delays()).toEqual([]);
		h.setVisible(false);
		expect(h.reads[1].signal.aborted).toBe(true);
	});

	it('收到不用再讀之後，先前取消的計時回呼和可見性事件晚到也不再讀', async () => {
		const h = createHarness();
		h.reads[0].resolve(response([score(8)]));
		await flush();
		const [timer] = h.timers.values();
		h.state.reevaluate();
		expect(h.delays()).toEqual([]);
		h.reads[1].resolve(response([score(9)], null));
		await flush();
		timer.cb();
		h.setVisible(true);
		expect(h.reads).toHaveLength(2);
		expect(h.delays()).toEqual([]);
		expect(h.state.of('men', 351)).toEqual(score(9));
	});

	it('離開頁面後移除監聽，晚到的回應不改比分，重新評估也不再讀', async () => {
		const h = createHarness();
		h.stop();
		expect(h.listeners.size).toBe(0);
		expect(h.reads[0].signal.aborted).toBe(true);
		h.reads[0].resolve(response([score(8)]));
		await flush();
		h.state.reevaluate();
		h.setVisible(true);
		h.advance(60_000);
		expect(h.reads).toHaveLength(1);
		expect(h.state.of('men', 351)).toBeUndefined();
		expect(h.delays()).toEqual([]);
	});
});
