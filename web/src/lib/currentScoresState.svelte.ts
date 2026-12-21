// 頁面端即時比分的讀取：何時讀、多久再讀、失敗重試、何時停，以及把新比分併進舊的。
// 進行中的比分多久沒換新就算停住也在這裡計時（checkStale，與讀取的計時分開）；算法是 currentScores.ts 的 staleAtMs。
// 時鐘、計時器、分頁可見性、連線狀態與讀取本身都經由 CurrentScoresAdapter 傳進來，
// 規則與交錯可以用 currentScoresState.test.ts 的假時鐘與假回應測；改讀取規則先改那個測試。
// adapter 一個方法只包一個瀏覽器原語，刻意不在裡面放判斷：adapter 與兩個 $effect 的接線在
// currentScores.svelte.ts，那裡的程式只有 web/e2e/current-scores.e2e.ts 測得到。
// 「現在該不該讀」是 currentScores.ts 的 readPlan；這裡不用 $effect，也不直接碰 document、fetch 與計時器。
import { untrack } from 'svelte';
import {
	parseCurrentScores,
	readPlan,
	scoreKey,
	staleAtMs,
	type CardMatchInput,
	type CardScore
} from '#lib/currentScores.js';
import type { CurrentScore, CurrentScores } from '#lib/data/types.js';
import type { Group } from '#lib/site.js';

const RETRY_DELAY_MS = 60_000;

type StoredScore = { score: CurrentScore; staleAtMs: number };

export interface CurrentScoresAdapter {
	now(): Date;
	setTimer(cb: () => void, delayMs: number): unknown;
	clearTimer(handle: unknown): void;
	visible(): boolean;
	offline(): boolean;
	onVisibilityChange(cb: () => void): () => void;
	read(signal: AbortSignal): Promise<{ status: number; json(): Promise<unknown> }>;
}

export function createCurrentScoresState(adapter: CurrentScoresAdapter) {
	let scores = $state<Record<string, StoredScore>>({});
	let checkedAtMs = $state(0);
	let staleTimer: unknown;
	let currentSync: (() => void) | undefined;

	function clearStaleTimer() {
		if (staleTimer !== undefined) {
			adapter.clearTimer(staleTimer);
			staleTimer = undefined;
		}
	}

	function checkStale() {
		// watch() 在外層 $effect 裡呼叫 checkStale()；不包 untrack 會讓外層 $effect 追蹤 scores，每次併入回應就重開 watch
		untrack(() => {
			clearStaleTimer();
			if (!adapter.visible()) return;
			const nowMs = adapter.now().getTime();
			checkedAtMs = nowMs;
			let earliest: number | null = null;
			for (const entry of Object.values(scores)) {
				if (entry.score.status !== 'ongoing' || entry.staleAtMs <= nowMs) continue;
				if (earliest === null || entry.staleAtMs < earliest) earliest = entry.staleAtMs;
			}
			if (earliest !== null) {
				staleTimer = adapter.setTimer(() => {
					staleTimer = undefined;
					checkStale();
				}, earliest - nowMs);
			}
		});
	}

	function watch(matches: readonly CardMatchInput[]) {
		let stopped = false;
		let timer: unknown;
		let controller: AbortController | undefined;

		function clearTimer() {
			if (timer !== undefined) {
				adapter.clearTimer(timer);
				timer = undefined;
			}
		}

		function cancelPending() {
			clearTimer();
			controller?.abort();
			controller = undefined;
		}

		function schedule(delayMs: number) {
			clearTimer();
			timer = adapter.setTimer(() => {
				timer = undefined;
				sync();
			}, delayMs);
		}

		async function readScores(signal: AbortSignal): Promise<CurrentScores | null> {
			try {
				const res = await adapter.read(signal);
				if (res.status !== 200) return null;
				const body: unknown = await res.json();
				return parseCurrentScores(body);
			} catch {
				return null;
			}
		}

		// 只由 sync 呼叫，進來之前掛著的計時與讀取都已取消
		async function readOnce() {
			const ctrl = new AbortController();
			controller = ctrl;
			const parsed = await readScores(ctrl.signal);
			if (controller === ctrl) controller = undefined;
			if (ctrl.signal.aborted || stopped) return;
			if (!parsed) {
				schedule(RETRY_DELAY_MS);
				return;
			}
			const receivedAtMs = adapter.now().getTime();
			const next = { ...scores };
			for (const item of parsed.matches) {
				next[scoreKey(item.group, item.game_id)] = {
					score: item,
					staleAtMs: staleAtMs(item.fetched_at, parsed.generated_at, receivedAtMs)
				};
			}
			scores = next;
			if (parsed.next_read_seconds === null) {
				stopped = true;
				cancelPending();
			} else {
				schedule(parsed.next_read_seconds * 1000);
			}
			checkStale();
		}

		function sync() {
			if (stopped || !adapter.visible() || adapter.offline()) {
				cancelPending();
				return;
			}
			cancelPending();
			const plan = readPlan(matches, adapter.now());
			if (plan.kind === 'read') {
				void readOnce();
				return;
			}
			if (plan.kind === 'wait') schedule(plan.delayMs);
		}

		const unlisten = adapter.onVisibilityChange(() => {
			checkStale();
			sync();
		});
		currentSync = sync;
		checkStale();
		return () => {
			cancelPending();
			clearStaleTimer();
			unlisten();
			if (currentSync === sync) currentSync = undefined;
		};
	}

	return {
		of(group: Group, gameId: number): CardScore | undefined {
			const entry = scores[scoreKey(group, gameId)];
			if (!entry) return undefined;
			return { ...entry.score, stale: checkedAtMs >= entry.staleAtMs };
		},
		watch,
		reevaluate() {
			currentSync?.();
		}
	};
}
