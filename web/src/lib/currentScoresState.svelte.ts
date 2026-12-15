// 即時比分的輪詢與合併規則，透過 CurrentScoresAdapter 讀取比分與取得瀏覽器狀態。
import { parseCurrentScores, readPlan, scoreKey, type CardMatchInput } from '#lib/currentScores.js';
import type { CurrentScore, CurrentScores } from '#lib/data/types.js';
import type { Group } from '#lib/site.js';

const RETRY_DELAY_MS = 60_000;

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
	let scores = $state<Record<string, CurrentScore>>({});
	let currentSync: (() => void) | undefined;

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

		async function readOnce() {
			controller?.abort();
			const ctrl = new AbortController();
			controller = ctrl;
			const parsed = await readScores(ctrl.signal);
			if (controller === ctrl) controller = undefined;
			if (ctrl.signal.aborted || stopped) return;
			if (!parsed) {
				schedule(RETRY_DELAY_MS);
				return;
			}
			const next = { ...scores };
			for (const item of parsed.matches) {
				next[scoreKey(item.group, item.game_id)] = item;
			}
			scores = next;
			if (parsed.next_read_seconds === null) {
				stopped = true;
				cancelPending();
				return;
			}
			schedule(parsed.next_read_seconds * 1000);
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

		const unlisten = adapter.onVisibilityChange(sync);
		currentSync = sync;
		return () => {
			cancelPending();
			unlisten();
			if (currentSync === sync) currentSync = undefined;
		};
	}

	return {
		of(group: Group, gameId: number): CurrentScore | undefined {
			return scores[scoreKey(group, gameId)];
		},
		watch,
		reevaluate() {
			currentSync?.();
		}
	};
}
