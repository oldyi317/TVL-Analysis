import {
	nextStartDelayMs,
	parseCurrentScores,
	resolveMatchCard,
	scoreKey,
	type CardMatchInput
} from '#lib/currentScores.js';
import type { CurrentScore, CurrentScores } from '#lib/data/types.js';
import { SCORE_URL } from '#lib/scoreService.js';
import { connection } from '#lib/serviceWorker.svelte.js';
import type { Group } from '#lib/site.js';

const RETRY_DELAY_MS = 60_000;

export function createCurrentScores(
	getSource: () => { group: Group; matches: readonly CardMatchInput[] }
) {
	let scores = $state<Record<string, CurrentScore>>({});

	$effect(() => {
		const { matches } = getSource();
		let stopped = false;
		let timer: ReturnType<typeof setTimeout> | undefined;
		let controller: AbortController | undefined;

		function clearTimer() {
			if (timer !== undefined) {
				clearTimeout(timer);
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
			timer = setTimeout(() => {
				timer = undefined;
				sync();
			}, delayMs);
		}

		async function fetchScores(signal: AbortSignal): Promise<CurrentScores | null> {
			try {
				// 單純的 GET，不加自訂標頭以免多出預檢請求
				const res = await fetch(`${SCORE_URL}/scores`, { signal });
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
			const parsed = await fetchScores(ctrl.signal);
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
			if (stopped || document.visibilityState !== 'visible' || connection.offline) {
				cancelPending();
				return;
			}
			cancelPending();
			const now = new Date();
			if (matches.some((m) => resolveMatchCard(m, undefined, now).shouldRead)) {
				void readOnce();
				return;
			}
			const delay = nextStartDelayMs(matches, now);
			if (delay !== null) schedule(delay);
		}

		document.addEventListener('visibilitychange', sync);
		// 沿用 serviceWorkerState 的連線狀態（navigator.onLine 在 iOS 與隔離測試網卡不可靠）
		$effect(() => {
			void connection.offline;
			sync();
		});

		return () => {
			cancelPending();
			document.removeEventListener('visibilitychange', sync);
		};
	});

	return {
		of(gameId: number): CurrentScore | undefined {
			return scores[scoreKey(getSource().group, gameId)];
		}
	};
}
