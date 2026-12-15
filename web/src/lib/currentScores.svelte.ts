import type { CardMatchInput } from '#lib/currentScores.js';
import { createCurrentScoresState } from '#lib/currentScoresState.svelte.js';
import type { CurrentScore } from '#lib/data/types.js';
import { SCORE_URL } from '#lib/scoreService.js';
import { connection } from '#lib/serviceWorker.svelte.js';
import type { Group } from '#lib/site.js';

export function createCurrentScores(
	getSource: () => { group: Group; matches: readonly CardMatchInput[] }
) {
	const state = createCurrentScoresState({
		now: () => new Date(),
		setTimer: (cb, delayMs) => setTimeout(cb, delayMs),
		clearTimer: (handle) => clearTimeout(handle as ReturnType<typeof setTimeout>),
		visible: () => document.visibilityState === 'visible',
		// 沿用 serviceWorkerState 的連線狀態（navigator.onLine 在 iOS 與隔離測試網卡不可靠）
		offline: () => connection.offline,
		onVisibilityChange(cb) {
			document.addEventListener('visibilitychange', cb);
			return () => document.removeEventListener('visibilitychange', cb);
		},
		// 單純的 GET，不加自訂標頭以免多出預檢請求
		read: (signal) => fetch(`${SCORE_URL}/scores`, { signal })
	});

	$effect(() => {
		const stop = state.watch(getSource().matches);
		$effect(() => {
			void connection.offline;
			state.reevaluate();
		});
		return stop;
	});

	return {
		of(gameId: number): CurrentScore | undefined {
			return state.of(getSource().group, gameId);
		}
	};
}
