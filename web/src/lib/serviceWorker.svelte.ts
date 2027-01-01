import { dev } from '$app/env';
import { resolve } from '$app/paths';
import { seasonPagePaths } from '#lib/links.js';
import { createServiceWorkerState } from '#lib/serviceWorkerState.svelte.js';
import { currentSeason, matchEntries, playerEntries } from '#lib/site.js';

// 建置時 VITE_SW_REMOVE=1 是自我移除版（docs/ops/service-worker.md）：頁面不註冊、不使用 service worker，否則會把它裝回去
const removing = import.meta.env.VITE_SW_REMOVE === '1';

// iOS 另有非標準的 navigator.standalone，兩個都看
export function isStandalone(): boolean {
	const ios = (navigator as Navigator & { standalone?: boolean }).standalone === true;
	return ios || matchMedia('(display-mode: standalone)').matches;
}

export const {
	connection,
	update,
	applyUpdate,
	rememberPage,
	checkConnection,
	start: startServiceWorker
} = createServiceWorkerState({
	now: () => Date.now(),
	supported: () => !removing && !dev && 'serviceWorker' in navigator,
	isStandalone,
	visible: () => document.visibilityState === 'visible',
	listen(type, cb) {
		if (type === 'visibilitychange') document.addEventListener(type, cb);
		else window.addEventListener(type, cb);
	},
	probe: () => fetch(`${resolve('/')}_app/version.json`, { cache: 'no-store', signal: AbortSignal.timeout(5000) }),
	setTimer: (cb, ms) => window.setTimeout(cb, ms),
	clearTimer: (id) => window.clearTimeout(id),
	controller: () => navigator.serviceWorker.controller,
	onControllerChange: (cb) => navigator.serviceWorker.addEventListener('controllerchange', cb),
	// 建置時用 removing 選擇分支，自我移除版就能剔除整段註冊程式（scripts/verify-sw-removal.sh 會檢查）
	register: removing
		? undefined
		: () => {
				const scope = resolve('/');
				return navigator.serviceWorker.register(`${scope}service-worker.js`, {
					scope,
					type: 'module',
					updateViaCache: 'none'
				});
			},
	requestSync(message, onReply) {
		const { port1, port2 } = new MessageChannel();
		port1.onmessage = (event) => onReply(event.data);
		navigator.serviceWorker.controller?.postMessage(message, [port2]);
	},
	seasonPaths: () => seasonPagePaths(currentSeason.name, matchEntries(), playerEntries()),
	reload: () => location.reload()
});
