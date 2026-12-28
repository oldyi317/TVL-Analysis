// 頁面端 service worker 的換版、連線探測、預存狀態；瀏覽器操作全部經由 ServiceWorkerAdapter 傳進來，
// 規則與順序可以用 serviceWorkerState.test.ts 的假 adapter 測。
// adapter 一個方法只包一個瀏覽器原語，刻意不在裡面放判斷：adapter 裡的程式只有 e2e 測得到（真瀏覽器的 adapter 在 serviceWorker.svelte.ts）。
// 新版通知的兩條路徑（updatefound 與直接看 reg.installing）、啟動時已在等候的新版、controllerchange 第一次與之後的差別都留在這裡。
// 這裡不能出現 service worker 的腳本檔名：註冊網址只放在 serviceWorker.svelte.ts 裡 removing 的分支，
// 自我移除版建置時才會整段去掉（scripts/verify-sw-removal.sh 檢查）。

import { countsAsReopen, type WorkerMessage } from '#lib/offline.js';

type WorkerLike = {
	readonly state: ServiceWorkerState;
	postMessage(message: unknown): void;
	addEventListener(type: 'statechange', listener: () => void): void;
};

type RegistrationLike = {
	readonly installing: WorkerLike | null;
	readonly waiting: WorkerLike | null;
	update(): Promise<unknown>;
	addEventListener(type: 'updatefound', listener: () => void): void;
};

export interface ServiceWorkerAdapter {
	now(): number;
	supported(): boolean;
	isStandalone(): boolean;
	visible(): boolean;
	listen(type: 'online' | 'offline' | 'visibilitychange', cb: () => void): void;
	probe(): Promise<unknown>;
	setTimer(cb: () => void, ms: number): number;
	clearTimer(id: number | undefined): void;
	controller(): Pick<WorkerLike, 'postMessage'> | null;
	onControllerChange(cb: () => void): void;
	// 自我移除版沒有這個方法：殼在建置時依 removing 拿掉整段註冊
	register?: () => Promise<RegistrationLike | undefined>;
	requestSync(message: WorkerMessage, onReply: (data: { ready?: boolean } | undefined) => void): void;
	seasonPaths(): string[];
	reload(): void;
}

// 連線探測失敗後隔多久再探測；用完之後維持最後一個
const RETRY_MS = [5_000, 15_000, 60_000];

export function createServiceWorkerState(adapter: ServiceWorkerAdapter) {
	// off：dev、不支援 service worker 或註冊失敗；preparing：還沒被接手，或離線資料還沒備好；ready：備好了
	const connection = $state<{ offline: boolean; status: 'off' | 'preparing' | 'ready' }>({
		offline: false,
		status: 'off'
	});

	// 新版的檔案抓完、停在等待狀態，等使用者按更新條
	const update = $state({ ready: false });

	// 還沒被接手時看過的頁，接手後補存
	const pending = new Set<string>();

	function send(message: WorkerMessage) {
		adapter.controller()?.postMessage(message);
	}

	let latestSync = 0;

	function sync() {
		if (!adapter.controller()) return;
		const id = ++latestSync;
		const paths = adapter.isStandalone() ? adapter.seasonPaths() : null;
		const message: WorkerMessage = { type: 'sync', paths };
		adapter.requestSync(message, (data) => {
			if (id === latestSync) connection.status = data?.ready ? 'ready' : 'preparing';
		});
	}

	let registration: RegistrationLike | undefined;
	// 這一頁一開始就有 controller（或已被接手過）：之後 controller 再變就是換版，不是第一次安裝
	let controlled = false;

	function applyUpdate(worker: WorkerLike | null | undefined = registration?.waiting) {
		worker?.postMessage({ type: 'activate' } satisfies WorkerMessage);
	}

	// 離開前的時間；只放記憶體，頁面被系統回收的話重新開啟本來就是全新載入
	let hiddenAt: number | undefined;
	// 還沒結束的「視同重新開啟」檢查有幾輪：這段期間裝好的新版直接換（新版在 update() 回來之前就裝好的情況）
	let pendingReopenChecks = 0;
	let reopenWorker: WorkerLike | null = null;

	// 沒有 controller 時是第一次安裝，不算換版
	function onInstalled(worker: WorkerLike) {
		if (!adapter.controller()) return;
		if (worker === reopenWorker || pendingReopenChecks > 0) return applyUpdate(worker);
		update.ready = true;
	}

	function watch(worker: WorkerLike | null) {
		worker?.addEventListener('statechange', () => {
			if (worker.state === 'installed') onInstalled(worker);
		});
	}

	// registration.update() 不受 HTTP 快取影響（註冊時 updateViaCache: 'none'）；離線等失敗就算了。
	// 視同重新開啟的檢查結束時，記下仍在安裝的新版，等它裝好就換；若安裝失敗或沒找到新版，之後出現的其他新版照常只跳更新條。
	async function checkForUpdate(reopen = false) {
		if (reopen) pendingReopenChecks++;
		await registration?.update().catch(() => {});
		if (!reopen) return;
		pendingReopenChecks--;
		const installing = registration?.installing;
		if (installing) reopenWorker = installing;
	}

	function onControlled() {
		for (const path of pending) send({ type: 'save', path });
		pending.clear();
		sync();
	}

	// 單場頁與球員頁的資料：整頁載入時內嵌在 HTML，要請 service worker 另外存；站內導覽時 service worker 抓資料檔就已經存了
	function rememberPage(path: string, navigationType: string) {
		if (!adapter.supported()) return;
		if (!adapter.controller()) {
			pending.add(path);
			return;
		}
		if (navigationType === 'enter') send({ type: 'save', path });
	}

	let latestCheck = 0;
	let retryTimer: number | undefined;

	// navigator.onLine 在 iOS 上不保證準，直接向自己的站台要 version.json；同時有好幾次探測時以最後發出的為準。
	// 探測失敗後自己再探測，不等事件：機器或網路慢、第一次超過時限的訪客才不會一直停在離線。
	// retries 是這一串已經自己重試了幾次，決定下一次隔多久
	async function probeConnection(retries: number) {
		const id = ++latestCheck;
		adapter.clearTimer(retryTimer);
		let offline = false;
		try {
			await adapter.probe();
		} catch {
			offline = true;
		}
		if (id !== latestCheck) return;
		connection.offline = offline;
		if (!offline) return;
		// 到點時分頁在背景就不探測、也不再排：回到前景那一次會接手
		retryTimer = adapter.setTimer(
			() => {
				if (adapter.visible()) void probeConnection(retries + 1);
			},
			RETRY_MS[Math.min(retries, RETRY_MS.length - 1)]
		);
	}

	// 由事件觸發（啟動、換頁、online、offline、回到前景）：重試間隔從頭算
	const checkConnection = () => probeConnection(0);

	// 連線判斷不分環境都做；service worker 的範圍與路徑從 base 推導，dev 沒有建置出的 service worker 所以不註冊
	function start() {
		void checkConnection();
		adapter.listen('online', () => void checkConnection());
		adapter.listen('offline', () => {
			connection.offline = true;
			void checkConnection();
		});
		// iPhone 的獨立視窗從背景回來不會重新載入：回到前景就是下一次開啟，離線資料在背景時被清掉或上一輪沒抓完都在這時補
		adapter.listen('visibilitychange', () => {
			if (!adapter.visible()) {
				hiddenAt = adapter.now();
				return;
			}
			void checkConnection();
			if (!adapter.supported()) return;
			sync();
			const reopen = countsAsReopen(adapter.isStandalone(), hiddenAt === undefined ? 0 : adapter.now() - hiddenAt);
			hiddenAt = undefined;
			if (reopen && update.ready) applyUpdate();
			void checkForUpdate(reopen);
		});
		if (!adapter.register || !adapter.supported()) return;
		connection.status = 'preparing';
		controlled = adapter.controller() !== null;
		adapter.onControllerChange(() => {
			if (controlled) return adapter.reload();
			controlled = true;
			onControlled();
		});
		const markOff = () => {
			connection.status = 'off';
		};
		adapter.register().then(
			(reg) => {
				// Playwright 擋 service worker 時 register 不丟錯、也不給註冊物件：當成註冊失敗
				if (!reg) return markOff();
				registration = reg;
				reg.addEventListener('updatefound', () => watch(reg.installing));
				watch(reg.installing);
				if (reg.waiting) onInstalled(reg.waiting);
				void checkForUpdate();
				sync();
			},
			markOff
		);
	}

	return { connection, update, applyUpdate, rememberPage, checkConnection, start };
}
