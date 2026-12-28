import { describe, expect, it } from 'vitest';
import { AWAY_LIMIT_MS, type WorkerMessage } from './offline.js';
import { createServiceWorkerState, type ServiceWorkerAdapter } from './serviceWorkerState.svelte.js';

type Deferred<T> = {
	promise: Promise<T>;
	resolve: (value: T) => void;
	reject: (reason?: unknown) => void;
};

function deferred<T = void>(): Deferred<T> {
	let resolve!: (value: T) => void;
	let reject!: (reason?: unknown) => void;
	const promise = new Promise<T>((res, rej) => {
		resolve = res;
		reject = rej;
	});
	return { promise, resolve, reject };
}

const flush = () => new Promise<void>((r) => setTimeout(r, 0));

function fakeWorker(initialState: ServiceWorkerState = 'installing') {
	const listeners: (() => void)[] = [];
	const messages: unknown[] = [];
	const worker = {
		state: initialState,
		messages,
		postMessage(message: unknown) {
			messages.push(message);
		},
		addEventListener(type: 'statechange', listener: () => void) {
			if (type === 'statechange') listeners.push(listener);
		},
		setState(next: ServiceWorkerState) {
			worker.state = next;
			for (const cb of [...listeners]) cb();
		}
	};
	return worker;
}

type FakeWorker = ReturnType<typeof fakeWorker>;

function fakeRegistration() {
	const listeners: (() => void)[] = [];
	const heldUpdates: Deferred<void>[] = [];
	const reg = {
		installing: null as FakeWorker | null,
		waiting: null as FakeWorker | null,
		updateCalls: 0,
		holdUpdate() {
			const d = deferred<void>();
			heldUpdates.push(d);
			return d;
		},
		update(): Promise<unknown> {
			reg.updateCalls++;
			const held = heldUpdates.shift();
			return held ? held.promise : Promise.resolve();
		},
		addEventListener(type: 'updatefound', listener: () => void) {
			if (type === 'updatefound') listeners.push(listener);
		},
		emitUpdateFound() {
			for (const cb of [...listeners]) cb();
		}
	};
	return reg;
}

type HarnessOptions = {
	nowMs?: number;
	supported?: boolean;
	standalone?: boolean;
	visible?: boolean;
	controller?: FakeWorker | null;
	seasonPaths?: string[];
	registerMode?: 'ok' | 'undefined' | 'reject' | 'omitted';
};

function createHarness(opts: HarnessOptions = {}) {
	let nowMs = opts.nowMs ?? 1_000_000;
	let supported = opts.supported ?? true;
	let standalone = opts.standalone ?? false;
	let visible = opts.visible ?? true;
	let currentController: FakeWorker | null = opts.controller === undefined ? fakeWorker('activated') : opts.controller;
	const seasonPaths = opts.seasonPaths ?? ['/2026-27/men/matches/1/', '/2026-27/men/players/2/'];
	const registerMode = opts.registerMode ?? 'ok';

	const reg = fakeRegistration();
	const listeners = new Map<'online' | 'offline' | 'visibilitychange', (() => void)[]>();
	const controllerChangeListeners: (() => void)[] = [];
	const probes: Deferred<void>[] = [];
	const syncCalls: { message: WorkerMessage; reply: (data: { ready?: boolean } | undefined) => void }[] = [];
	const timers: { cb: () => void; ms: number; done: boolean }[] = [];
	let reloadCalls = 0;
	let registerCalls = 0;

	const adapter: ServiceWorkerAdapter = {
		now: () => nowMs,
		supported: () => supported,
		isStandalone: () => standalone,
		visible: () => visible,
		listen(type, cb) {
			const list = listeners.get(type) ?? [];
			list.push(cb);
			listeners.set(type, list);
		},
		probe() {
			const d = deferred<void>();
			probes.push(d);
			return d.promise;
		},
		setTimer(cb, ms) {
			timers.push({ cb, ms, done: false });
			return timers.length - 1;
		},
		clearTimer(id) {
			if (id !== undefined) timers[id].done = true;
		},
		controller: () => currentController,
		onControllerChange(cb) {
			controllerChangeListeners.push(cb);
		},
		requestSync(message, onReply) {
			syncCalls.push({ message, reply: onReply });
		},
		seasonPaths: () => seasonPaths,
		reload() {
			reloadCalls++;
		}
	};

	if (registerMode !== 'omitted') {
		adapter.register = () => {
			registerCalls++;
			if (registerMode === 'undefined') return Promise.resolve(undefined);
			if (registerMode === 'reject') return Promise.reject(new Error('register failed'));
			return Promise.resolve(reg);
		};
	}

	const state = createServiceWorkerState(adapter);

	function emit(type: 'online' | 'offline' | 'visibilitychange') {
		for (const cb of [...(listeners.get(type) ?? [])]) cb();
	}

	function setVisible(next: boolean) {
		visible = next;
		emit('visibilitychange');
	}

	function leaveAndReturn(awayMs: number) {
		setVisible(false);
		nowMs += awayMs;
		setVisible(true);
	}

	function changeController(next: FakeWorker | null) {
		currentController = next;
		for (const cb of [...controllerChangeListeners]) cb();
	}

	return {
		adapter,
		reg,
		state,
		probes,
		syncCalls,
		controllerChangeListeners,
		get reloadCalls() {
			return reloadCalls;
		},
		get registerCalls() {
			return registerCalls;
		},
		get controller() {
			return currentController;
		},
		setSupported(next: boolean) {
			supported = next;
		},
		advance(ms: number) {
			nowMs += ms;
		},
		// 還沒到、也沒被取消的計時器各等多久
		waiting: () => timers.filter((t) => !t.done).map((t) => t.ms),
		runTimers() {
			for (const t of timers.filter((t) => !t.done)) {
				t.done = true;
				t.cb();
			}
		},
		emit,
		setVisible,
		leaveAndReturn,
		changeController
	};
}

describe('createServiceWorkerState', () => {
	it('啟動時已有等候中的新版：跳更新條（update.e2e.ts:40）', async () => {
		const waiting = fakeWorker('installed');
		const h = createHarness();
		h.reg.waiting = waiting;

		h.state.start();
		await flush();

		expect(h.state.update.ready).toBe(true);
		expect(waiting.messages).toEqual([]);
		expect(h.reloadCalls).toBe(0);
	});

	it('新版 installing 時不跳，installed 才跳（update.e2e.ts:54）', async () => {
		const installing = fakeWorker('installing');
		const h = createHarness();
		h.reg.installing = installing;

		h.state.start();
		await flush();
		expect(h.state.update.ready).toBe(false);

		installing.setState('installed');
		expect(h.state.update.ready).toBe(true);
		expect(installing.messages).toEqual([]);
		expect(h.reloadCalls).toBe(0);
	});

	it('新版安裝失敗變 redundant：不跳更新條', async () => {
		const installing = fakeWorker('installing');
		const h = createHarness();
		h.reg.installing = installing;

		h.state.start();
		await flush();
		installing.setState('redundant');

		expect(h.state.update.ready).toBe(false);
		expect(installing.messages).toEqual([]);
	});

	it('沒有 controller 時的第一次安裝不算換版', async () => {
		const installing = fakeWorker('installing');
		const waiting = fakeWorker('installed');
		const h = createHarness({ controller: null });
		h.reg.installing = installing;
		h.reg.waiting = waiting;

		h.state.start();
		await flush();
		installing.setState('installed');

		expect(h.state.update.ready).toBe(false);
		expect(installing.messages).toEqual([]);
		expect(waiting.messages).toEqual([]);
		expect(h.reloadCalls).toBe(0);
	});

	it('不按更新條：沒有送 activate、沒有重新載入（update.e2e.ts:104）', async () => {
		const waiting = fakeWorker('installed');
		const h = createHarness();
		h.reg.waiting = waiting;

		h.state.start();
		await flush();

		expect(h.state.update.ready).toBe(true);
		expect(waiting.messages).toEqual([]);
		expect(h.reloadCalls).toBe(0);

		h.state.applyUpdate();
		expect(waiting.messages).toEqual([{ type: 'activate' }]);
		expect(h.reloadCalls).toBe(0);
	});

	it('controllerchange 第一次補存、同步；之後的每一次重新載入（update.e2e.ts:118）', async () => {
		const h1 = createHarness({ controller: null });
		h1.state.start();
		await flush();
		h1.state.rememberPage('/2026-27/men/matches/1/', 'enter');

		const firstController = fakeWorker('activated');
		h1.changeController(firstController);
		expect(h1.reloadCalls).toBe(0);
		expect(firstController.messages).toEqual([{ type: 'save', path: '/2026-27/men/matches/1/' }]);
		expect(h1.syncCalls).toHaveLength(1);

		h1.changeController(fakeWorker('activated'));
		expect(h1.reloadCalls).toBe(1);
		h1.changeController(fakeWorker('activated'));
		expect(h1.reloadCalls).toBe(2);

		const h2 = createHarness();
		h2.state.start();
		await flush();
		h2.changeController(fakeWorker('activated'));
		expect(h2.reloadCalls).toBe(1);
	});

	it('沒新版：回到前景只檢查一次（update.e2e.ts:172）', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();
		expect(h.reg.updateCalls).toBe(1);

		h.advance(3 * 60 * 60 * 1000);
		expect(h.reg.updateCalls).toBe(1);

		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		await flush();

		expect(h.reg.updateCalls).toBe(2);
		expect(h.state.update.ready).toBe(false);
		expect(h.reloadCalls).toBe(0);
	});

	it('獨立視窗離開超過 30 分鐘，經 updatefound 裝好新版後自動換（update.e2e.ts:209）', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		const pendingUpdate = h.reg.holdUpdate();
		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);

		const next = fakeWorker('installing');
		h.reg.installing = next;
		h.reg.emitUpdateFound();
		pendingUpdate.resolve();
		await flush();

		next.setState('installed');
		expect(next.messages).toEqual([{ type: 'activate' }]);
		expect(h.state.update.ready).toBe(false);

		h.changeController(next);
		expect(h.reloadCalls).toBe(1);
	});

	it('獨立視窗離開超過 30 分鐘，經啟動時直接 watch 裝好新版後自動換（update.e2e.ts:209）', async () => {
		const slowWorker = fakeWorker('installing');
		const h = createHarness({ standalone: true });
		h.reg.installing = slowWorker;

		h.state.start();
		await flush();

		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		await flush();

		slowWorker.setState('installed');
		expect(slowWorker.messages).toEqual([{ type: 'activate' }]);
		expect(h.state.update.ready).toBe(false);
	});

	it('重新開啟時新版在檢查結束前裝好，直接換上', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		const check = h.reg.holdUpdate();
		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		const next = fakeWorker('installing');
		h.reg.installing = next;
		h.reg.emitUpdateFound();
		next.setState('installed');

		expect(next.messages).toEqual([{ type: 'activate' }]);
		expect(h.state.update.ready).toBe(false);
		check.resolve();
		await flush();
	});

	it('重新開啟那輪沒找到新版就收回，之後出現的新版只跳更新條（update.e2e.ts:184）', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		await flush();

		const later = fakeWorker('installing');
		h.reg.installing = later;
		h.reg.emitUpdateFound();
		later.setState('installed');

		expect(h.state.update.ready).toBe(true);
		expect(later.messages).toEqual([]);
		expect(h.reloadCalls).toBe(0);
	});

	it('重新開啟時檢查新版失敗，之後裝好的新版只跳更新條', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		const check = h.reg.holdUpdate();
		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		check.reject(new Error('offline'));
		await flush();

		const later = fakeWorker('installing');
		h.reg.installing = later;
		h.reg.emitUpdateFound();
		later.setState('installed');
		expect(later.messages).toEqual([]);
		expect(h.state.update.ready).toBe(true);
	});

	it('重新開啟後再次收到可見事件，這次找到的新版只跳更新條', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		await flush();
		const check = h.reg.holdUpdate();
		h.setVisible(true);

		const next = fakeWorker('installing');
		h.reg.installing = next;
		h.reg.emitUpdateFound();
		check.resolve();
		await flush();

		next.setState('installed');
		expect(next.messages).toEqual([]);
		expect(h.state.update.ready).toBe(true);
	});

	it('獨立視窗離開剛好 30 分鐘或未滿 30 分鐘：只跳更新條（update.e2e.ts:220）', async () => {
		for (const awayMs of [AWAY_LIMIT_MS - 60_000, AWAY_LIMIT_MS]) {
			const h = createHarness({ standalone: true });
			h.state.start();
			await flush();

			const pendingUpdate = h.reg.holdUpdate();
			h.leaveAndReturn(awayMs);

			const next = fakeWorker('installing');
			h.reg.installing = next;
			h.reg.emitUpdateFound();
			pendingUpdate.resolve();
			await flush();

			next.setState('installed');
			expect(h.state.update.ready).toBe(true);
			expect(next.messages).toEqual([]);
			expect(h.reloadCalls).toBe(0);
		}
	});

	it('瀏覽器分頁離開再久都不自動換（update.e2e.ts:228）', async () => {
		const h = createHarness({ standalone: false });
		h.state.start();
		await flush();

		const pendingUpdate = h.reg.holdUpdate();
		h.leaveAndReturn(5 * 60 * 60 * 1000);

		const next = fakeWorker('installing');
		h.reg.installing = next;
		h.reg.emitUpdateFound();
		pendingUpdate.resolve();
		await flush();

		next.setState('installed');
		expect(h.state.update.ready).toBe(true);
		expect(next.messages).toEqual([]);
		expect(h.reloadCalls).toBe(0);
	});

	it('瀏覽器分頁已有更新條，離開五小時再回來仍等使用者更新', async () => {
		const waiting = fakeWorker('installed');
		const h = createHarness({ standalone: false });
		h.reg.waiting = waiting;

		h.state.start();
		await flush();
		expect(h.state.update.ready).toBe(true);

		h.leaveAndReturn(5 * 60 * 60 * 1000);
		expect(waiting.messages).toEqual([]);
	});

	it('更新條已出現後離開超過 30 分鐘：回來時直接送 activate（update.e2e.ts:239）', async () => {
		const waiting = fakeWorker('installed');
		const h = createHarness({ standalone: true });
		h.reg.waiting = waiting;

		h.state.start();
		await flush();
		expect(h.state.update.ready).toBe(true);

		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);
		expect(waiting.messages).toEqual([{ type: 'activate' }]);
	});

	it('連線探測以最後發出的為準；offline 事件立即設離線再探測', async () => {
		const h = createHarness();
		h.state.start();
		expect(h.probes).toHaveLength(1);

		void h.state.checkConnection();
		expect(h.probes).toHaveLength(2);
		h.probes[1].resolve();
		await flush();
		expect(h.state.connection.offline).toBe(false);

		h.probes[0].reject(new Error('old fail'));
		await flush();
		expect(h.state.connection.offline).toBe(false);

		const pOld = h.state.checkConnection();
		const pNew = h.state.checkConnection();
		h.probes[3].reject(new Error('new fail'));
		await pNew;
		expect(h.state.connection.offline).toBe(true);

		h.probes[2].resolve();
		await pOld;
		expect(h.state.connection.offline).toBe(true);

		const pBack = h.state.checkConnection();
		h.probes[4].resolve();
		await pBack;
		expect(h.state.connection.offline).toBe(false);

		h.emit('offline');
		expect(h.state.connection.offline).toBe(true);
		expect(h.probes).toHaveLength(6);
		h.probes[5].resolve();
		await flush();
		expect(h.state.connection.offline).toBe(false);

		h.emit('online');
		expect(h.probes).toHaveLength(7);
	});

	it('探測失敗後不靠任何事件自己再探測，連得上就收掉離線（#443）', async () => {
		const h = createHarness();
		h.state.start();
		h.probes[0].reject(new Error('timeout'));
		await flush();
		expect(h.state.connection.offline).toBe(true);
		expect(h.waiting()).toEqual([5_000]);

		h.runTimers();
		expect(h.probes).toHaveLength(2);
		h.probes[1].resolve();
		await flush();
		expect(h.state.connection.offline).toBe(false);
		expect(h.waiting()).toEqual([]);
	});

	it('一直連不上：重試間隔 5 秒、15 秒、60 秒，之後維持 60 秒；連上後再斷從 5 秒算起', async () => {
		const h = createHarness();
		h.state.start();
		const waits: number[][] = [];
		for (let i = 0; i < 5; i++) {
			h.probes[i].reject(new Error('down'));
			await flush();
			waits.push(h.waiting());
			h.runTimers();
		}
		expect(waits).toEqual([[5_000], [15_000], [60_000], [60_000], [60_000]]);
		expect(h.state.connection.offline).toBe(true);

		h.probes[5].resolve();
		await flush();
		expect(h.state.connection.offline).toBe(false);

		const again = h.state.checkConnection();
		h.probes[6].reject(new Error('down'));
		await again;
		expect(h.waiting()).toEqual([5_000]);
	});

	it('分頁在背景時不重試；回到前景立刻探測，還是連不上就接著重試', async () => {
		const h = createHarness();
		h.state.start();
		h.probes[0].reject(new Error('down'));
		await flush();
		expect(h.waiting()).toEqual([5_000]);

		h.setVisible(false);
		h.runTimers();
		expect(h.probes).toHaveLength(1);
		expect(h.waiting()).toEqual([]);

		h.emit('offline');
		expect(h.probes).toHaveLength(2);
		h.probes[1].reject(new Error('down'));
		await flush();
		h.runTimers();
		expect(h.probes).toHaveLength(2);

		h.setVisible(true);
		expect(h.probes).toHaveLength(3);
		h.probes[2].reject(new Error('down'));
		await flush();
		expect(h.waiting()).toEqual([5_000]);
		h.runTimers();
		expect(h.probes).toHaveLength(4);
	});

	it('重試等待中又有事件發出探測：原本排的那次取消，被蓋過的探測失敗不排重試，間隔從 5 秒算起', async () => {
		const h = createHarness();
		h.state.start();
		h.probes[0].reject(new Error('down'));
		await flush();
		h.runTimers();
		h.probes[1].reject(new Error('down'));
		await flush();
		expect(h.waiting()).toEqual([15_000]);

		h.emit('online');
		expect(h.waiting()).toEqual([]);
		void h.state.checkConnection();
		h.probes[2].reject(new Error('superseded'));
		await flush();
		expect(h.waiting()).toEqual([]);

		h.probes[3].reject(new Error('down'));
		await flush();
		expect(h.waiting()).toEqual([5_000]);
	});

	it('接管前 rememberPage 的頁面接管後補存；已接管時只有 enter 才送 save', async () => {
		const h = createHarness({ controller: null });
		h.state.start();
		await flush();

		h.state.rememberPage('/2026-27/men/matches/1/', 'enter');
		h.state.rememberPage('/2026-27/men/players/2/', 'link');

		const controller = fakeWorker('activated');
		h.changeController(controller);
		expect(controller.messages).toEqual([
			{ type: 'save', path: '/2026-27/men/matches/1/' },
			{ type: 'save', path: '/2026-27/men/players/2/' }
		]);

		h.state.rememberPage('/2026-27/men/matches/3/', 'link');
		h.state.rememberPage('/2026-27/men/matches/4/', 'popstate');
		h.state.rememberPage('/2026-27/men/matches/5/', 'enter');
		expect(controller.messages).toEqual([
			{ type: 'save', path: '/2026-27/men/matches/1/' },
			{ type: 'save', path: '/2026-27/men/players/2/' },
			{ type: 'save', path: '/2026-27/men/matches/5/' }
		]);

		h.setSupported(false);
		h.state.rememberPage('/2026-27/men/matches/6/', 'enter');
		expect(controller.messages).toHaveLength(3);
	});

	it('只有獨立視窗的 sync 帶當季清單，瀏覽器分頁帶 null', async () => {
		const standalone = createHarness({
			standalone: true,
			seasonPaths: ['/2026-27/men/matches/1/']
		});
		standalone.state.start();
		await flush();

		expect(standalone.syncCalls).toHaveLength(1);
		expect(standalone.syncCalls[0].message).toEqual({
			type: 'sync',
			paths: ['/2026-27/men/matches/1/']
		});
		expect(standalone.state.connection.status).toBe('preparing');
		standalone.syncCalls[0].reply({ ready: true });
		expect(standalone.state.connection.status).toBe('ready');
		standalone.syncCalls[0].reply({ ready: false });
		expect(standalone.state.connection.status).toBe('preparing');

		const tab = createHarness({
			standalone: false,
			seasonPaths: ['/2026-27/men/matches/1/']
		});
		tab.state.start();
		await flush();

		expect(tab.syncCalls).toHaveLength(1);
		expect(tab.syncCalls[0].message).toEqual({ type: 'sync', paths: null });
	});

	it('註冊回 undefined 或 reject：狀態設 off', async () => {
		const undef = createHarness({ registerMode: 'undefined' });
		undef.state.start();
		expect(undef.state.connection.status).toBe('preparing');
		await flush();
		expect(undef.state.connection.status).toBe('off');

		const rej = createHarness({ registerMode: 'reject' });
		rej.state.start();
		expect(rej.state.connection.status).toBe('preparing');
		await flush();
		expect(rej.state.connection.status).toBe('off');

		const omitted = createHarness({ registerMode: 'omitted' });
		omitted.state.start();
		await flush();
		expect(omitted.state.connection.status).toBe('off');
		expect(omitted.controllerChangeListeners).toHaveLength(0);
		expect(omitted.probes).toHaveLength(1);

		const unsupported = createHarness({ supported: false });
		unsupported.state.start();
		await flush();
		expect(unsupported.state.connection.status).toBe('off');
		expect(unsupported.registerCalls).toBe(0);
		expect(unsupported.controllerChangeListeners).toHaveLength(0);
		expect(unsupported.probes).toHaveLength(1);
	});

	it('重新開啟後又短暫切回前景，仍會自動換上這輪找到的新版', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		const check1 = h.reg.holdUpdate();
		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);

		const check2 = h.reg.holdUpdate();
		h.leaveAndReturn(60_000);

		const next = fakeWorker('installing');
		h.reg.installing = next;
		h.reg.emitUpdateFound();
		check1.resolve();
		check2.resolve();
		await flush();

		next.setState('installed');
		expect(next.messages).toEqual([{ type: 'activate' }]);
		expect(h.state.update.ready).toBe(false);
	});

	it('重新開啟時找到的新版安裝失敗，之後找到的新版只顯示更新條', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		const check = h.reg.holdUpdate();
		h.leaveAndReturn(AWAY_LIMIT_MS + 60_000);

		const failedWorker = fakeWorker('installing');
		h.reg.installing = failedWorker;
		h.reg.emitUpdateFound();
		check.resolve();
		await flush();

		h.reg.installing = null;
		failedWorker.setState('redundant');

		const laterWorker = fakeWorker('installing');
		h.reg.installing = laterWorker;
		h.reg.emitUpdateFound();
		laterWorker.setState('installed');

		expect(failedWorker.messages).toEqual([]);
		expect(laterWorker.messages).toEqual([]);
		expect(h.state.update.ready).toBe(true);
	});

	it('同步回覆以最後發出的請求為準，較早的回覆晚到仍維持就緒', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		h.leaveAndReturn(10_000);
		expect(h.syncCalls).toHaveLength(2);

		h.syncCalls[1].reply({ ready: true });
		expect(h.state.connection.status).toBe('ready');

		h.syncCalls[0].reply({ ready: false });
		expect(h.state.connection.status).toBe('ready');
	});

	it('已就緒的頁面回到前景後，收到資料未備好的回覆才顯示準備中', async () => {
		const h = createHarness({ standalone: true });
		h.state.start();
		await flush();

		h.syncCalls[0].reply({ ready: true });
		expect(h.state.connection.status).toBe('ready');

		h.leaveAndReturn(10_000);
		expect(h.state.connection.status).toBe('ready');

		h.syncCalls[1].reply({ ready: false });
		expect(h.state.connection.status).toBe('preparing');
	});
});
