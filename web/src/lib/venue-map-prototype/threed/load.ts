// three 只在這裡用動態 import 進來；載入耗時與傳輸量只量第一次
export type SceneModule = typeof import('./scene.js');

let pending: Promise<{ scene: SceneModule; stats: string }> | undefined;

export function loadScene() {
	pending ??= (async () => {
		const before = new Set(performance.getEntriesByType('resource').map((e) => e.name));
		const t0 = performance.now();
		const scene = await import('./scene.js');
		const ms = performance.now() - t0;
		const files = (performance.getEntriesByType('resource') as PerformanceResourceTiming[]).filter(
			(e) => e.startTime >= t0 && !before.has(e.name) && /\.(js|css|ts)(\?|$)/.test(e.name)
		);
		const sum = (key: 'transferSize' | 'encodedBodySize') => files.reduce((s, e) => s + e[key], 0);
		return {
			scene,
			stats: `${ms.toFixed(0)} ms・${files.length} 檔・傳輸 ${sum('transferSize')} B・本體 ${sum('encodedBodySize')} B`
		};
	})();
	pending.catch(() => (pending = undefined));
	return pending;
}

export function hasWebGL2(): boolean {
	const gl = document.createElement('canvas').getContext('webgl2');
	gl?.getExtension('WEBGL_lose_context')?.loseContext();
	return !!gl;
}
