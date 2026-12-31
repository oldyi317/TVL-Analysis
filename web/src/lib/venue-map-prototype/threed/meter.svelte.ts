// 量測讀數：每一版一份
export const MOVE_MS = 800;

type Move = { frames: number; fps: number; worst: number; ms: number };

function summarize(deltas: number[]): Move {
	const ms = deltas.reduce((s, d) => s + d, 0);
	return {
		frames: deltas.length,
		ms,
		fps: ms ? (deltas.length * 1000) / ms : 0,
		worst: deltas.length ? Math.max(...deltas) : 0
	};
}

// CSS 版：用 requestAnimationFrame 量過渡期間主執行緒的格數
export function watchFrames(duration: number, done: (deltas: number[]) => void): () => void {
	const deltas: number[] = [];
	const start = performance.now();
	let prev = start;
	let id = requestAnimationFrame(function step(now) {
		deltas.push(Math.max(0, now - prev));
		prev = now;
		if (now - start < duration) id = requestAnimationFrame(step);
		else done(deltas);
	});
	return () => cancelAnimationFrame(id);
}

export function createMeter() {
	let mode = $state('');
	let load = $state('尚未載入');
	let first = $state<number | null>(null);
	let last = $state<Move | null>(null);
	let run = $state<Move | null>(null);
	let running = $state(false);
	let startedAt = 0;
	let waiting: ((m: Move) => void)[] = [];
	let drawn: (() => void)[] = [];

	return {
		get mode() {
			return mode;
		},
		set mode(v: string) {
			mode = v;
		},
		get load() {
			return load;
		},
		set load(v: string) {
			load = v;
		},
		get first() {
			return first;
		},
		get last() {
			return last;
		},
		get run() {
			return run;
		},
		get running() {
			return running;
		},
		start() {
			startedAt = performance.now();
			first = null;
		},
		firstDrawn() {
			first = performance.now() - startedAt;
			drawn.splice(0).forEach((f) => f());
		},
		whenDrawn() {
			return new Promise<void>((r) => drawn.push(r));
		},
		moved(deltas: number[]) {
			last = summarize(deltas);
			waiting.splice(0).forEach((f) => f(last!));
		},
		async tenWeeks(step: (i: number) => void) {
			running = true;
			run = null;
			const moves: Move[] = [];
			for (let i = 0; i < 10; i++) {
				const next = new Promise<Move | null>((r) => {
					waiting.push(r);
					setTimeout(() => r(null), 5000);
				});
				step(i);
				const m = await next;
				if (!m) break;
				moves.push(m);
				await new Promise((r) => setTimeout(r, 120));
			}
			const frames = moves.reduce((s, m) => s + m.frames, 0);
			const ms = moves.reduce((s, m) => s + m.ms, 0);
			run = {
				frames,
				ms,
				fps: ms ? (frames * 1000) / ms : 0,
				worst: Math.max(0, ...moves.map((m) => m.worst))
			};
			running = false;
		}
	};
}

export type Meter = ReturnType<typeof createMeter>;
