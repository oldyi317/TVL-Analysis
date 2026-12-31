<script lang="ts">
	// WebGL 版（K、L）的容器；three 載完前顯示平面圖
	import { onMount, untrack } from 'svelte';
	import type { VenueModel } from '../model.svelte.js';
	import type { Picking } from './dots.js';
	import FlatMap from './FlatMap.svelte';
	import { loadScene } from './load.js';
	import { MOVE_MS, type Meter } from './meter.svelte.js';

	let {
		model,
		picking,
		meter,
		height,
		reduced,
		onfail
	}: {
		model: VenueModel;
		picking: Picking;
		meter: Meter;
		height?: number;
		reduced: boolean;
		onfail: (reason: string) => void;
	} = $props();

	let host: HTMLDivElement;
	let labels: HTMLDivElement;
	let scene = $state.raw<ReturnType<typeof import('./scene.js').createScene>>();

	const points = $derived(
		model.venues.map((v) => ({ no: v.no, x: v.x, y: v.y, label: v.short }))
	);
	const focusNos = $derived(
		model.selected === 'all'
			? null
			: model.venues.filter((v) => model.stateOf(v) === 'focus').map((v) => v.no)
	);

	let lastKey: string | undefined;
	$effect(() => {
		const s = scene;
		if (!s) return;
		const key = String(model.selected);
		const pts = points;
		const nos = focusNos;
		untrack(() => {
			s.setVenues(pts, nos);
			if (lastKey === undefined) {
				s.jump();
				s.observe();
				requestAnimationFrame(() => meter.firstDrawn());
			} else if (key !== lastKey) {
				s.move(reduced, (deltas) => meter.moved(deltas));
			} else {
				s.jump();
			}
			lastKey = key;
		});
	});

	onMount(() => {
		let gone = false;
		let made: typeof scene;
		meter.mode = '平面（three 載入中）';
		loadScene()
			.then(({ scene: mod, stats }) => {
				if (gone) return;
				meter.load = stats;
				made = mod.createScene(host, labels, model.outline, MOVE_MS);
				made.canvas.addEventListener('webglcontextlost', () => !gone && onfail('WebGL 內容遺失'));
				meter.mode = 'WebGL 2';
				scene = made;
			})
			.catch((e) => {
				console.warn(e);
				if (!gone) onfail('three 載入或建立失敗');
			});
		return () => {
			gone = true;
			made?.destroy();
		};
	});
</script>

<div class="wrap" style={height ? `height:${height}px` : 'aspect-ratio:362 / 669'}>
	<div class="host" bind:this={host} data-gl>
		<div class="labels" bind:this={labels} aria-hidden="true"></div>
	</div>
	{#if !scene}
		<div class="flat"><FlatMap {model} {picking} {height} /></div>
	{/if}
</div>

<style>
	.wrap {
		position: relative;
		width: 100%;
	}

	.host,
	.flat,
	.labels {
		position: absolute;
		inset: 0;
	}

	.host {
		overflow: clip;
	}

	.host :global(canvas) {
		display: block;
	}

	.labels {
		pointer-events: none;
	}

	.labels :global(.gl-label) {
		position: absolute;
		left: 0;
		top: 0;
		white-space: nowrap;
		padding: 1px 6px;
		border-radius: var(--radius-sm);
		background: color-mix(in srgb, var(--surface) 92%, transparent);
		border: 1px solid var(--line);
		color: var(--text);
		font-size: var(--text-sm);
		font-weight: 700;
	}
</style>
