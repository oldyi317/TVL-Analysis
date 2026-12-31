<script lang="ts">
	// CSS 3D 版（J、M）：疊層做厚度，整個世界的 transform 當鏡頭
	import { onMount, untrack } from 'svelte';
	import { fit, type VenueModel } from '../model.svelte.js';
	import { mapDots, type Picking } from './dots.js';
	import Pin from './Pin.svelte';
	import { MOVE_MS, watchFrames, type Meter } from './meter.svelte.js';

	let {
		model,
		picking,
		meter,
		height,
		reduced
	}: {
		model: VenueModel;
		picking: Picking;
		meter: Meter;
		height?: number;
		reduced: boolean;
	} = $props();

	// rotateX 的角度；90 減它就是視線與地面的夾角
	const FAR_TILT = 50;
	const NEAR_TILT = 54;
	// 世界照放大後的尺寸排版、鏡頭只縮小不放大，SVG 才不會糊
	const RES = 1.7;
	const HEADING = -10;
	const PERSPECTIVE = 900;
	const LAYERS = 12;
	const STEP = 1.5 * RES;

	let width = $state(0);
	const h = $derived(height ?? (width * 669) / 362);
	const box = $derived(fit(model.outline, width, h));
	const origin = $derived(box({ x: 0, y: 0 }));
	const end = $derived(box({ x: model.outline.projection.width, y: model.outline.projection.height }));
	const bw = $derived(end.x - origin.x);
	const bh = $derived(end.y - origin.y);
	const wb = $derived(bw * RES);
	const hb = $derived(bh * RES);
	const place = $derived(fit(model.outline, wb, hb));

	const camera = $derived.by(() => {
		const all = { x: wb / 2, y: hb / 2, s: 1 / RES, tilt: FAR_TILT, near: false };
		if (model.selected === 'all') return all;
		const pts = model.venues.filter((v) => model.stateOf(v) === 'focus').map((v) => place(v));
		if (!pts.length) return all;
		const xs = pts.map((p) => p.x);
		const ys = pts.map((p) => p.y);
		const dx = (Math.max(...xs) - Math.min(...xs)) / RES;
		const dy =
			((Math.max(...ys) - Math.min(...ys)) / RES) * Math.cos((NEAR_TILT * Math.PI) / 180);
		const zoom = Math.max(1, Math.min(RES, (width * 0.65) / (dx || 1), (h * 0.65) / (dy || 1)));
		return {
			x: (Math.max(...xs) + Math.min(...xs)) / 2,
			y: (Math.max(...ys) + Math.min(...ys)) / 2,
			s: zoom / RES,
			tilt: NEAR_TILT,
			near: true
		};
	});
	const dots = $derived(width ? mapDots(model, place, 16 / camera.s) : []);
	const world = $derived(
		`rotateX(${camera.tilt}deg) rotateZ(${HEADING}deg) scale3d(${camera.s},${camera.s},${camera.s}) translate3d(${wb / 2 - camera.x}px,${hb / 2 - camera.y}px,0)`
	);
	// 立起來面向鏡頭；後方（北邊）的標記被透視縮小，放大回來讓點擊範圍不小於 44px
	function upright(x: number, y: number) {
		const rad = Math.PI / 180;
		const depth =
			((x - camera.x) * Math.sin(HEADING * rad) + (y - camera.y) * Math.cos(HEADING * rad)) *
			camera.s *
			Math.sin(camera.tilt * rad);
		const k = (Math.max(1, (PERSPECTIVE - depth) / PERSPECTIVE) * 1.01) / camera.s;
		// 轉正後再朝鏡頭推 16px，否則圓點下半部會插進島面
		return `translateZ(${2 / camera.s}px) rotateZ(${-HEADING}deg) rotateX(${-camera.tilt}deg) translateZ(${16 / camera.s}px) scale3d(${k},${k},${k})`;
	}

	let lastKey = '';
	let stop: (() => void) | undefined;
	$effect(() => {
		if (!width) return;
		const key = String(model.selected);
		untrack(() => {
			if (lastKey && key !== lastKey) {
				stop?.();
				if (reduced) meter.moved([]);
				else stop = watchFrames(MOVE_MS, (deltas) => meter.moved(deltas));
			}
			lastKey = key;
		});
	});

	onMount(() => {
		meter.mode = 'CSS';
		meter.load = '沒有載入套件';
		requestAnimationFrame(() => requestAnimationFrame(() => meter.firstDrawn()));
		return () => stop?.();
	});
</script>

<div
	class="stage"
	data-css3d
	bind:clientWidth={width}
	style="perspective:{PERSPECTIVE}px;{height ? `height:${height}px` : 'aspect-ratio:362 / 669'};--move:{reduced ? 0 : MOVE_MS}ms"
>
	{#if width}
		<div
			class="world"
			style="left:{origin.x - (wb - bw) / 2}px;top:{origin.y - (hb - bh) / 2}px;width:{wb}px;height:{hb}px;transform:{world}"
		>
			<!-- 西北岸的島壁在背面看不到；拉近時往西北投一道影子 -->
			<svg
				class="shadow"
				class:on={camera.near}
				viewBox="0 0 {model.outline.projection.width} {model.outline.projection.height}"
				aria-hidden="true"
				style="transform:translate3d({-12 * RES}px,{-36 * RES}px,{-LAYERS * STEP}px)"
			>
				<path d={model.outline.land} />
			</svg>
			{#each { length: LAYERS } as _, i (i)}
				<svg
					viewBox="0 0 {model.outline.projection.width} {model.outline.projection.height}"
					aria-hidden="true"
					style="transform:translateZ({(i - LAYERS) * STEP}px)"
					class:base={i === 0}
				>
					<path class="side" d={model.outline.land} />
				</svg>
			{/each}
			<svg
				viewBox="0 0 {model.outline.projection.width} {model.outline.projection.height}"
				aria-hidden="true"
			>
				<path class="land" d={model.outline.land} />
				<path class="borders" d={model.outline.borders} />
			</svg>
			{#each dots as d (d.key)}
				<Pin
					dot={d}
					{model}
					{picking}
					side="top"
					stem={camera.near && d.state === 'focus'}
					style="left:{d.x}px;top:{d.y}px;margin:calc(var(--tap) / -2) 0 0 calc(var(--tap) / -2);transform:{upright(d.x, d.y)};transition:transform var(--move) ease-in-out"
				/>
			{/each}
		</div>
	{/if}
</div>

<style>
	.stage {
		position: relative;
		width: 100%;
		overflow: clip;
	}

	.world {
		position: absolute;
		transform-style: preserve-3d;
		transition: transform var(--move) ease-in-out;
		pointer-events: none;
	}

	svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		overflow: visible;
		pointer-events: none;
		stroke-linejoin: round;
	}

	path {
		vector-effect: non-scaling-stroke;
	}

	.shadow {
		fill: var(--text-muted);
		opacity: 0;
		transition: opacity var(--move) ease-in-out;
	}

	.shadow.on {
		opacity: 0.55;
	}

	.side {
		fill: color-mix(in srgb, var(--accent) 45%, var(--text-muted));
	}

	.base .side {
		fill: var(--text-muted);
	}

	.land {
		fill: var(--surface-2);
		stroke: var(--text-muted);
		stroke-width: 1.5px;
	}

	.borders {
		fill: none;
		stroke: var(--line);
		stroke-width: 1.1px;
	}
</style>
