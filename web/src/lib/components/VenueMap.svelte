<script lang="ts">
	import type { MapCamera, MapDot } from '#lib/venueWeeks.js';

	// 圖層照這個倍數畫再縮回來，拉近後線條才不糊；跟鏡頭的倍率上限同值，吃太多記憶體時可以單獨調低
	const RES = 1.7;
	const HEADING_DEG = -10;
	const FAR_TILT_DEG = 50;
	const NEAR_TILT_DEG = 54;
	const PERSPECTIVE_CQI = 682;
	const LAYERS = 12;
	const LAYER_STEP_CQI = 1.93;
	const RAD = Math.PI / 180;
	const SIN_HEADING = Math.sin(HEADING_DEG * RAD);
	const COS_HEADING = Math.cos(HEADING_DEG * RAD);

	let {
		outline,
		dots,
		camera,
		animate,
		onpick
	}: {
		outline: { width: number; height: number; land: string; borders: string };
		dots: readonly MapDot[];
		camera: MapCamera;
		animate: boolean;
		onpick: (dot: MapDot) => void;
	} = $props();

	const uid = $props.id();
	const landId = `${uid}-land`;
	const tiltDeg = $derived(camera.zoom > 1 ? NEAR_TILT_DEG : FAR_TILT_DEG);
	const aspect = $derived(outline.height / outline.width);

	// 圓點在畫面上的位置（地圖寬高各當 1）與補回透視縮小的倍率，照鏡頭算、不量畫面
	function dotMetrics(dot: MapDot): { k: number; shift: number; offstage: boolean } {
		const rad = tiltDeg * RAD;
		const u = (dot.x - camera.x) * camera.zoom;
		const v = (dot.y - camera.y) * camera.zoom * aspect;
		const across = u * COS_HEADING - v * SIN_HEADING;
		const down = u * SIN_HEADING + v * COS_HEADING;
		const depth = 1 - (down * Math.sin(rad) * 100) / PERSPECTIVE_CQI;
		const sx = 0.5 + across / depth;
		const sy = 0.5 + (down * Math.cos(rad)) / depth / aspect;
		return {
			// 多 1% 讓四捨五入之後仍不小於 44px
			k: Math.max(1, depth) * 1.01,
			shift: Math.max(0, Math.min(1, sx)),
			offstage: sx < 0 || sx > 1 || sy < 0 || sy > 1
		};
	}
</script>

<div
	class="venue-map"
	role="group"
	aria-label="場館地圖"
	style:aspect-ratio="{outline.width} / {outline.height}"
	style:--res={RES}
	style:--heading="{HEADING_DEG}deg"
	style:--p="{PERSPECTIVE_CQI}cqi"
>
	<div
		class="world"
		class:animate
		style="--cx:{camera.x};--cy:{camera.y};--zoom:{camera.zoom};--tilt:{tiltDeg}deg"
	>
		{#each { length: LAYERS } as _, i (i)}
			<svg
				viewBox="0 0 {outline.width} {outline.height}"
				aria-hidden="true"
				focusable="false"
				style:transform="translateZ({(i - LAYERS) * LAYER_STEP_CQI}cqi)"
			>
				<use class="side" href="#{landId}" />
			</svg>
		{/each}
		<svg viewBox="0 0 {outline.width} {outline.height}" aria-hidden="true" focusable="false">
			<defs><path id={landId} d={outline.land} /></defs>
			<use class="land" href="#{landId}" />
			<path class="borders" d={outline.borders} />
		</svg>
		{#each dots as dot (dot.key)}
			{@const m = dotMetrics(dot)}
			<button
				type="button"
				class="dot"
				data-state={dot.state}
				data-kind={dot.kind}
				aria-label={dot.ariaLabel}
				tabindex={m.offstage ? -1 : undefined}
				style="left:{dot.x * 100}%;top:{dot.y * 100}%;z-index:{dot.state === 'selected' ? 20000 : Math.round(dot.y * 10000)};--k:{m.k}"
				onclick={() => onpick(dot)}
			>
				<span class="mark" aria-hidden="true">
					{#if dot.kind === 'cluster'}{dot.venueNames.length}{/if}
				</span>
			</button>
			{#if dot.label !== null}
				<span
					class="dot-label"
					style="left:{dot.x * 100}%;top:{dot.y * 100}%;--k:{m.k};--shift:{-m.shift * 100}%"
					aria-hidden="true"
				>
					{dot.label}
				</span>
			{/if}
		{/each}
	</div>
</div>

<style>
	.venue-map {
		position: relative;
		inline-size: 100%;
		overflow: clip;
		container-type: inline-size;
	}

	.world {
		--s: calc(var(--zoom) / var(--res));
		--inv: calc(var(--res) / var(--zoom));
		position: absolute;
		inset: calc((1 - var(--res)) * 50%);
		transform-style: preserve-3d;
		pointer-events: none;
		transform: perspective(var(--p)) rotateX(var(--tilt)) rotateZ(var(--heading))
			scale3d(var(--s), var(--s), var(--s))
			translate(calc((0.5 - var(--cx)) * 100%), calc((0.5 - var(--cy)) * 100%));
	}

	.world.animate,
	.world.animate .dot,
	.world.animate .dot-label {
		transition: transform 800ms ease-in-out;
	}

	.world.animate .borders {
		transition: stroke-width 800ms ease-in-out;
	}

	@media (prefers-reduced-motion: reduce) {
		.world.animate,
		.world.animate .dot,
		.world.animate .dot-label,
		.world.animate .borders {
			transition: none !important;
		}
	}

	svg {
		position: absolute;
		inset: 0;
		display: block;
		inline-size: 100%;
		block-size: 100%;
		overflow: visible;
		stroke-linejoin: round;
	}

	path {
		vector-effect: non-scaling-stroke;
	}

	.side {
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
		stroke-width: calc(0.75px * var(--res) / var(--zoom));
	}

	.dot {
		--push: 16px;
		position: absolute;
		display: grid;
		place-items: center;
		inline-size: var(--tap);
		block-size: var(--tap);
		margin: 0;
		padding: 0;
		border: 0;
		background: transparent;
		font: inherit;
		pointer-events: auto;
		transform: translate(-50%, -50%) rotateZ(calc(-1 * var(--heading))) rotateX(calc(-1 * var(--tilt)))
			scale3d(var(--inv), var(--inv), var(--inv)) translateZ(var(--push)) scale(var(--k));
		cursor: pointer;
	}

	/* 所選的圓點要在其他圓點前面，館名（52px）再在它前面 */
	.dot[data-state='selected'] {
		--push: 48px;
	}

	.dot:focus-visible {
		outline: none;
	}

	.dot:focus-visible .mark {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}

	.dot[data-state='selected']:focus-visible .mark {
		outline-offset: 5px;
	}

	.mark {
		display: grid;
		place-items: center;
		inline-size: 0.75rem;
		block-size: 0.75rem;
		border-radius: var(--radius-full);
		border: 2px solid var(--text);
		background: var(--surface);
	}

	.dot[data-state='dimmed'] .mark {
		inline-size: 0.5rem;
		block-size: 0.5rem;
		border: 0;
		background: var(--text-muted);
	}

	.dot[data-state='selected'] .mark {
		inline-size: 0.75rem;
		block-size: 0.75rem;
		border: 0;
		background: var(--accent);
		box-shadow:
			0 0 0 2px var(--surface),
			0 0 0 4px var(--accent);
	}

	.dot[data-kind='cluster'] .mark {
		inline-size: 1.25rem;
		block-size: 1.25rem;
		border: 0;
		background: var(--text);
		color: var(--surface);
		font-size: 0.75rem;
		font-weight: 700;
		line-height: 1;
	}

	.dot[data-kind='cluster'][data-state='dimmed'] .mark {
		inline-size: 1.25rem;
		block-size: 1.25rem;
		background: var(--text-muted);
		color: var(--surface);
	}

	.dot-label {
		position: absolute;
		z-index: 30000;
		padding: 1px var(--space-1);
		border-radius: var(--radius-sm);
		background: var(--surface);
		color: var(--text);
		font-size: var(--text-sm);
		font-weight: 700;
		line-height: 1.2;
		white-space: nowrap;
		transform-origin: 0 0;
		transform: rotateZ(calc(-1 * var(--heading))) rotateX(calc(-1 * var(--tilt)))
			scale3d(var(--inv), var(--inv), var(--inv)) translateZ(52px) scale(var(--k))
			translate(var(--shift), 0.75rem);
	}
</style>
