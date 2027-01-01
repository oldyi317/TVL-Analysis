<script lang="ts">
	import type { MapDot } from '#lib/venueWeeks.js';

	let {
		outline,
		dots,
		onpick
	}: {
		outline: { width: number; height: number; land: string; borders: string };
		dots: readonly MapDot[];
		onpick: (dot: MapDot) => void;
	} = $props();
</script>

<div
	class="venue-map"
	role="group"
	aria-label="場館地圖"
	style:aspect-ratio="{outline.width} / {outline.height}"
>
	<svg viewBox="0 0 {outline.width} {outline.height}" aria-hidden="true" focusable="false">
		<path class="land" d={outline.land} />
		<path class="borders" d={outline.borders} />
	</svg>
	{#each dots as dot (dot.key)}
		<button
			type="button"
			class="dot"
			data-state={dot.state}
			data-kind={dot.kind}
			aria-label={dot.ariaLabel}
			style="left:{dot.x * 100}%;top:{dot.y * 100}%"
			onclick={() => onpick(dot)}
		>
			<span class="mark" aria-hidden="true">
				{#if dot.kind === 'cluster'}{dot.venueNames.length}{/if}
			</span>
		</button>
		{#if dot.label !== null}
			<span
				class="dot-label"
				class:above={dot.y > 0.85}
				style="left:{dot.x * 100}%;top:{dot.y * 100}%;--shift:{-dot.x * 100}%"
				aria-hidden="true"
			>
				{dot.label}
			</span>
		{/if}
	{/each}
</div>

<style>
	.venue-map {
		position: relative;
		inline-size: 100%;
	}

	svg {
		display: block;
		inline-size: 100%;
		block-size: 100%;
	}

	.land {
		fill: var(--surface-2);
	}

	.borders {
		fill: none;
		stroke: var(--line);
		stroke-width: 0.75px;
		vector-effect: non-scaling-stroke;
	}

	.dot {
		position: absolute;
		z-index: 1;
		display: grid;
		place-items: center;
		inline-size: var(--tap);
		block-size: var(--tap);
		margin: 0;
		padding: 0;
		border: 0;
		background: transparent;
		font: inherit;
		transform: translate(-50%, -50%);
		cursor: pointer;
	}

	.dot[data-state='selected'] {
		z-index: 2;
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
		z-index: 3;
		padding: 1px var(--space-1);
		border-radius: var(--radius-sm);
		background: var(--surface);
		color: var(--text);
		font-size: var(--text-sm);
		font-weight: 700;
		line-height: 1.2;
		white-space: nowrap;
		pointer-events: none;
		transform: translate(var(--shift), 0.75rem);
	}

	.dot-label.above {
		transform: translate(var(--shift), calc(-100% - 0.75rem));
	}
</style>
