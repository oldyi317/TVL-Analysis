<script lang="ts">
	import Outline from '../Outline.svelte';
	import { fit, type SeasonVenue, type VenueModel } from '../model.svelte.js';

	let { model, venues, onpick }: {
		model: VenueModel;
		venues: SeasonVenue[];
		onpick: (venue: SeasonVenue) => void;
	} = $props();

	let width = $state(0);
	let height = $state(0);
	const columns = $derived(Math.max(1, Math.floor(width / 48)));
	const rows = $derived(Math.max(6, Math.ceil(venues.length / columns)));

	// 每格只放一個編號，按首次到訪順序找離實際座標最近的空格。
	const positions = $derived.by(() => {
		const place = fit(model.outline, width, height);
		const cells = Array.from({ length: columns * rows }, (_, i) => ({
			x: ((i % columns) + 0.5) * width / columns,
			y: (Math.floor(i / columns) + 0.5) * height / rows
		}));
		return venues.map((venue) => {
			const point = place(venue);
			const distance = (cell: typeof point) => Math.hypot(point.x - cell.x, point.y - cell.y);
			cells.sort((a, b) => distance(a) - distance(b));
			const cell = cells.shift()!;
			return { venue, point, cell };
		});
	});
</script>

<div
	class="map"
	bind:clientWidth={width}
	bind:clientHeight={height}
	style:height="calc({rows} * var(--space-7))"
>
	<Outline outline={model.outline} border={model.border} />
	{#if width && height}
		<svg aria-hidden="true">
			{#each positions as { venue, point, cell } (venue.no)}
				<line class={model.stateOf(venue)} x1={cell.x} y1={cell.y} x2={point.x} y2={point.y} />
			{/each}
		</svg>
		{#each positions as { venue, cell }, i (venue.no)}
			<button
				type="button"
				class={model.stateOf(venue)}
				aria-label="{i + 1} 號，{venue.name}，查看賽事"
				style:left="{cell.x}px"
				style:top="{cell.y}px"
				onclick={() => onpick(venue)}
			>
				<span>{i + 1}</span>
			</button>
		{/each}
	{/if}
</div>

<style>
	.map {
		position: relative;
	}

	svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
	}

	line {
		stroke: var(--text-muted);
		stroke-dasharray: 3 2;
	}

	line.focus {
		stroke: var(--accent);
		stroke-width: 2;
		stroke-dasharray: none;
	}

	button {
		position: absolute;
		translate: -50% -50%;
		display: grid;
		place-items: center;
		width: var(--tap);
		height: var(--tap);
		border: 0;
		padding: 0;
		background: none;
		border-radius: var(--radius-full);
		cursor: pointer;
		font: inherit;
	}

	span {
		display: grid;
		place-items: center;
		width: var(--space-6);
		height: var(--space-6);
		border-radius: var(--radius-full);
		background: var(--accent);
		color: var(--on-accent);
		font-weight: var(--weight-num);
	}

	.dim span {
		width: var(--space-5);
		height: var(--space-5);
		background: var(--surface);
		color: var(--text-muted);
		border: 1px solid var(--text-muted);
		font-size: var(--text-sm);
	}

	.focus span, button:hover span {
		outline: 2px solid var(--accent-strong);
		outline-offset: 2px;
	}
</style>
