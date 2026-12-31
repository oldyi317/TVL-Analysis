<script lang="ts">
	import type { VenueModel } from '../model.svelte.js';
	import { dotAriaLabel, type MapDot, type Picking } from './dots.js';

	let {
		dot,
		model,
		picking,
		side = 'right',
		stem = false,
		style
	}: {
		dot: MapDot;
		model: VenueModel;
		picking: Picking;
		side?: 'right' | 'left' | 'bottom' | 'bottom-start' | 'top';
		// 立體版的焦點館：圓點架高、下面接一根柱子立在島上
		stem?: boolean;
		style: string;
	} = $props();

	const single = $derived(dot.venues.length === 1);
	const active = $derived(
		single
			? picking.detailNo === dot.venues[0].no
			: picking.clusterNos.length === dot.venues.length &&
					dot.venues.every((v, i) => picking.clusterNos[i] === v.no)
	);
	const showLabel = $derived(single && (dot.state === 'focus' || picking.no === dot.venues[0].no));
</script>

<button
	type="button"
	class="pin {dot.state} side-{side}"
	class:many={!single}
	class:picked={active}
	class:stem
	{style}
	aria-label={dotAriaLabel(dot, model)}
	aria-pressed={active}
	onclick={() => picking.pick(dot)}
>
	<span class="dot">{single ? '' : dot.venues.length}</span>
	{#if showLabel}
		<span class="pin-label">{dot.venues[0].short}</span>
	{/if}
</button>

<style>
	.pin {
		position: absolute;
		width: var(--tap);
		height: var(--tap);
		display: grid;
		place-items: center;
		padding: 0;
		border: 0;
		border-radius: var(--radius-full);
		background: transparent;
		cursor: pointer;
		z-index: 1;
		pointer-events: auto;
	}

	.dot {
		display: grid;
		place-items: center;
		width: 0.75rem;
		height: 0.75rem;
		border-radius: var(--radius-full);
		background: var(--accent);
		border: 2px solid var(--surface);
		box-sizing: content-box;
		color: var(--on-accent);
		font-size: var(--text-sm);
		font-weight: 700;
		line-height: 1;
	}

	.many .dot {
		width: 1.25rem;
		height: 1.25rem;
	}

	.pin.focus {
		z-index: 4;
	}

	.pin.focus .dot {
		width: 0.95rem;
		height: 0.95rem;
		box-shadow: 0 0 0 5px color-mix(in srgb, var(--accent) 32%, transparent);
	}

	.pin.dim {
		z-index: 0;
	}

	.pin.dim .dot {
		background: var(--surface);
		border-color: var(--text-muted);
		color: var(--text-muted);
	}

	.pin.dim:not(.many) .dot {
		width: 0.5rem;
		height: 0.5rem;
		border-width: 1.5px;
	}

	.pin.picked {
		z-index: 5;
	}

	.pin.picked .dot {
		outline: 2px solid var(--text);
		outline-offset: 2px;
	}

	.pin-label {
		position: absolute;
		left: calc(50% + 0.6rem);
		top: 50%;
		transform: translateY(-50%);
		white-space: nowrap;
		padding: 1px 6px;
		border-radius: var(--radius-sm);
		background: color-mix(in srgb, var(--surface) 92%, transparent);
		border: 1px solid var(--line);
		color: var(--text);
		font-size: var(--text-sm);
		font-weight: 700;
		pointer-events: none;
	}

	.stem .dot {
		position: relative;
		top: -30px;
	}

	.pin.stem .pin-label {
		bottom: calc(50% + 0.6rem + 30px);
	}

	.stem .dot {
		width: 1.1rem;
		height: 1.1rem;
		box-shadow: none;
		z-index: 1;
	}

	.stem::before,
	.stem::after {
		content: '';
		position: absolute;
		left: 50%;
		transform: translateX(-50%);
		pointer-events: none;
	}

	/* 底座 */
	.stem::before {
		top: calc(50% - 5px);
		width: 24px;
		height: 10px;
		border-radius: 50%;
		background: color-mix(in srgb, var(--accent) 40%, transparent);
	}

	/* 柱子 */
	.stem::after {
		bottom: 50%;
		width: 6px;
		height: 30px;
		border-radius: 3px;
		background: var(--accent-strong);
	}

	.side-left .pin-label {
		left: auto;
		right: calc(50% + 0.6rem);
	}

	.side-bottom .pin-label {
		left: 50%;
		top: calc(50% + 0.6rem);
		transform: translateX(-50%);
	}

	.side-bottom-start .pin-label {
		left: 0.25rem;
		top: calc(50% + 0.6rem);
		transform: none;
	}

	.side-top .pin-label {
		left: 50%;
		top: auto;
		bottom: calc(50% + 0.6rem);
		transform: translateX(-50%);
	}
</style>
