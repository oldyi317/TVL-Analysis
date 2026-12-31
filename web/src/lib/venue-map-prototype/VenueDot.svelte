<script lang="ts">
	import type { DotState } from './model.svelte.js';

	let {
		x,
		y,
		state,
		name,
		label = '',
		side = 'right',
		count = 1,
		active = false,
		onclick
	}: {
		x: number;
		y: number;
		state: DotState;
		name: string;
		label?: string;
		side?: 'left' | 'right' | 'top' | 'bottom';
		count?: number;
		active?: boolean;
		onclick: () => void;
	} = $props();
</script>

<button
	type="button"
	class="{state} {side}"
	class:active
	class:many={count > 1}
	style="left:{x}px;top:{y}px"
	aria-label={name}
	aria-pressed={active}
	{onclick}
>
	<span class="dot">{count > 1 ? count : ''}</span>
	{#if label}<span class="label">{label}</span>{/if}
</button>

<style>
	button {
		position: absolute;
		width: var(--tap);
		height: var(--tap);
		margin: calc(var(--tap) / -2) 0 0 calc(var(--tap) / -2);
		display: grid;
		place-items: center;
		padding: 0;
		border: 0;
		border-radius: var(--radius-full);
		background: none;
		cursor: pointer;
		z-index: 1;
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

	.focus {
		z-index: 3;
	}

	.focus .dot {
		box-shadow: 0 0 0 5px color-mix(in srgb, var(--accent) 35%, transparent);
	}

	.focus:not(.many) .dot {
		width: 1rem;
		height: 1rem;
	}

	.dim {
		z-index: 0;
	}

	.dim .dot {
		background: var(--surface);
		border-color: var(--text-muted);
		color: var(--text-muted);
	}

	.active {
		z-index: 4;
	}

	.active .dot {
		outline: 3px solid var(--text);
		outline-offset: 1px;
	}

	.label {
		position: absolute;
		top: 50%;
		transform: translateY(-50%);
		left: calc(50% + 0.75rem);
		white-space: nowrap;
		padding: 0 var(--space-1);
		border-radius: var(--radius-sm);
		background: color-mix(in srgb, var(--surface) 88%, transparent);
		color: var(--text);
		font-size: var(--text-sm);
		font-weight: 700;
		pointer-events: none;
	}

	.left .label {
		left: auto;
		right: calc(50% + 0.75rem);
	}

	.top .label,
	.bottom .label {
		left: 50%;
		translate: -50%;
	}

	.top .label {
		top: auto;
		bottom: calc(50% + 0.625rem);
		transform: none;
	}

	.bottom .label {
		top: calc(50% + 0.625rem);
		transform: none;
	}

	.dim .label {
		color: var(--text-muted);
		font-weight: 400;
	}
</style>
