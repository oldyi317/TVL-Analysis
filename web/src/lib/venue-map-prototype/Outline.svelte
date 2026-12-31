<script lang="ts">
	import type { Outline } from './model.svelte.js';

	let { outline, border }: { outline: Outline; border: string } = $props();
</script>

<svg
	viewBox="0 0 {outline.projection.width} {outline.projection.height}"
	aria-hidden="true"
	class="b{border}"
>
	<path class="land" d={outline.land} />
	<path class="borders" d={outline.borders} />
</svg>

<style>
	svg {
		display: block;
		width: 100%;
		height: 100%;
		fill: none;
		stroke-linejoin: round;
	}

	path {
		vector-effect: non-scaling-stroke;
	}

	.land {
		fill: var(--surface-2);
		stroke: var(--text-muted);
		stroke-width: 1px;
	}

	.borders {
		stroke: var(--line);
		stroke-width: 0.75px;
	}

	.b2 .borders {
		stroke-width: 1.75px;
	}

	.b3 .borders {
		stroke: var(--text-muted);
		stroke-width: 0.75px;
		stroke-dasharray: 3 3;
	}
</style>
