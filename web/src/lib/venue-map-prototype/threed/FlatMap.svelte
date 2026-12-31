<script lang="ts">
	import Outline from '../Outline.svelte';
	import { fit, type VenueModel } from '../model.svelte.js';
	import { mapDots, type MapDot, type Picking } from './dots.js';
	import Pin from './Pin.svelte';

	// height 不給時照原型 I 的比例，給了就固定高度、圖置中
	let { model, picking, height }: { model: VenueModel; picking: Picking; height?: number } = $props();

	let width = $state(0);
	const h = $derived(height ?? (width * 669) / 362);
	const place = $derived(fit(model.outline, width, h));
	const dots = $derived(width ? mapDots(model, place, 16) : []);

	function labelSide(d: MapDot): 'right' | 'left' | 'bottom' | 'bottom-start' {
		const fracX = d.x / width;
		const neighbor = dots.some(
			(o) => o.key !== d.key && o.x > d.x && o.x - d.x < width * 0.22 && Math.abs(o.y - d.y) < h * 0.08
		);
		if (fracX >= 0.56) return 'left';
		if (fracX < 0.34) return neighbor ? 'bottom-start' : 'right';
		return neighbor ? 'bottom' : 'right';
	}
</script>

<div
	class="map-stage"
	data-flat-map
	bind:clientWidth={width}
	style={height ? `height:${height}px` : 'aspect-ratio:362 / 669'}
>
	<Outline outline={model.outline} border={model.border} />
	{#each dots as d (d.key)}
		<Pin
			dot={d}
			{model}
			{picking}
			side={labelSide(d)}
			style="left:{d.x}px;top:{d.y}px;transform:translate(-50%,-50%)"
		/>
	{/each}
</div>

<style>
	.map-stage {
		position: relative;
		width: 100%;
	}
</style>
