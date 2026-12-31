<script lang="ts">
	import type { Meter } from './meter.svelte.js';

	let {
		meter,
		reduced,
		disabled,
		onrun
	}: { meter: Meter; reduced: string; disabled: boolean; onrun: () => void } = $props();
</script>

<div class="readout" data-readout>
	<p>量測讀數（原型用）</p>
	<dl>
		<dt>畫法</dt>
		<dd data-r="mode">{meter.mode}</dd>
		<dt>減少動態</dt>
		<dd data-r="rm">{reduced}</dd>
		<dt>three 載入</dt>
		<dd data-r="load">{meter.load}</dd>
		<dt>第一格</dt>
		<dd data-r="first">{meter.first === null ? '—' : `${meter.first.toFixed(0)} ms`}</dd>
		<dt>最近一次鏡頭移動</dt>
		<dd data-r="last">
			{meter.last
				? `${meter.last.frames} 格・平均 ${meter.last.fps.toFixed(1)} 格/秒・最慢 ${meter.last.worst.toFixed(1)} ms`
				: '—'}
		</dd>
		<dt>連切 10 週</dt>
		<dd data-r="run">
			{meter.running
				? '進行中…'
				: meter.run
					? `${meter.run.frames} 格・平均 ${meter.run.fps.toFixed(1)} 格/秒・最慢 ${meter.run.worst.toFixed(1)} ms`
					: '—'}
		</dd>
	</dl>
	<button type="button" onclick={onrun} disabled={disabled || meter.running}>連切 10 週</button>
</div>

<style>
	.readout {
		margin-block-start: var(--space-3);
		padding: var(--space-3);
		border: 2px dashed var(--text-muted);
		font-family: ui-monospace, monospace;
		font-size: var(--text-sm);
		display: grid;
		gap: var(--space-2);
	}

	p,
	dl,
	dd {
		margin: 0;
	}

	dl {
		display: grid;
		grid-template-columns: auto minmax(0, 1fr);
		gap: 2px var(--space-2);
	}

	dd {
		overflow-wrap: anywhere;
	}

	button {
		min-block-size: var(--tap);
		border: 2px dashed var(--text-muted);
		background: var(--surface);
		color: var(--text);
		font: inherit;
		cursor: pointer;
	}

	button:disabled {
		opacity: 0.5;
	}
</style>
