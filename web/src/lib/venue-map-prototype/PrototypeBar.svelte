<script lang="ts">
	import { ROUND2 } from './round2-registry.js';
	import { gzipSizes } from './sizes.svelte.js';
	import { VARIANTS, type Variant, type VenueModel } from './model.svelte.js';

	let { model }: { model: VenueModel } = $props();

	const keys = Object.keys(VARIANTS) as Variant[];
	const sizes = gzipSizes(() => model.outline);
	const round2 = $derived(ROUND2[model.variant]);

	function cycle(delta: number) {
		const next = keys[(keys.indexOf(model.variant) + delta + keys.length) % keys.length];
		model.setParam('variant', next);
	}

	function onkeydown(event: KeyboardEvent) {
		if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
		const target = event.target as HTMLElement;
		if (target.closest('input, select, textarea, [contenteditable]')) return;
		if (event.key === 'ArrowLeft') cycle(-1);
		if (event.key === 'ArrowRight') cycle(1);
	}
</script>

<svelte:window {onkeydown} />

<div class="spacer"></div>
<aside class="bar" aria-label="原型切換列">
	<div class="row">
		<button type="button" aria-label="上一版" onclick={() => cycle(-1)}>←</button>
		<strong>{model.variant}　{round2 ? `${round2.author}：${round2.label}` : VARIANTS[model.variant]}</strong>
		<button type="button" aria-label="下一版" onclick={() => cycle(1)}>→</button>
	</div>
	<p>
		選到 {model.selected === 'all' ? '整季' : `第 ${model.selected} 週`}・焦點週 {model.focusWeek ?? '無'}・今天 {model.today}・{model.venues.length} 館・對不到 {model.unmatched.length} 場
	</p>
	<details>
		<summary>旋鈕</summary>
		<div class="knobs">
			<label>簡化
				<select value={model.simplify} onchange={(e) => model.setParam('simplify', e.currentTarget.value)}>
					{#each ['300', '600', '1200'] as s (s)}<option value={s}>{s} m</option>{/each}
				</select>
				<span>gzip {sizes.value} B</span>
			</label>
			<label>界線
				<select value={model.border} onchange={(e) => model.setParam('border', e.currentTarget.value)}>
					<option value="1">極細淡線</option><option value="2">稍粗</option><option value="3">虛線</option>
				</select>
			</label>
			<label>週標籤
				<select value={model.wklabel} onchange={(e) => model.setParam('wklabel', e.currentTarget.value)}>
					<option value="1">第 N 週</option><option value="2">帶階段名</option><option value="3">帶日期</option>
				</select>
			</label>
			<label>今天
				<input type="date" value={model.todayParam} onchange={(e) => model.setParam('today', e.currentTarget.value)} />
			</label>
			<label>
				<input type="checkbox" checked={model.empty} onchange={(e) => model.setParam('empty', e.currentTarget.checked ? '1' : '')} />
				沒有場館資料
			</label>
		</div>
	</details>
</aside>

<style>
	.spacer {
		height: 9rem;
	}

	.bar {
		position: fixed;
		z-index: 30;
		bottom: calc(var(--tabbar-h) + var(--safe-bottom) + var(--space-2));
		left: 50%;
		translate: -50%;
		width: min(23rem, calc(100% - 1rem));
		max-height: 70dvh;
		overflow-y: auto;
		padding: var(--space-1) var(--space-3);
		background: var(--text);
		color: var(--bg);
		border: 2px dashed var(--warn);
		border-radius: var(--radius-md);
		font-size: var(--text-sm);
	}

	.row {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}

	button {
		width: var(--tap);
		height: var(--tap);
		border: 0;
		background: none;
		color: inherit;
		font-size: var(--text-xl);
		cursor: pointer;
	}

	p {
		margin: 0;
	}

	summary {
		min-height: 2rem;
		cursor: pointer;
	}

	.knobs {
		display: grid;
		gap: var(--space-2);
		padding-block-end: var(--space-2);
	}

	label {
		display: flex;
		align-items: center;
		gap: var(--space-2);
	}

	select,
	input[type='date'] {
		min-height: 2.25rem;
		font-size: var(--text-md);
	}

	@media (min-width: 64rem) {
		.bar {
			bottom: var(--space-4);
		}
	}
</style>
