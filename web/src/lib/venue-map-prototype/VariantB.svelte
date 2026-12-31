<script lang="ts">
	import { tick } from 'svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import { sectionLink } from '#lib/links.js';
	import Outline from './Outline.svelte';
	import VenueDot from './VenueDot.svelte';
	import { fit, type VenueModel } from './model.svelte.js';

	let { model, season }: { model: VenueModel; season: string } = $props();

	let width = $state(0);
	let openNo = $state<number | null>(null);
	const rows: Record<number, HTMLElement> = {};

	const height = $derived(
		width ? (width * model.outline.projection.height) / model.outline.projection.width : 0
	);
	const place = $derived(fit(model.outline, width, height));
	const isFocus = (weeks: number[]) => model.focusWeek !== null && weeks.includes(model.focusWeek);
	// 由北到南；焦點週的館排最上面
	const list = $derived(
		[...model.venues].sort(
			(a, b) => Number(isFocus(b.weeks)) - Number(isFocus(a.weeks)) || b.lat - a.lat
		)
	);

	async function fromDot(no: number) {
		openNo = no;
		await tick();
		rows[no]?.scrollIntoView({ block: 'nearest' });
	}
</script>

<section aria-labelledby="h-venues" data-venue-proto="B">
	<div class="section-head"><h2 id="h-venues">本季場館</h2></div>
	{#if !model.venues.length}
		<EmptyState title="尚無場館資料" hint="賽事排定場館後就會出現" />
	{:else}
		<div class="card">
			<label>
				比賽週
				<select
					value={String(model.selected)}
					onchange={(e) => (model.selected = e.currentTarget.value === 'all' ? 'all' : Number(e.currentTarget.value))}
				>
					<option value="all">整季</option>
					{#each model.weeks as week (week)}
						<option value={String(week)}>{model.weekLabel(week)}</option>
					{/each}
				</select>
			</label>
			<div class="split">
				<div class="mapcol">
					<div class="map" bind:clientWidth={width} style="height:{height}px">
						<Outline outline={model.outline} border={model.border} />
						{#if width}
							{#each model.venues as v (v.no)}
								<VenueDot
									{...place(v)}
									state={model.stateOf(v)}
									name={v.name}
									active={openNo === v.no}
									onclick={() => fromDot(v.no)}
								/>
							{/each}
						{/if}
					</div>
				</div>
				<ul class="list">
					{#each list as v (v.no)}
						<li class={model.stateOf(v)} bind:this={rows[v.no]}>
							<button
								type="button"
								aria-expanded={openNo === v.no}
								onclick={() => (openNo = openNo === v.no ? null : v.no)}
							>
								<span class="name">{v.name}</span>
								{#if isFocus(v.weeks)}<span class="tag">焦點週</span>{/if}
								<span class="muted">{v.county}・第 {v.weeks.join('、')} 週</span>
							</button>
							{#if openNo === v.no}
								<div class="detail">
									<ul>
										{#each v.weeks as week (week)}
											<li class:on={model.selected === week}>{model.weekLabel(week)}・{v.matches.filter((m) => m.week === week).length} 場</li>
										{/each}
									</ul>
									<a href={sectionLink({ season, group: v.matches[0].home.group }, 'matches', { date: v.matches[0].date })}>全部賽事</a>
									<a href={v.mapUrl} target="_blank" rel="noopener">在地圖 App 開啟</a>
								</div>
							{/if}
						</li>
					{/each}
					{#each model.unmatched as m (m.game_id)}
						<li class="raw">{m.venue}<span class="muted">第 {m.week} 週</span></li>
					{/each}
				</ul>
			</div>
		</div>
	{/if}
</section>

<style>
	label {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		margin-block-end: var(--space-3);
		font-weight: 700;
	}

	select {
		min-height: var(--tap);
		padding-inline: var(--space-3);
		font: inherit;
		color: var(--text);
		background: var(--surface);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
	}

	.split {
		display: grid;
		grid-template-columns: 8.75rem minmax(0, 1fr);
		gap: var(--space-3);
		align-items: start;
	}

	.mapcol {
		position: sticky;
		top: calc(var(--shell-top) + var(--space-2));
	}

	.map {
		position: relative;
	}

	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.list > li {
		border-block-end: 1px solid var(--line);
	}

	.list > li.focus {
		background: var(--accent-tint);
		border-radius: var(--radius-md);
	}

	.list > li.dim .name {
		color: var(--text-muted);
		font-weight: 400;
	}

	button {
		display: grid;
		justify-items: start;
		width: 100%;
		min-height: var(--tap);
		padding: var(--space-2);
		border: 0;
		background: none;
		color: var(--text);
		font: inherit;
		text-align: start;
		cursor: pointer;
	}

	.name {
		font-weight: 700;
	}

	.muted {
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.tag {
		background: var(--surface);
	}

	.detail {
		padding: 0 var(--space-2) var(--space-2);
	}

	.detail a {
		display: flex;
		align-items: center;
		min-height: var(--tap);
	}

	.on {
		font-weight: 700;
	}

	.raw {
		display: grid;
		padding: var(--space-2);
	}

	@media (min-width: 64rem) {
		.split {
			grid-template-columns: 18rem minmax(0, 1fr);
			gap: var(--space-6);
		}
	}
</style>
