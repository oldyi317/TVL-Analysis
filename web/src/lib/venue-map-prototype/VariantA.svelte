<script lang="ts">
	import { detailLink } from '#lib/links.js';
	import Outline from './Outline.svelte';
	import VenueDot from './VenueDot.svelte';
	import { fit, shortDate, type SeasonVenue, type VenueModel } from './model.svelte.js';

	let { model, season }: { model: VenueModel; season: string } = $props();

	const HEIGHT = 400;
	let width = $state(0);
	let chips = $state<HTMLElement>();
	// 使用者點過的那一群（館的編號）與群裡選中的館
	let groupNos = $state<number[]>([]);
	let pickedNo = $state<number | null>(null);

	const place = $derived(fit(model.outline, width, HEIGHT));
	const clusters = $derived.by(() => {
		const out: { x: number; y: number; venues: SeasonVenue[] }[] = [];
		for (const venue of model.venues) {
			const p = place(venue);
			const near = out.find((c) => Math.hypot(c.x - p.x, c.y - p.y) < 20);
			if (near) near.venues.push(venue);
			else out.push({ ...p, venues: [venue] });
		}
		return out;
	});
	const focusVenues = $derived(model.venues.filter((v) => model.stateOf(v) === 'focus'));
	const picked = $derived(model.venues.find((v) => v.no === pickedNo));
	const group = $derived(model.venues.filter((v) => groupNos.includes(v.no)));
	// 沒點過任何點時，資訊區先放所選那一週的館
	const shown = $derived(picked ? [picked] : group.length ? [] : focusVenues);
	const missing = $derived(
		model.selected === 'all' ? [] : model.unmatched.filter((m) => m.week === model.selected)
	);

	function pick(venues: SeasonVenue[]) {
		groupNos = venues.length > 1 ? venues.map((v) => v.no) : [];
		pickedNo = venues.length > 1 ? null : venues[0].no;
	}

	function choose(value: number | 'all') {
		model.selected = value;
		groupNos = [];
		pickedNo = null;
	}

	$effect(() => {
		void model.selected;
		void model.wklabel;
		const el = chips?.querySelector<HTMLElement>('[aria-pressed="true"]');
		if (chips && el) {
			chips.scrollLeft = el.offsetLeft - (chips.clientWidth - el.offsetWidth) / 2;
		}
	});
</script>

{#if model.venues.length}
	<section aria-labelledby="h-venues" data-venue-proto="A">
		<div class="section-head"><h2 id="h-venues">本季場館</h2></div>
		<div class="card">
			<div class="chips" bind:this={chips} role="group" aria-label="比賽週">
				<button class="chip" type="button" aria-pressed={model.selected === 'all'} onclick={() => choose('all')}>整季</button>
				{#each model.weeks as week (week)}
					<button class="chip" type="button" aria-pressed={model.selected === week} onclick={() => choose(week)}>{model.weekLabel(week)}</button>
				{/each}
			</div>

			<div class="map" bind:clientWidth={width} style="height:{HEIGHT}px">
				<Outline outline={model.outline} border={model.border} />
				{#if width}
					{#each clusters as c (c.venues[0].no)}
						{@const hot = c.venues.find((v) => v.no === pickedNo) ?? c.venues.find((v) => model.stateOf(v) === 'focus')}
						{@const states = c.venues.map((v) => model.stateOf(v))}
						<VenueDot
							x={c.x}
							y={c.y}
							state={states.includes('focus') ? 'focus' : states.includes('normal') ? 'normal' : 'dim'}
							name={c.venues.map((v) => v.name).join('、')}
							count={c.venues.length}
							label={hot && (model.selected !== 'all' || hot.no === pickedNo) ? hot.short : ''}
							side={c.x > width / 2 + 40 ? 'left' : 'right'}
							active={c.venues.some((v) => v.no === pickedNo || groupNos.includes(v.no))}
							onclick={() => pick(c.venues)}
						/>
					{/each}
				{/if}
			</div>

			<div class="info" aria-live="polite">
				{#if group.length}
					<p class="muted">這裡有 {group.length} 個館：</p>
					<div class="choices">
						{#each group as v (v.no)}
							<button class="chip" type="button" aria-pressed={v.no === pickedNo} onclick={() => (pickedNo = v.no)}>{v.short}</button>
						{/each}
					</div>
				{/if}
				{#each shown as v (v.no)}
					<div class="venue">
						<h3>{v.name}</h3>
						<p class="muted">
							{v.county}
							<a class="maplink" href={v.mapUrl} target="_blank" rel="noopener">在地圖 App 開啟</a>
						</p>
						{#each v.weeks as week (week)}
							{@const games = v.matches.filter((m) => m.week === week)}
							<details class:on={model.selected === week}>
								<summary>{model.weekLabel(week)}<span class="muted">{games.length} 場・{[...new Set(games.map((m) => shortDate(m.date)))].join('、')}</span></summary>
								<ul>
									{#each games as m (m.game_id)}
										<li><a href={detailLink({ season, group: m.home.group }, 'matches', m.game_id)}>{shortDate(m.date)}　{m.home.short_name} 對 {m.away.short_name}</a></li>
									{/each}
								</ul>
							</details>
						{/each}
					</div>
				{/each}
				{#each [...new Set(missing.map((m) => m.venue))] as raw (raw)}
					<p>這一週的場館：{raw}</p>
				{/each}
				{#if !shown.length && !group.length && !missing.length}
					<p class="muted">點地圖上的圓點，看那個館的比賽週與場次。</p>
				{/if}
			</div>

			<details class="all">
				<summary>場館清單</summary>
				<ul>
					{#each model.venues as v (v.no)}
						<li>
							<strong>{v.name}</strong>（{v.county}）{v.weeks.map((w) => model.weekLabel(w)).join('、')}
							<a class="maplink" href={v.mapUrl} target="_blank" rel="noopener">在地圖 App 開啟</a>
						</li>
					{/each}
					{#each model.unmatched as m (m.game_id)}
						<li>{m.venue}（{shortDate(m.date)}）</li>
					{/each}
				</ul>
			</details>
		</div>
	</section>
{/if}

<style>
	.card {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: var(--space-3);
	}

	.chips {
		position: relative;
		display: flex;
		gap: var(--space-1);
		overflow-x: auto;
		padding: 2px;
	}

	.chips .chip {
		flex: none;
	}

	.map {
		position: relative;
	}

	.info {
		border-block-start: 1px solid var(--line);
		padding-block-start: var(--space-3);
	}

	p,
	h3 {
		margin: 0;
	}

	ul {
		margin: 0;
		padding-inline-start: var(--space-4);
	}

	.choices {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-1);
		margin-block: var(--space-2);
	}

	.muted {
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.maplink {
		display: inline-flex;
		align-items: center;
		min-height: var(--tap);
		margin-inline-start: var(--space-3);
	}

	summary {
		min-height: var(--tap);
		padding-block: var(--space-2);
		cursor: pointer;
	}

	.venue summary span {
		margin-inline-start: var(--space-3);
	}

	.on summary {
		font-weight: 700;
	}

	li a {
		display: inline-block;
		padding-block: var(--space-2);
	}
</style>
