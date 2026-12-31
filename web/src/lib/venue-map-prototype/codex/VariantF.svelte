<script lang="ts">
	import { tick } from 'svelte';
	import Icon from '#lib/components/Icon.svelte';
	import { shortDate, type SeasonVenue, type VenueModel } from '../model.svelte.js';
	import Directory from './Directory.svelte';
	import NumberMap from './NumberMap.svelte';
	import VenueInfo from './VenueInfo.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	const venues = $derived([...model.venues].sort((a, b) =>
		a.matches[0].date.localeCompare(b.matches[0].date)
	));
	const stops = $derived(model.weeks.map((week) => {
		const games = model.matches.filter((m) => m.week === week);
		return {
			week,
			date: shortDate(games[0].date),
			venues: venues.filter((v) => v.weeks.includes(week)),
			missing: [...new Set(model.unmatched.filter((m) => m.week === week).map((m) => m.venue))]
		};
	}));

	let list = $state<HTMLDivElement>();
	let expanded = $state<string>();
	const entries: Record<string, HTMLButtonElement> = {};
	const rows: Record<string, HTMLElement> = {};

	// 只捲動行程表，進站時不改變首頁的位置。
	$effect(() => {
		const row = rows[model.selected];
		if (list && row) list.scrollTop = row.offsetTop;
	});

	function choose(week: number | 'all') {
		expanded = undefined;
		model.selected = week;
	}

	async function show(venue: SeasonVenue, week?: number) {
		const visit = week ?? (model.selected !== 'all' && venue.weeks.includes(model.selected)
			? model.selected : venue.weeks[0]);
		const key = visit + '-' + venue.no;
		expanded = week && expanded === key ? undefined : key;
		await tick();
		const entry = entries[key];
		if (!entry || !list) return;
		list.scrollTop = entry.offsetTop;
		entry.focus({ preventScroll: true });
		if (!week) entry.scrollIntoView({ block: 'center' });
	}
</script>

{#if model.venues.length > 0}
	<section data-venue-proto="F" aria-labelledby="venues-f">
		<div class="section-head">
			<h2 id="venues-f">本季場館</h2>
			<span>{venues.length} 館 · {stops.length} 個比賽週</span>
		</div>
		<div class="card">
			<div class="trip">
				<div>
					<NumberMap {model} {venues} onpick={show} />
					<p>依首次比賽日期編號，點編號看場次。</p>
				</div>
				<div>
					<h3 aria-live="polite">
						{model.selected === 'all' ? '整季' : model.weekLabel(model.selected)}
						{#if model.selected !== 'all'}
							· {venues.filter((v) => model.stateOf(v) === 'focus').map((v) => v.short).join('、') || '場館未定'}
						{/if}
					</h3>
					<div class="list" bind:this={list} role="group" aria-label="比賽週與場館">
						<button
							type="button"
							class="all"
							bind:this={rows.all}
							aria-pressed={model.selected === 'all'}
							onclick={() => choose('all')}
						>整季</button>
						{#each stops as stop (stop.week)}
							<div class="row" bind:this={rows[stop.week]}>
								<button
									type="button"
									class="week"
									aria-pressed={model.selected === stop.week}
									onclick={() => choose(stop.week)}
								>
									{model.weekLabel(stop.week)}
									<span>{stop.date} 起</span>
								</button>
								{#each stop.venues as venue (venue.no)}
									{@const key = stop.week + '-' + venue.no}
									<button
										type="button"
										class="venue {model.stateOf(venue)}"
										bind:this={entries[key]}
										aria-expanded={expanded === key}
										onclick={() => show(venue, stop.week)}
									>
										<span class="number">{venues.indexOf(venue) + 1}</span>
										{venue.short}
										<Icon name={expanded === key ? 'close' : 'chevron-down'} size={16} />
									</button>
									{#if expanded === key}
										<div class="games">
											<VenueInfo {model} {season} {venue} />
										</div>
									{/if}
								{/each}
								{#each stop.missing as raw (raw)}
									<span class="missing">{raw}</span>
								{/each}
							</div>
						{/each}
					</div>
				</div>
			</div>
			<Directory {model} {season} />
		</div>
	</section>
{/if}

<style>
	section {
		min-width: 0;
		margin-top: var(--space-5);
	}

	.trip {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: var(--space-3);
		margin-bottom: var(--space-3);
	}

	p, .section-head span, .week span, .missing {
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	p {
		text-align: center;
		margin: var(--space-2) 0 0;
	}

	h3 {
		margin-block-end: var(--space-2);
	}

	.list {
		position: relative;
		height: 17rem;
		overflow-y: auto;
		padding: var(--space-1);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
	}

	button {
		min-height: var(--tap);
		background: none;
		border: 0;
		font: inherit;
		font-weight: 700;
		color: var(--text);
		border-radius: var(--radius-sm);
		padding: var(--space-1);
		cursor: pointer;
		overflow-wrap: anywhere;
	}

	button:focus-visible {
		outline-offset: -2px;
	}

	button[aria-pressed='true']:focus-visible {
		outline-color: var(--on-accent);
	}

	.all {
		width: 100%;
	}

	.row {
		display: grid;
		grid-template-columns: 32% minmax(0, 1fr);
		align-items: stretch;
		gap: var(--space-1);
		border-top: 1px solid var(--line);
		padding-block: var(--space-1);
	}

	.week span {
		display: block;
		font-weight: 400;
	}

	.venue, .missing {
		grid-column: 2;
		display: flex;
		align-items: center;
		gap: var(--space-2);
	}

	.venue :global(svg) {
		margin-left: auto;
		flex: none;
	}

	.number {
		flex: none;
		display: grid;
		place-items: center;
		width: var(--space-5);
		height: var(--space-5);
		color: var(--on-accent);
		background: var(--accent);
		border-radius: var(--radius-full);
		font-size: var(--text-sm);
		font-weight: var(--weight-num);
	}

	.dim .number {
		color: var(--text-muted);
		background: var(--surface-2);
	}

	.focus, button:hover, [aria-expanded='true'] {
		background: var(--accent-tint);
		color: var(--accent-strong);
	}

	button[aria-pressed='true'] {
		background: var(--accent);
		color: var(--on-accent);
	}

	[aria-pressed='true'] span {
		color: inherit;
	}

	.games {
		grid-column: 1 / -1;
		padding: var(--space-3) var(--space-2);
	}

	.card {
		container-type: inline-size;
	}

	@container (min-width: 29rem) {
		.trip {
			grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
		}
	}
</style>
