<script lang="ts">
	import { tick } from 'svelte';
	import BottomSheet from '#lib/components/BottomSheet.svelte';
	import Outline from '../Outline.svelte';
	import { fit, shortDate, type SeasonVenue, type VenueModel } from '../model.svelte.js';
	import Directory from './Directory.svelte';
	import VenueInfo from './VenueInfo.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	let width = $state(0);
	let height = $state(0);
	let sheet = $state<BottomSheet>();
	let nearby = $state.raw<SeasonVenue[]>([]);
	let picked = $state.raw<SeasonVenue>();
	const weeks = $derived(['all' as const, ...model.weeks]);
	const selected = $derived(model.selected);
	const label = $derived(selected === 'all' ? '整季' : model.weekLabel(selected));
	const focus = $derived(model.venues.filter((v) => model.stateOf(v) === 'focus'));
	const games = $derived(model.matches.filter((m) => m.week === selected));

	// 保留真實座標。在兩館之間切開觸控區，離頂端、底端和上一刀至少 44px。
	const bands = $derived.by(() => {
		const place = fit(model.outline, width, height);
		const points = model.venues.map((venue) => ({ venue, ...place(venue) })).sort((a, b) => a.y - b.y);
		const result = [];
		let start = 0;
		let top = 0;
		for (let i = 0; i < points.length; i++) {
			const next = points[i + 1];
			const end = next ? (points[i].y + next.y) / 2 : height;
			if (next && (next.y - points[i].y < 24 || end - top < 44 || height - end < 44)) continue;
			result.push({ top, height: end - top, points: points.slice(start, i + 1) });
			start = i + 1;
			top = end;
		}
		return result;
	});

	async function show(venues: SeasonVenue[], from: HTMLElement) {
		nearby = venues;
		picked = venues.find((v) => model.stateOf(v) === 'focus') ?? venues[0];
		await tick();
		sheet?.open(from);
	}
</script>

{#if model.venues.length > 0}
	<section data-venue-proto="D" aria-labelledby="venues-d">
		<div class="section-head">
			<h2 id="venues-d">本季場館</h2>
			<span>{model.venues.length} 館</span>
		</div>
		<div class="card">
			<div class="feature">
				<div class="map" bind:clientWidth={width} bind:clientHeight={height}>
					<Outline outline={model.outline} border={model.border} />
					{#if width && height}
						{#each bands as band (band.points[0].venue.no)}
							{@const venues = band.points.map((p) => p.venue)}
							<button
								type="button"
								class="area"
								style:top="{band.top}px"
								style:height="{band.height}px"
								aria-label={venues.map((v) => v.name).join('、')}
								aria-haspopup="dialog"
								onclick={(e) => show(venues, e.currentTarget)}
							>
								{#each band.points as point (point.venue.no)}
									<span
										class="dot {model.stateOf(point.venue)}"
										style:left="{point.x}px"
										style:top="{point.y - band.top}px"
									></span>
								{/each}
							</button>
						{/each}
					{/if}
				</div>
				<div class="preview">
					<div aria-live="polite">
						<span>{label}</span>
						{#if selected === 'all'}
							<strong>{new Set(model.venues.map((v) => v.county)).size} 縣市</strong>
							<span>共 {model.weeks.length} 個比賽週</span>
						{:else}
							{#each focus as venue (venue.no)}
								<strong>{venue.short}</strong>
								<span>{venue.county}</span>
							{/each}
							{#if !focus.length}
								<strong>{[...new Set(games.map((m) => m.venue))].join('、')}</strong>
							{/if}
							<p>{[...new Set(games.map((m) => shortDate(m.date)))].join('、')} · {games.length} 場</p>
						{/if}
					</div>
					{#if focus.length}
						<button class="action" type="button" aria-haspopup="dialog" onclick={(e) => show(focus, e.currentTarget)}>
							看場館賽事
						</button>
					{:else}
						<p>點圖上的圓點看場館賽事</p>
					{/if}
				</div>
				<div class="slider">
					<label for="week-d">滑動切換比賽週</label>
					<input
						id="week-d"
						type="range"
						min="0"
						max={weeks.length - 1}
						list="weeks-d"
						value={weeks.indexOf(selected)}
						aria-valuetext={label}
						oninput={(e) => (model.selected = weeks[e.currentTarget.valueAsNumber])}
					/>
					<datalist id="weeks-d">
						{#each weeks as week, i (week)}
							<option value={i} label={week === 'all' ? '整季' : model.weekLabel(week)}></option>
						{/each}
					</datalist>
					<div class="ends">
						<button type="button" onclick={() => (model.selected = 'all')}>整季</button>
						{#if model.weeks.length}
							{@const last = model.weeks[model.weeks.length - 1]}
							<button type="button" onclick={() => (model.selected = last)}>{model.weekLabel(last)}</button>
						{/if}
					</div>
				</div>
			</div>
			<Directory {model} {season} />
		</div>

		<BottomSheet bind:this={sheet} label="場館賽事">
			<div class="sheet">
				<form method="dialog">
					<h2>場館賽事</h2>
					<button class="chip" type="submit">關閉</button>
				</form>
				{#if nearby.length > 1}
					<div class="choices" role="group" aria-label="附近場館">
						{#each nearby as venue (venue.no)}
							<button class="chip" type="button" aria-pressed={picked?.no === venue.no} onclick={() => (picked = venue)}>
								{venue.short}
							</button>
						{/each}
					</div>
				{/if}
				{#if picked}
					<VenueInfo {season} {model} venue={picked} />
				{/if}
			</div>
		</BottomSheet>
	</section>
{/if}

<style>
	.feature {
		display: grid;
		grid-template-columns: 42% minmax(0, 1fr);
		gap: var(--space-2) var(--space-4);
		align-items: center;
	}

	.map {
		position: relative;
		height: calc(5 * var(--space-7));
	}

	button {
		cursor: pointer;
		border: 0;
		background: none;
		font: inherit;
		color: var(--accent-strong);
		min-height: var(--tap);
	}

	.area {
		position: absolute;
		left: 0;
		width: 100%;
		padding: 0;
		min-height: 44px;
		border-radius: var(--radius-sm);
	}

	.dot {
		position: absolute;
		translate: -50% -50%;
		width: var(--space-4);
		aspect-ratio: 1;
		border-radius: var(--radius-full);
		background: var(--accent);
		border: 2px solid var(--surface);
	}

	.dim {
		width: var(--space-2);
		background: var(--surface);
		border-color: var(--text-muted);
	}

	.focus {
		width: var(--space-5);
		box-shadow: 0 0 0 var(--space-1) color-mix(in srgb, var(--accent) 35%, transparent);
		z-index: 1;
	}

	.area:hover .dot {
		outline: 2px solid var(--accent-strong);
	}

	span, p, label, .ends button {
		font-size: var(--text-sm);
	}

	span, p, label {
		color: var(--text-muted);
	}

	p {
		margin: var(--space-2) 0;
	}

	strong {
		display: block;
		margin-block: var(--space-1);
		font-size: var(--text-xl);
		font-weight: var(--weight-num);
		overflow-wrap: anywhere;
	}

	.action {
		background: var(--accent);
		color: var(--on-accent);
		border-radius: var(--radius-full);
		font-weight: 700;
		padding-inline: var(--space-4);
	}

	.slider {
		grid-column: 1 / -1;
		text-align: center;
	}

	input {
		display: block;
		margin: 0;
		width: 100%;
		height: var(--tap);
		accent-color: var(--accent);
		cursor: pointer;
	}

	.ends, form, .choices {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}

	.ends button {
		min-width: var(--tap);
	}

	.sheet {
		max-width: var(--measure);
		margin-inline: auto;
	}

	.choices {
		justify-content: start;
		flex-wrap: wrap;
		margin-block: var(--space-3);
		gap: var(--space-1);
	}

	@media (min-width: 48rem) {
		.feature {
			grid-template-columns: 20% 30% minmax(0, 1fr);
			column-gap: var(--space-5);
		}

		.slider {
			grid-column: auto;
		}
	}
</style>
