<script lang="ts">
	import { tick } from 'svelte';
	import Icon from '#lib/components/Icon.svelte';
	import Outline from '../Outline.svelte';
	import { fit, type SeasonVenue, type VenueModel } from '../model.svelte.js';
	import Directory from './Directory.svelte';
	import VenueInfo from './VenueInfo.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	let width = $state(0);
	let height = $state(0);
	let choosing = $state(false);
	let picked = $state.raw<SeasonVenue>();
	let toggle = $state<HTMLButtonElement>();
	let back = $state<HTMLButtonElement>();
	const venues = $derived([...model.venues].sort((a, b) => a.y - b.y));
	const place = $derived(fit(model.outline, width, height));
	const weeks = $derived(['all' as const, ...model.weeks]);
	const current = $derived(model.selected === 'all' ? '整季' : model.weekLabel(model.selected));

	async function open(venue: SeasonVenue) {
		picked = venue;
		await tick();
		back?.focus();
		back?.scrollIntoView({ block: 'start' });
	}

	async function close() {
		const no = picked?.no;
		picked = undefined;
		await tick();
		const button = document.getElementById('coast-' + no);
		button?.focus();
		button?.scrollIntoView({ block: 'center' });
	}
</script>

{#if model.venues.length > 0}
	<section data-venue-proto="E" aria-labelledby="venues-e">
		<div class="section-head">
			<h2 id="venues-e">本季場館</h2>
			<span>由北到南 · {venues.length} 館</span>
		</div>
		<div class="card">
			{#if picked}
				<div class="detail">
					<button class="back" type="button" bind:this={back} onclick={close}>
						<Icon name="chevron-left" />回到場館地圖
					</button>
					<VenueInfo {model} {season} venue={picked} />
				</div>
			{:else}
				<div class="layout">
					<div class="calendar">
						<button
							class="toggle"
							bind:this={toggle}
							type="button"
							aria-expanded={choosing}
							aria-controls="weeks-e"
							onclick={() => (choosing = !choosing)}
						>
							<Icon name="calendar" />
							{current}
							<Icon name="chevron-down" />
						</button>
						<h3>比賽週</h3>
						<div class="weeks" class:choosing id="weeks-e" role="group" aria-label="比賽週">
							{#each weeks as week (week)}
								<button
									type="button"
									aria-pressed={model.selected === week}
									onclick={() => {
										model.selected = week;
										choosing = false;
										if (toggle?.offsetWidth) toggle.focus();
									}}
								>
									{week === 'all' ? '整季' : model.weekLabel(week)}
								</button>
							{/each}
						</div>
					</div>
					<div class="atlas">
						<div class="names">
							{#each venues as venue (venue.no)}
								<button
									id="coast-{venue.no}"
									class={model.stateOf(venue)}
									type="button"
									aria-label="{venue.county} {venue.name}，查看賽事"
									onclick={() => open(venue)}
								>
									{venue.short}
									<span class="dot"></span>
								</button>
							{/each}
						</div>
						<div class="map" bind:clientWidth={width} bind:clientHeight={height}>
							<Outline outline={model.outline} border={model.border} />
							{#if width && height}
								<svg aria-hidden="true">
									{#each venues as venue, i (venue.no)}
										{@const p = place(venue)}
										{@const y = (i + 0.5) * height / venues.length}
										<g class={model.stateOf(venue)}>
											<path d="M0 {y} H{p.x / 4} L{p.x} {p.y}" />
											<path d="M{p.x} {p.y - 3} v6" />
										</g>
									{/each}
								</svg>
							{/if}
						</div>
					</div>
				</div>
				<Directory {model} {season} />
			{/if}
		</div>
	</section>
{/if}

<style>
	.section-head span {
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	button {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: var(--space-1);
		min-height: var(--tap);
		border: 0;
		background: none;
		border-radius: var(--radius-sm);
		font: inherit;
		font-weight: 700;
		color: var(--accent-strong);
		cursor: pointer;
		scroll-margin-top: calc(var(--shell-top) + var(--space-3));
	}

	button:hover, .toggle, .focus {
		background: var(--accent-tint);
	}

	.detail {
		max-width: var(--measure);
		margin-inline: auto;
	}

	.back, .calendar {
		margin-bottom: var(--space-3);
	}

	.toggle {
		width: 100%;
		justify-content: space-between;
		padding-inline: var(--space-3);
	}

	.weeks, h3 {
		display: none;
	}

	.weeks {
		margin-top: var(--space-2);
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: var(--space-1);
	}

	.choosing {
		display: grid;
	}

	.weeks button {
		color: var(--text);
		padding: var(--space-1);
		overflow-wrap: anywhere;
	}

	.weeks [aria-pressed='true'] {
		color: var(--on-accent);
		background: var(--accent);
	}

	.atlas {
		display: grid;
		grid-template-columns: 7rem minmax(0, 1fr);
		min-height: 21rem;
		margin-bottom: var(--space-3);
	}

	.names {
		display: grid;
		grid-auto-rows: 1fr;
	}

	.names button {
		padding: 0;
		min-height: var(--space-7);
		justify-content: flex-end;
		font-size: var(--text-sm);
	}

	.dot {
		flex: none;
		width: var(--space-4);
		height: var(--space-4);
		border-radius: var(--radius-full);
		background: var(--accent);
	}

	button.dim {
		font-weight: 400;
		color: var(--text-muted);
	}

	.dim .dot {
		background: var(--surface);
		border: 2px solid var(--text-muted);
	}

	.focus .dot {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}

	.map {
		position: relative;
		pointer-events: none;
	}

	.map :global(svg) {
		position: absolute;
		inset: 0;
		height: 100%;
		width: 100%;
	}

	g {
		color: var(--accent);
		fill: currentColor;
	}

	path {
		stroke: currentColor;
		fill: none;
	}

	g.dim {
		color: var(--text-muted);
		opacity: 0.5;
	}

	g.focus {
		stroke: var(--accent);
		stroke-width: 3;
	}

	@media (min-width: 48rem) {
		.layout {
			display: grid;
			grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
			column-gap: var(--space-6);
		}

		.atlas {
			grid-area: 1 / 1;
			grid-template-columns: 9rem minmax(0, 1fr);
		}

		.names button {
			font-size: var(--text-md);
			gap: var(--space-3);
		}

		.toggle {
			display: none;
		}

		h3, .weeks {
			display: grid;
		}
	}
</style>
