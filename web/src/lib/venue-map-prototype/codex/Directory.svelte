<script lang="ts">
	import type { VenueModel } from '../model.svelte.js';
	import Games from './Games.svelte';
	import VenueInfo from './VenueInfo.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	const venues = $derived([...model.venues].sort((a, b) => a.y - b.y));
	const missing = $derived(model.unmatched.filter((m) => m.week === model.selected));
</script>

{#if missing.length}
	<p>{[...new Set(missing.map((m) => m.venue))].join('、')} · {missing.length} 場未標在圖上</p>
{/if}
<details>
	<summary>場館與賽事清單（{venues.length} 館）</summary>
	{#each venues as venue (venue.no)}
		<details>
			<summary class:current={model.stateOf(venue) === 'focus'}>
				{venue.county} · {venue.name}
				{#if model.stateOf(venue) === 'focus'}（已選週次）{/if}
			</summary>
			<VenueInfo {model} {season} {venue} />
		</details>
	{/each}
	{#if model.unmatched.length}
		<details>
			<summary>未標在圖上的賽事（{model.unmatched.length} 場）</summary>
			<Games {model} {season} matches={model.unmatched} unmatched />
		</details>
	{/if}
</details>

<style>
	details {
		border-top: 1px solid var(--line);
	}

	summary {
		min-height: var(--tap);
		padding-block: var(--space-3);
		font-weight: 700;
		cursor: pointer;
		color: var(--accent-strong);
		overflow-wrap: anywhere;
	}

	details details summary:not(.current) {
		color: var(--text);
		font-weight: 400;
	}

	p {
		margin-block: var(--space-2);
	}
</style>
