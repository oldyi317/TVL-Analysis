<script lang="ts">
	import Icon from '#lib/components/Icon.svelte';
	import type { SeasonVenue, VenueModel } from '../model.svelte.js';
	import Games from './Games.svelte';

	let { model, season, venue }: {
		model: VenueModel;
		season: string;
		venue: SeasonVenue;
	} = $props();
</script>

<h3>{venue.name}</h3>
<div class="location">
	{venue.county}
	<a href={venue.mapUrl} target="_blank" rel="noopener">
		在地圖 App 開啟 <Icon name="arrow-up-right" size={16} />
	</a>
</div>
<Games {model} {season} matches={venue.matches} />

<style>
	h3 {
		overflow-wrap: anywhere;
	}

	.location,
	a {
		display: flex;
		align-items: center;
		gap: var(--space-1);
	}

	.location {
		flex-wrap: wrap;
		justify-content: space-between;
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	a {
		min-height: var(--tap);
		color: var(--accent-strong);
		font-weight: 700;
	}
</style>
