<script lang="ts">
	import { detailLink } from '#lib/links.js';
	import type { Group, SeasonTeam } from '#lib/site.js';
	import PlayerCard from './PlayerCard.svelte';

	let {
		season,
		group,
		player
	}: {
		season: string;
		group: Group;
		player: {
			player_id: number;
			name: string;
			number: number | null;
			position: string | null;
			team: SeasonTeam;
		};
	} = $props();

	const href = $derived(detailLink({ season, group }, 'players', player.player_id));
</script>

<a class="player-link" {href}>
	<PlayerCard {player} />
</a>

<style>
	.player-link {
		display: block;
		border-radius: var(--radius-md);
		transition: background-color 160ms ease-out;
	}

	@media (hover: hover) {
		.player-link:hover {
			background: var(--accent-tint);
		}
	}

	.player-link:active {
		background: var(--accent-tint);
	}
</style>
