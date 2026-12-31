<script lang="ts">
	import { detailLink } from '#lib/links.js';
	import type { MatchView } from '#lib/site.js';
	import { shortDate, type VenueModel } from '../model.svelte.js';

	let { model, season, matches, unmatched = false }: {
		model: VenueModel;
		season: string;
		matches: MatchView[];
		unmatched?: boolean;
	} = $props();

	const weeks = $derived([...new Set(matches.map((m) => m.week))]);
</script>

{#each weeks as week (week)}
	{@const games = matches.filter((m) => m.week === week)}
	<h4 class:current={week === model.selected}>
		{week === null ? '週次未定' : model.weekLabel(week)} · {games.length} 場
		{#if week === model.selected}（已選）{/if}
	</h4>
	<ul>
		{#each games as m (m.game_id)}
			<li>
				<a href={detailLink({ season, group: m.home.group }, 'matches', m.game_id)}>
					<time datetime={m.date}>{shortDate(m.date)}</time>
					<span>{m.home.short_name} 對 {m.away.short_name}{#if unmatched}（{m.venue}）{/if}</span>
				</a>
			</li>
		{/each}
	</ul>
{/each}

<style>
	h4 {
		margin: var(--space-2) 0 0;
		padding: var(--space-2);
		border-radius: var(--radius-sm);
		background: var(--surface-2);
		font-size: var(--text-md);
	}

	.current {
		background: var(--accent-tint);
		color: var(--accent-strong);
	}

	ul {
		list-style: none;
		margin: 0;
		padding: 0;
	}

	a {
		display: grid;
		grid-template-columns: 5ch minmax(0, 1fr);
		align-items: center;
		gap: var(--space-2);
		min-height: var(--tap);
		padding: var(--space-1) var(--space-2);
		color: var(--accent-strong);
		overflow-wrap: anywhere;
	}

	a:hover {
		text-decoration: underline;
	}

	time {
		color: var(--text-muted);
		font-size: var(--text-sm);
	}
</style>
