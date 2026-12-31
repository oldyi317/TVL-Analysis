<script lang="ts">
	import Icon from '#lib/components/Icon.svelte';
	import { detailLink } from '#lib/links.js';
	import type { SeasonVenue, VenueModel } from '../model.svelte.js';
	import { matchSummary, weekDatesText } from './helpers.js';

	let {
		venue,
		model,
		season,
		compact = false,
		hideHeader = false
	}: {
		venue: SeasonVenue;
		model: VenueModel;
		season: string;
		compact?: boolean;
		hideHeader?: boolean;
	} = $props();
</script>

<div class="detail" class:compact>
	{#if !hideHeader}
		<div class="head">
			<div>
				<h3>{venue.name}</h3>
				<p class="county">{venue.county}・本季 {venue.weeks.length} 週 {venue.matches.length} 場</p>
			</div>
			<a class="map-btn chip" href={venue.mapUrl} target="_blank" rel="noopener">
				<Icon name="map-pin" size={16} />
				<span>在地圖 App 開啟</span>
				<Icon name="arrow-up-right" size={14} />
			</a>
		</div>
	{/if}

	<div class="weeks">
		{#each venue.weeks as week (week)}
			{@const games = venue.matches.filter((m) => m.week === week)}
			{@const isSelected = model.selected === week}
			<details open={isSelected || venue.weeks.length === 1} class:selected={isSelected}>
				<summary>
					<span class="wk-title">
						<span>{model.weekLabel(week)}</span>
						{#if isSelected}<span class="tag tag-pending">所選週</span>{/if}
					</span>
					<span class="wk-meta">{games.length} 場・{weekDatesText(games)}</span>
				</summary>
				<ul class="matches">
					{#each games as m (m.game_id)}
						<li>
							<a href={detailLink({ season, group: m.home.group }, 'matches', m.game_id)}>
								{matchSummary(m)}
							</a>
						</li>
					{/each}
				</ul>
			</details>
		{/each}
	</div>
</div>

<style>
	.detail {
		display: grid;
		gap: var(--space-3);
	}

	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: start;
		justify-content: space-between;
		gap: var(--space-2);
	}

	h3 {
		margin: 0;
		font-size: var(--text-md);
		font-weight: 700;
		color: var(--text);
	}

	.county {
		margin: var(--space-1) 0 0;
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.map-btn {
		gap: var(--space-1);
		background: var(--accent-tint);
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
		white-space: nowrap;
	}

	.map-btn:hover {
		background: var(--accent);
		color: var(--on-accent);
	}

	.weeks {
		display: grid;
		gap: var(--space-2);
	}

	details {
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
		background: var(--surface);
		overflow: hidden;
	}

	details.selected {
		border-color: var(--accent);
	}

	summary {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2);
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		cursor: pointer;
		font-weight: 600;
	}

	details.selected summary {
		background: var(--accent-tint);
	}

	.wk-title {
		display: inline-flex;
		align-items: center;
		gap: var(--space-2);
	}

	.wk-meta {
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 400;
	}

	.matches {
		margin: 0;
		padding: 0 var(--space-3) var(--space-2);
		list-style: none;
		border-block-start: 1px solid var(--line);
	}

	.matches li + li {
		border-block-start: 1px solid var(--line);
	}

	.matches a {
		display: flex;
		align-items: center;
		min-block-size: var(--tap);
		padding-block: var(--space-1);
		color: var(--accent);
		font-weight: 600;
	}

	.matches a:hover {
		color: var(--accent-strong);
		text-decoration: underline;
	}

	.compact .head {
		flex-direction: column;
	}
</style>
