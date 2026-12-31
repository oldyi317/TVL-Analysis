<script lang="ts">
	import { detailLink } from '#lib/links.js';
	import type { VenueModel } from '../model.svelte.js';
	import { matchSummary } from './helpers.js';

	let {
		model,
		season,
		summaryText = '場館與賽事清單'
	}: {
		model: VenueModel;
		season: string;
		summaryText?: string;
	} = $props();
</script>

<details class="text-list">
	<summary>{summaryText}（{model.venues.length} 館）</summary>
	<div class="list-body">
		<ul>
			{#each model.venues as v (v.no)}
				{@const focused = model.stateOf(v) === 'focus'}
				<li class:focused>
					<div class="row-head">
						<div>
							<strong>{v.name}</strong>
							<span class="meta">（{v.county}）</span>
							{#if focused}<span class="tag tag-pending">所選週</span>{/if}
						</div>
						<a class="ext" href={v.mapUrl} target="_blank" rel="noopener">在地圖 App 開啟</a>
					</div>
					<ul class="wk-list">
						{#each v.weeks as week (week)}
							{@const games = v.matches.filter((m) => m.week === week)}
							<li>
								<span class="wk-name">{model.weekLabel(week)}：</span>
								{#each games as m, idx (m.game_id)}
									{#if idx > 0}、{/if}<a href={detailLink({ season, group: m.home.group }, 'matches', m.game_id)}>{matchSummary(m)}</a>
								{/each}
							</li>
						{/each}
					</ul>
				</li>
			{/each}
			{#each model.unmatched as m (m.game_id)}
				<li>
					<strong>{m.venue}</strong>
					{#if m.week !== null}<span class="meta">（{model.weekLabel(m.week)}）</span>{/if}
					— <a href={detailLink({ season, group: m.home.group }, 'matches', m.game_id)}>{matchSummary(m)}</a>
				</li>
			{/each}
		</ul>
	</div>
</details>

<style>
	.text-list {
		border-block-start: 1px solid var(--line);
		padding-block-start: var(--space-2);
	}

	summary {
		display: flex;
		align-items: center;
		min-block-size: var(--tap);
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
	}

	.list-body {
		padding-block-start: var(--space-2);
	}

	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.list-body > ul > li {
		padding-block: var(--space-3);
		border-block-start: 1px solid var(--line);
	}

	.list-body > ul > li.focused {
		background: var(--accent-tint);
		padding-inline: var(--space-3);
		border-radius: var(--radius-md);
	}

	.row-head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2);
	}

	.meta {
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.ext {
		display: inline-flex;
		align-items: center;
		min-block-size: var(--tap);
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.wk-list {
		margin-block-start: var(--space-1);
		display: grid;
		gap: var(--space-1);
		font-size: var(--text-sm);
	}

	.wk-name {
		color: var(--text-muted);
		font-weight: 600;
	}

	.wk-list a {
		display: inline-block;
		padding-block: var(--space-1);
		color: var(--accent);
		font-weight: 600;
	}

	.wk-list a:hover,
	.ext:hover {
		color: var(--accent-strong);
		text-decoration: underline;
	}
</style>
