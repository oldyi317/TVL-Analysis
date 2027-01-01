<script lang="ts">
	import type { PlayerOpponentRow } from '#lib/data/types.js';
	import { opponentHref } from '#lib/opponentLink.js';
	import {
		OPPONENT_STAT_HEADERS,
		opponentStats,
		type OpponentStat,
		type PlayerOpponents
	} from '#lib/playerOpponents.js';
	import type { Group } from '#lib/site.js';
	import { allTimeRange } from '#lib/teamOpponents.js';
	import SplitTable from './SplitTable.svelte';

	let { opponents, season, group }: { opponents: PlayerOpponents; season: string; group: Group } = $props();
</script>

{#snippet opponent(row: PlayerOpponentRow)}
	<a href={opponentHref(row.opponent.cup_id, group, row.opponent.team_id)}>{row.opponent.short_name}</a>
{/snippet}

{#snippet figure(stat: OpponentStat)}
	<span class={['value', { points: stat.key === 'total_points', 'low-sample': stat.low }]}>
		{stat.value}{#if stat.low}<span class="sr">（次數不到 10 次）</span>{/if}
	</span>
	{#if stat.note !== null}<small>{stat.note}</small>{/if}
{/snippet}

<section>
	<h2>對各隊數據</h2>
	<SplitTable
		plain
		name="對各隊數據"
		{season}
		seasonRows={opponents.season}
		allTimeRows={opponents.allTime}
		note="{allTimeRange(
			opponents.firstSeason,
			opponents.lastSeason
		)}；含季後賽，不含黃金決勝局。比率下面是得分或到位的次數／總次數；次數不到 10 次的比率以淡色顯示。"
	>
		{#snippet table(rows, label)}
			<div class="wide card">
				<div class="scroll">
					<table class="split-table" aria-label={label}>
						<thead>
							<tr>
								<th scope="col">對手</th>
								<th scope="col">出賽</th>
								{#each OPPONENT_STAT_HEADERS as [head, tail] (head + tail)}
									<!-- prettier-ignore -->
									<th scope="col">{head}{#if tail}<wbr />{tail}{/if}</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each rows as row (row.opponent.team_id)}
								<tr>
									<th scope="row">{@render opponent(row)}</th>
									<td class="num">{row.games || '—'}</td>
									{#each opponentStats(row) as stat (stat.key)}
										<td class="num">{@render figure(stat)}</td>
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>
			<ul class="cards" aria-label={label}>
				{#each rows as row (row.opponent.team_id)}
					<li class={['card', { unplayed: !row.games }]}>
						<div class="head">
							<h3>{@render opponent(row)}</h3>
							<p>{row.games ? `出賽 ${row.games} 場` : '還沒對過'}</p>
						</div>
						{#if row.games}
							<dl>
								{#each opponentStats(row) as stat (stat.key)}
									<div>
										<dt>{stat.label}</dt>
										<dd>{@render figure(stat)}</dd>
									</div>
								{/each}
							</dl>
						{/if}
					</li>
				{/each}
			</ul>
		{/snippet}
	</SplitTable>
</section>

<style>
	section {
		container-type: inline-size;
		margin-block-start: var(--space-5);
	}

	h2 {
		margin: 0 0 var(--space-3);
	}

	a {
		display: inline-flex;
		align-items: center;
		min-block-size: var(--tap);
		min-inline-size: var(--tap);
		color: var(--accent);
		font-weight: 700;
		white-space: nowrap;
	}

	a:hover,
	a:focus-visible {
		text-decoration: underline;
	}

	.wide {
		display: none;
		padding: var(--space-2) var(--space-3);
	}

	.scroll {
		overflow-x: auto;
	}

	thead th {
		vertical-align: bottom;
	}

	tbody th {
		font-weight: 400;
	}

	td,
	dd {
		position: relative;
		font-variant-numeric: tabular-nums;
	}

	.value {
		display: block;
		color: var(--text);
		font-size: var(--text-md);
		font-weight: var(--weight-num);
	}

	.value.points {
		font-size: var(--num-md);
	}

	.value.low-sample {
		color: var(--text-muted);
	}

	small {
		display: block;
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 600;
		white-space: nowrap;
	}

	.cards {
		display: grid;
		gap: var(--space-3);
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.cards > li {
		padding: var(--space-2) var(--space-3) var(--space-3);
	}

	.cards > li.unplayed {
		padding-block-end: var(--space-2);
	}

	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		column-gap: var(--space-2);
	}

	.head p {
		margin: 0;
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	dl {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: var(--space-3) var(--space-2);
		margin: 0;
	}

	dt {
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	dd {
		margin: 0;
	}

	/* 掃過全部球員的歷年累計：表格本身最窄 846px，加卡片的內距與邊框 26px 共 872px */
	@container (min-width: 55rem) {
		.wide {
			display: block;
		}
		.cards {
			display: none;
		}
	}
</style>
