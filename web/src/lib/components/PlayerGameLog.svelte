<script module lang="ts">
	import { detailCols } from '#lib/boxScore.js';
	import type { ExpandColumn } from './ExpandTable.svelte';

	const details = detailCols({ zeroTotal: '—' });
	const COLUMNS: ExpandColumn[] = [
		{ label: '日期' },
		{ label: '對手' },
		{ label: '勝敗' },
		{ label: '得分', class: 'num' },
		{ label: '攻擊', class: 'num' },
		{ label: '攔網', class: 'num' },
		{ label: '發球', class: 'num' },
		...details.map((col) => ({ label: col.label, class: 'num', wide: true }))
	];
</script>

<script lang="ts">
	import { playerGameLogRows, type PlayerGame } from '#lib/advanced.js';
	import { detailLink } from '#lib/links.js';
	import type { Group } from '#lib/site.js';
	import ExpandTable from './ExpandTable.svelte';

	let { gameLog, season, group }: { gameLog: PlayerGame[]; season: string; group: Group } = $props();
	const rows = $derived(playerGameLogRows(gameLog));
	const uid = $props.id();
</script>

{#if rows.length}
	<section aria-labelledby="{uid}-title">
		<h2 id="{uid}-title">逐場紀錄</h2>
		<div class="card log-card">
			<ExpandTable
				columns={COLUMNS}
				{rows}
				key={(game) => game.gameId}
				toggleLabel={(game) => `${game.date} 對${game.opponent}的詳細數據`}
				aria-labelledby="{uid}-title"
				aria-describedby="{uid}-note"
			>
				{#snippet cells(game)}
					<th scope="row">
						<a href={detailLink({ season, group }, 'matches', game.gameId)}>
							<time datetime={game.date}>
								<span class="year">{game.date.slice(0, 4)}/</span>{game.date.slice(5).replace('-', '/')}
							</time>
							<span class="sr">對{game.opponent}的單場頁</span>
						</a>
					</th>
					<td class="opponent">
						{game.opponent}
						<small>{game.side === 'home' ? '主場' : '客場'}</small>
						{#if game.stage && game.stage !== '例行賽'}<small>{game.stage}</small>{/if}
						{#if game.playedGoldenSet}<small>黃金決勝局</small>{/if}
					</td>
					<td class="result">
						<strong>{game.won === null ? '—' : game.won ? '勝' : '敗'}</strong>
						{#if game.score}<small>{game.score.join(' : ')}</small>{/if}
					</td>
					<td class="num points">{game.stats.total_points}</td>
					<td class="num">{game.stats.attack_points}</td>
					<td class="num">{game.stats.block_points}</td>
					<td class="num">{game.stats.serve_points}</td>
					{#each details as col (col.label)}
						<td class="num wide">{col.value(game.stats)}</td>
					{/each}
				{/snippet}
				{#snippet detail(game)}
					<dl>
						{#each details as col (col.label)}
							<!-- dt 與 dd 之間不能多出空白 -->
							<!-- prettier-ignore -->
							<div><dt>{col.label}</dt><dd>{col.value(game.stats)}</dd></div>
						{/each}
					</dl>
				{/snippet}
			</ExpandTable>
			<p id="{uid}-note">接發球、防守、舉球顯示到位／總數。各項數字不含黃金決勝局。</p>
		</div>
	</section>
{/if}

<style>
	section {
		container-type: inline-size;
		margin-block-start: var(--space-5);
	}

	h2 {
		margin: 0 0 var(--space-3);
	}

	.log-card {
		padding: var(--space-2);
	}

	small,
	p {
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}

	dt {
		font-weight: 600;
	}

	.log-card :global(tr.main) {
		position: relative;
		border-block-start: 1px solid var(--line);
		block-size: 3rem;
	}

	.log-card :global(tr.main:hover),
	.log-card :global(tr.main:focus-within) {
		background: var(--surface-2);
	}

	a {
		color: var(--accent);
		font-size: var(--text-sm);
		white-space: nowrap;
	}

	a::after {
		content: '';
		position: absolute;
		inset: 0;
	}

	.log-card :global(tr.main:hover a),
	a:focus-visible {
		text-decoration: underline;
	}

	.opponent {
		font-weight: 700;
		line-height: 1.35;
		overflow-wrap: anywhere;
	}

	small {
		display: block;
	}

	.result {
		white-space: nowrap;
	}

	.log-card :global(button) {
		position: relative;
	}

	.log-card :global(button:hover) {
		color: var(--accent);
	}

	.year {
		display: none;
	}

	.log-card :global(.detail > td) {
		padding: var(--space-3);
	}

	dl {
		gap: var(--space-2);
	}

	dd {
		font-weight: var(--weight-num);
	}

	p {
		margin: 0;
		padding: var(--space-3) var(--space-1) var(--space-1);
		border-block-start: 1px solid var(--line);
	}

	@container (min-width: 21rem) and (max-width: 26rem) {
		.log-card {
			padding-inline: var(--space-1);
		}
		.log-card :global(th:where(:not(.toggle))),
		.log-card :global(td:where(:not(.toggle))) {
			padding-inline: 2px;
		}
		.opponent {
			white-space: nowrap;
		}
		.log-card :global(thead th.num) {
			white-space: normal;
		}
	}

	@container (min-width: 48rem) {
		.log-card :global(table) {
			--wide-cols: table-cell;
			--expander: none;
		}
		.log-card {
			padding: var(--space-3) var(--space-4);
		}
		.year {
			display: inline;
		}
	}
</style>
