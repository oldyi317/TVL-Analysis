<script module lang="ts">
	import { detailCols } from '#lib/boxScore.js';
	import type { ExpandColumn } from './ExpandTable.svelte';

	const details = detailCols({ zeroTotal: '—' });
	// 與 details 同序：比率放在帶它分母的那一欄
	const RATE_KEYS = [
		'attack_success_rate',
		'serve_point_rate',
		'receive_excellent_rate',
		'dig_excellent_rate',
		'set_excellent_rate'
	] as const;
	const COLUMNS: ExpandColumn[] = [
		{ label: '對手' },
		{ label: '出賽', class: 'num' },
		{ label: '得分', class: 'num' },
		{ label: '攻擊', class: 'num' },
		{ label: '攔網', class: 'num' },
		{ label: '發球', class: 'num' },
		...details.map((col) => ({ label: col.label, class: 'num', wide: true }))
	];
</script>

<script lang="ts">
	import { formatMetricValue } from '#lib/advanced.js';
	import type { PlayerOpponentRow } from '#lib/data/types.js';
	import { opponentHref } from '#lib/opponentLink.js';
	import type { PlayerOpponents } from '#lib/playerOpponents.js';
	import type { Group } from '#lib/site.js';
	import { allTimeRange } from '#lib/teamOpponents.js';
	import ExpandTable from './ExpandTable.svelte';
	import SplitTable from './SplitTable.svelte';

	let { opponents, season, group }: { opponents: PlayerOpponents; season: string; group: Group } = $props();

	// 沒對過的球隊各項加總是 null
	const detailValue = (col: (typeof details)[number], row: PlayerOpponentRow) =>
		row.games ? col.value(row as Parameters<typeof col.value>[0]) : '—';
</script>

{#snippet rate(row: PlayerOpponentRow, key: (typeof RATE_KEYS)[number])}
	{@const value = row.rates[key]}
	{#if value !== null}
		{@const low = row.low_sample.includes(key)}
		<small class={['rate', { 'low-sample': low }]}>
			{formatMetricValue(key, value)}{#if low}<span class="sr">（次數不到 10 次）</span>{/if}
		</small>
	{/if}
{/snippet}

<section>
	<h2>對各隊數據</h2>
	<SplitTable
		name="對各隊數據"
		{season}
		seasonRows={opponents.season}
		allTimeRows={opponents.allTime}
		note="{allTimeRange(
			opponents.firstSeason,
			opponents.lastSeason
		)}；含季後賽，不含黃金決勝局。次數不到 10 次的比率以淡色顯示。"
	>
		{#snippet table(rows, label)}
			{#key label}
				<ExpandTable
					columns={COLUMNS}
					{rows}
					key={(row) => row.opponent.team_id}
					toggleLabel={(row) => `對${row.opponent.short_name}的詳細數據`}
					aria-label={label}
				>
					{#snippet cells(row)}
						<th scope="row">
							<a href={opponentHref(row.opponent.cup_id, group, row.opponent.team_id)}>{row.opponent.short_name}</a>
						</th>
						<td class="num">{row.games || '—'}</td>
						<td class="num points">{row.total_points ?? '—'}</td>
						<td class="num">{row.attack_points ?? '—'}</td>
						<td class="num">{row.block_points ?? '—'}</td>
						<td class="num">{row.serve_points ?? '—'}</td>
						{#each details as col, i (col.label)}
							<td class="num wide">{detailValue(col, row)}{@render rate(row, RATE_KEYS[i])}</td>
						{/each}
					{/snippet}
					{#snippet detail(row)}
						<dl>
							{#each details as col, i (col.label)}
								<!-- dt 與 dd 之間不能多出空白 -->
								<!-- prettier-ignore -->
								<div><dt>{col.label}</dt><dd>{detailValue(col, row)}{@render rate(row, RATE_KEYS[i])}</dd></div>
							{/each}
						</dl>
					{/snippet}
				</ExpandTable>
			{/key}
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

	section :global(.card) {
		padding: var(--space-2);
	}

	section :global(tr.main) {
		position: relative;
		border-block-start: 1px solid var(--line);
		block-size: 3rem;
	}

	section :global(tr.main:hover),
	section :global(tr.main:focus-within) {
		background: var(--surface-2);
	}

	a {
		color: var(--accent);
		font-weight: 700;
		white-space: nowrap;
	}

	a::after {
		content: '';
		position: absolute;
		inset: 0;
	}

	section :global(tr.main:hover a),
	a:focus-visible {
		text-decoration: underline;
	}

	section :global(button) {
		position: relative;
	}

	section :global(button[aria-label]:hover) {
		color: var(--accent);
	}

	section :global(.detail > td) {
		padding: var(--space-3);
	}

	dl {
		gap: var(--space-2);
	}

	dt {
		font-weight: 600;
	}

	dd {
		font-weight: var(--weight-num);
	}

	.rate {
		display: block;
		font-size: var(--text-md);
		font-weight: 600;
		color: var(--text);
	}

	.rate.low-sample {
		color: var(--text-muted);
	}

	@container (min-width: 21rem) and (max-width: 26rem) {
		section :global(.card) {
			padding-inline: var(--space-1);
		}
		section :global(th:where(:not(.toggle))),
		section :global(td:where(:not(.toggle))) {
			padding-inline: 2px;
		}
		section :global(thead th.num) {
			white-space: normal;
		}
	}

	@container (min-width: 48rem) {
		section :global(table) {
			--wide-cols: table-cell;
			--expander: none;
		}
		section :global(.card) {
			padding: var(--space-3) var(--space-4);
		}
	}
</style>
