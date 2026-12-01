<script module lang="ts">
	import { detailCols, type BoxRow } from '#lib/boxScore.js';
	import { positionLabel } from '#lib/site.js';
	import type { ExpandColumn } from './ExpandTable.svelte';

	const DETAIL_COLS = detailCols({ receiveLabel: '接發' });
	const COLUMNS: ExpandColumn[] = [
		{ label: '背號', class: 'num' },
		{ label: '球員', class: 'player' },
		{ label: '得分', class: 'num' },
		{ label: '攻擊', class: 'num' },
		{ label: '攔網', class: 'num' },
		{ label: '發球', class: 'num' },
		...DETAIL_COLS.map((col) => ({ label: col.label, class: 'num', wide: true }))
	];
</script>

<script lang="ts">
	import ExpandTable from './ExpandTable.svelte';

	let { rows, label }: { rows: BoxRow[]; label: string } = $props();
</script>

<div class="scroll">
	<ExpandTable
		columns={COLUMNS}
		{rows}
		key={(row) => row.player_id}
		toggleLabel={(row) => `${row.name}詳細數據`}
		aria-label={label}
	>
		{#snippet cells(row)}
			<td class="num">{row.number ?? '—'}</td>
			<td class="player">
				<div class="who">
					<span class="name">{row.name}</span>
					<span class="pos">{positionLabel(row.position)}</span>
				</div>
			</td>
			<td class="num points">{row.total_points}</td>
			<td class="num">{row.attack_points}</td>
			<td class="num">{row.block_points}</td>
			<td class="num">{row.serve_points}</td>
			{#each DETAIL_COLS as col (col.label)}
				<td class="num wide">{col.value(row)}</td>
			{/each}
		{/snippet}
		{#snippet detail(row)}
			<dl>
				{#each DETAIL_COLS as col (col.label)}
					<div>
						<dt>{col.label}</dt>
						<dd><b>{col.value(row)}</b></dd>
					</div>
				{/each}
			</dl>
		{/snippet}
	</ExpandTable>
</div>

<style>
	.scroll {
		overflow-x: auto;
	}

	.scroll :global(table) {
		font-size: var(--text-md);
	}

	.scroll :global(thead th) {
		border-block-end: 1px solid var(--line);
	}

	.scroll :global(tr.main > td) {
		block-size: 3rem;
		border-block-start: 1px solid var(--line);
	}

	.scroll :global(tbody tr.main:first-child > td) {
		border-block-start: 0;
	}

	td.num {
		line-height: 1;
		white-space: nowrap;
	}

	td.player {
		max-inline-size: 0;
		inline-size: 100%;
	}

	.who {
		display: flex;
		align-items: baseline;
		gap: var(--space-1);
	}

	.name {
		flex: 1 1 auto;
		font-weight: 700;
		min-inline-size: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.pos {
		flex: none;
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	.scroll :global(.detail > td) {
		padding: var(--space-2) var(--space-4) var(--space-4);
	}

	dl {
		gap: var(--space-3);
	}

	dl > div {
		min-inline-size: 0;
	}

	dd b {
		font-size: var(--text-lg);
		font-weight: var(--weight-num);
		line-height: 1.2;
	}

	@media (min-width: 48rem) {
		.scroll :global(table) {
			--wide-cols: table-cell;
			--expander: none;
		}
	}
</style>
