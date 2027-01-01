<script module lang="ts">
	import type { SetRecordKey, StandingsRow } from '#lib/site.js';
	import type { ExpandColumn } from './ExpandTable.svelte';

	const RECORD_KEYS: SetRecordKey[] = ['3-0', '3-1', '3-2', '2-3', '1-3', '0-3'];

	const columnsFor = (extendedSets: boolean): ExpandColumn[] => [
		{ label: '名次', class: 'rank' },
		{ label: '隊伍', class: 'team' },
		{ label: '勝', class: 'num' },
		{ label: '敗', class: 'num' },
		{ label: '勝率', class: 'num', wide: true },
		{ label: '積分', class: 'num' },
		...RECORD_KEYS.map((key) => ({ label: key, class: 'num', wide: true })),
		{ label: '勝局', class: 'num', wide: true },
		{ label: '敗局', class: 'num', wide: true },
		{ label: '局數比', class: 'num', wide: true },
		...(extendedSets ? [{ label: '延長局', class: 'num', wide: true }] : []),
		{ label: '得分', class: 'num', wide: true },
		{ label: '失分', class: 'num', wide: true },
		{ label: '得失分比', class: 'num', wide: true },
		{ label: '近五場', wide: true }
	];

	function ratio(value: number | null): string {
		return value === null ? '—' : value.toFixed(3);
	}

	const extendedRecord = (row: StandingsRow) => `${row.extended_sets_won}-${row.extended_sets_lost}`;

	const keyOf = (row: StandingsRow) => `${row.team.group}-${row.team.team_id}`;
</script>

<script lang="ts">
	import { EXTENDED_SET_NOTE } from '#lib/site.js';
	import DataNote from './DataNote.svelte';
	import ExpandTable from './ExpandTable.svelte';
	import TeamBadge from './TeamBadge.svelte';

	let { rows, note, extendedSets = false }: { rows: StandingsRow[]; note?: string; extendedSets?: boolean } = $props();
</script>

{#snippet last5Tags(row: StandingsRow)}
	{#if row.last5.length === 0}
		—
	{:else}
		<span class="tags">
			{#each row.last5 as result, i (i)}
				<span class="tag" class:w={result === 'W'} class:l={result === 'L'}>
					{result === 'W' ? '勝' : '敗'}
				</span>
			{/each}
		</span>
	{/if}
{/snippet}

{#if note}
	<div class="note"><DataNote text={note} /></div>
{/if}

<div class="standings">
	<div class="card">
		<div class="scroll">
			<ExpandTable
				columns={columnsFor(extendedSets)}
				{rows}
				key={keyOf}
				toggleLabel={(row) => `${row.team.short_name}詳細數據`}
			>
				{#snippet cells(row)}
					<td class="rank"><span class="pos" class:top={row.rank <= 3}>{row.rank}</span></td>
					<td class="team">
						<span class="team-cell">
							<TeamBadge team={row.team} size="sm" />
							<span class="name">{row.team.short_name}</span>
						</span>
					</td>
					<td class="num wins">{row.wins}</td>
					<td class="num">{row.losses}</td>
					<td class="num wide small">{ratio(row.win_pct)}</td>
					<td class="num">{row.points}</td>
					{#each RECORD_KEYS as key (key)}
						<td class="num wide small">{row.set_record[key]}</td>
					{/each}
					<td class="num wide small">{row.sets_won}</td>
					<td class="num wide small">{row.sets_lost}</td>
					<td class="num wide small">{ratio(row.set_ratio)}</td>
					{#if extendedSets}
						<td class="num wide small">{extendedRecord(row)}</td>
					{/if}
					<td class="num wide small">{row.points_for}</td>
					<td class="num wide small">{row.points_against}</td>
					<td class="num wide small">{ratio(row.point_ratio)}</td>
					<td class="wide">{@render last5Tags(row)}</td>
				{/snippet}
				{#snippet detail(row)}
					<dl>
						<div class="full">
							<dt>局數比分布</dt>
							<dd class="records">
								{#each RECORD_KEYS as key (key)}
									<span><span class="k">{key}</span> <b>{row.set_record[key]}</b></span>
								{/each}
							</dd>
						</div>
						<div>
							<dt>勝率</dt>
							<dd><b>{ratio(row.win_pct)}</b></dd>
						</div>
						<div>
							<dt>局數比</dt>
							<dd><b>{ratio(row.set_ratio)}</b></dd>
						</div>
						{#if extendedSets}
							<div>
								<dt>延長局</dt>
								<dd><b>{extendedRecord(row)}</b></dd>
							</div>
						{/if}
						<div>
							<dt>勝局／敗局</dt>
							<dd><b>{row.sets_won}／{row.sets_lost}</b></dd>
						</div>
						<div>
							<dt>得失分比</dt>
							<dd><b>{ratio(row.point_ratio)}</b></dd>
						</div>
						<div>
							<dt>得分／失分</dt>
							<dd><b>{row.points_for}／{row.points_against}</b></dd>
						</div>
						<div class="full">
							<dt>近五場</dt>
							<dd>{@render last5Tags(row)}</dd>
						</div>
					</dl>
				{/snippet}
			</ExpandTable>
		</div>
	</div>
	{#if extendedSets}
		<div class="foot-note"><DataNote text={EXTENDED_SET_NOTE} /></div>
	{/if}
</div>

<style>
	.note {
		margin-block-end: var(--space-3);
	}

	.foot-note {
		margin-block-start: var(--space-3);
	}

	.card {
		min-inline-size: 0;
		max-inline-size: 100%;
		padding: var(--space-2) var(--space-3);
	}

	.scroll {
		min-inline-size: 0;
		max-inline-size: 100%;
		overflow-x: auto;
	}

	.scroll :global(table) {
		font-size: var(--text-md);
	}

	.scroll :global(thead th) {
		padding: var(--space-2);
		border-block-end: 1px solid var(--line);
	}

	.scroll :global(thead th.toggle) {
		padding: 0;
	}

	td {
		padding: var(--space-1) var(--space-2);
	}

	.scroll :global(tr.main > td) {
		block-size: 3rem;
		border-block-end: 1px solid var(--line);
	}

	.scroll :global(tbody tr.main:nth-last-child(2) > td),
	.scroll :global(tbody tr.main.expanded > td) {
		border-block-end: 0;
	}

	.scroll :global(.rank) {
		text-align: center;
	}

	td.num {
		color: var(--text);
	}

	td.wins {
		font-weight: 800;
	}

	td.small {
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	.pos {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		inline-size: 1.5rem;
		block-size: 1.5rem;
		border-radius: 50%;
		font-weight: 700;
	}

	.pos.top {
		background: var(--accent-tint);
		color: var(--accent);
	}

	.team-cell {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		white-space: nowrap;
	}

	.name {
		font-weight: 700;
	}

	.scroll :global(.detail > td) {
		padding: var(--space-3) var(--space-4) var(--space-4);
		border-end-start-radius: var(--radius-md);
		border-end-end-radius: var(--radius-md);
	}

	dl {
		gap: var(--space-3);
	}

	dl > div {
		min-inline-size: 0;
	}

	.full {
		grid-column: 1 / -1;
	}

	dd b {
		font-size: var(--num-md);
		font-weight: var(--weight-num);
		line-height: 1.2;
	}

	.records {
		display: grid;
		grid-template-columns: repeat(3, 1fr);
		gap: var(--space-1) var(--space-3);
	}

	.k {
		color: var(--text-muted);
	}

	.tags {
		display: inline-flex;
		gap: var(--space-1);
	}

	.tags .tag {
		padding: 0 var(--space-2);
	}

	.tag.w {
		background: var(--win-tint);
		color: var(--win);
	}

	.tag.l {
		background: var(--loss-tint);
		color: var(--loss);
	}

	.standings {
		container: standings / inline-size;
	}

	@container standings (min-width: 44rem) {
		.card {
			padding: var(--space-3) var(--space-4);
		}

		.scroll :global(table) {
			--wide-cols: table-cell;
			--expander: none;
		}

		.scroll :global(.wide) {
			padding-inline: 0.375rem;
		}

		.scroll :global(tbody tr.main:nth-last-child(2) > td) {
			border-block-end: 0;
		}
	}
</style>
