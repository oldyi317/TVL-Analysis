<script lang="ts">
	import { resolve } from '$app/paths';
	import { formatMetricValue } from '#lib/advanced.js';
	import EmptyState from './EmptyState.svelte';
	import { visibleRows, type LeaderBoardView } from '#lib/leaders.js';
	import { positionLabel, type Group } from '#lib/site.js';
	import { STAT_LABELS } from '#lib/statLabels.js';
	import RankDot from './RankDot.svelte';
	import TeamBadge from './TeamBadge.svelte';

	let { board, season, group }: { board: LeaderBoardView; season: string; group: Group } = $props();

	const uid = $props.id();
	let open = $state(false);
	let section = $state<HTMLElement>();

	// 收合後把卡片頂端帶回視窗，讀者不會被丟在頁尾
	function toggle() {
		open = !open;
		if (!open) section?.scrollIntoView({ block: 'start' });
	}

	const top = $derived(visibleRows(board.rows));
	const rows = $derived(open ? board.rows : top);
	const hasMakeup = $derived(board.rows.some((r) => r.makeup));
	const scoring = $derived(board.key === 'total_points' && board.rows.some((r) => r.breakdown));
	const expandable = $derived(board.rows.length > top.length);

	const playerHref = (playerId: number) =>
		`${resolve('/[season]/[group]/players/[player]', { season, group, player: String(playerId) })}/`;
</script>

<section id="b-{board.key}" aria-labelledby="{uid}-h" bind:this={section}>
	<h2 id="{uid}-h">{board.label}</h2>
	{#if board.threshold}<p class="threshold">{board.threshold}</p>{/if}
	<div class="card" class:scoring>
		{#if board.rows.length === 0}
			<EmptyState title="尚無球員達門檻" />
		{:else}
			<table class="rank-table" id="{uid}-t">
				<thead>
					<tr>
						<th scope="col" class="rank">名次</th>
						<th scope="col">球員</th>
						<th scope="col" class="num">{board.label}</th>
					</tr>
				</thead>
				<tbody>
					{#each rows as row (row.player_id)}
						{@const parts = scoring && row.breakdown}
						<tr>
							<td class="rank"><RankDot rank={row.rank} /></td>
							<td>
								<a class="player" href={playerHref(row.player_id)} aria-label={row.name} aria-describedby="{uid}-{row.player_id}-info" title={row.name}>
									<span id="{uid}-{row.player_id}-info" hidden>{row.team.short_name}{row.position ? ` · ${positionLabel(row.position)}` : ''}{row.title ? ` · ${row.title}` : ''}{row.makeup ? ' · 補算達標' : ''}</span>
									<TeamBadge team={row.team} size="sm" label={row.team.short_name} />
									<span class="identity">
										<span class="name">{row.name}</span>
										{#if row.title && !parts}<span class="tag tag-glory">{row.title}</span>{/if}
										{#if row.makeup}<span class="tag">補算達標</span>{/if}
										{#if row.position}
											<span class="position">{positionLabel(row.position)}</span>
										{/if}
									</span>
								</a>
							</td>
							{#if parts}
								<td class="num" aria-label={[
									`${board.label} ${row.value} 分`,
									`${STAT_LABELS.attack_points} ${parts.attack_points} 分`,
									`${STAT_LABELS.block_points} ${parts.block_points} 分`,
									`${STAT_LABELS.serve_points} ${parts.serve_points} 分`
								].join('，')}>
									<div class="total">
										{#if row.title}<span class="tag tag-glory">{row.title}</span>{/if}
										{row.value}
									</div>
									<div class="breakdown">
										<span>攻 {parts.attack_points}</span>
										<span>攔 {parts.block_points}</span>
										<span>發 {parts.serve_points}</span>
									</div>
								</td>
							{:else}
								<td class="num">
									{board.kind === 'rate' ? formatMetricValue(board.key, row.value) : row.value}
									{#if board.kind === 'rate'}<span class="sample">{row.numerator}／{row.denominator}</span>{/if}
								</td>
							{/if}
						</tr>
					{/each}
				</tbody>
			</table>
			{#if hasMakeup}
				<p class="note">補算達標：次數未達門檻，但把差額全算失敗後仍居首（MLB 規則 9.22(a) 同款）</p>
			{/if}
			{#if expandable}
				<button type="button" aria-expanded={open} aria-controls="{uid}-t" onclick={toggle}>
					{open ? '收合' : `展開全部（${board.rows.length} 人）`}
				</button>
			{/if}
		{/if}
	</div>
</section>

<style>
	section {
		scroll-margin-block-start: calc(var(--shell-top) + var(--tap) + 2 * var(--space-2) + var(--space-4));
	}

	h2 {
		margin-block: 0 var(--space-3);
	}

	.threshold { margin-block: calc(-1 * var(--space-2)) var(--space-3); }
	.note { margin-block: var(--space-2) 0; }
	.threshold, .sample, .note { font-size: var(--text-sm); font-weight: 600; color: var(--text-muted); }
	.sample { display: block; white-space: nowrap; }

	.card {
		padding-block: var(--space-2);
		padding-inline: var(--space-3);
	}

	/* 表格本身的樣式是 app.css 的 .rank-table，這裡只放排行榜自己的差異。
	   比率榜的項目名最長七個字（每局接發球到位），數值欄表頭要能換行 */
	th.num {
		white-space: normal;
	}

	.card.scoring {
		container-type: inline-size;
		padding-inline: var(--space-3);
	}
	.scoring .rank { inline-size: 2rem; padding-inline: 0; }
	.scoring :is(th, td):nth-child(2) { padding-inline: var(--space-1); }
	.scoring .num {
		inline-size: 9.25rem;
		padding-inline: var(--space-1);
	}
	.scoring .player { gap: var(--space-1); }
	.scoring .name {
		grid-column: 1 / -1;
		white-space: normal;
		overflow-wrap: anywhere;
	}
	.total, .breakdown {
		display: flex;
		flex-wrap: wrap;
		justify-content: flex-end;
		align-items: center;
		column-gap: var(--space-2);
	}
	.breakdown {
		column-gap: var(--space-1);
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}
	.breakdown span { white-space: nowrap; }

	@container (max-width: 16rem) {
		.scoring .num { inline-size: 42%; }
		.scoring .player { flex-wrap: wrap; }
		.scoring .identity { flex-basis: 4.5rem; }
	}

	.identity {
		display: grid;
		grid-template-columns: minmax(0, 1fr) auto;
		align-items: center;
		column-gap: var(--space-1);
		min-inline-size: 0;
		flex: 1;
	}

	.position {
		grid-column: 1 / -1;
		line-height: 1.4;
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	button {
		display: flex;
		align-items: center;
		justify-content: center;
		inline-size: 100%;
		min-block-size: var(--tap);
		margin-block-start: var(--space-1);
		padding: 0;
		border: 0;
		border-block-start: 1px solid var(--line);
		border-radius: 0;
		background: none;
		color: var(--accent);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
		transition: color 160ms ease-out;
	}

	button:hover {
		color: var(--accent-strong);
		text-decoration: underline;
		text-underline-offset: 0.2em;
	}

	@media (min-width: 64rem) {
		.card {
			padding-block: var(--space-3);
			padding-inline: var(--space-4);
		}
	}
</style>
