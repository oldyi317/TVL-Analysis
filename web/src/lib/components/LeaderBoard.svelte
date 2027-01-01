<script lang="ts">
	import { formatMetricValue } from '#lib/advanced.js';
	import EmptyState from './EmptyState.svelte';
	import { visibleRows, type LeaderBoardView } from '#lib/leaders.js';
	import { detailLink } from '#lib/links.js';
	import { positionLabel, type Group } from '#lib/site.js';
	import { STAT_LABELS } from '#lib/statLabels.js';
	import RankDot from './RankDot.svelte';
	import TeamBadge from './TeamBadge.svelte';

	let {
		board,
		season,
		group,
		empty = '尚無球員達門檻'
	}: { board: LeaderBoardView; season: string; group: Group; empty?: string } = $props();

	// 分項在列裡只放一個字，完整項目名留給讀屏軟體
	const BREAKDOWN = [
		['attack_points', '攻'],
		['block_points', '攔'],
		['serve_points', '發']
	] as const;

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

	const playerHref = (playerId: number) => detailLink({ season, group }, 'players', playerId);
</script>

<section id="b-{board.key}" aria-labelledby="{uid}-h" bind:this={section}>
	<h2 id="{uid}-h">{board.label}</h2>
	{#if board.threshold}<p class="threshold">{board.threshold}</p>{/if}
	<div class="card" class:scoring>
		{#if board.rows.length === 0}
			<EmptyState title={empty} />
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
								<a
									class="player"
									href={playerHref(row.player_id)}
									aria-label={row.name}
									aria-describedby="{uid}-{row.player_id}-info"
									title={row.name}
								>
									<span id="{uid}-{row.player_id}-info" hidden>
										{row.team.short_name}{row.position ? ` · ${positionLabel(row.position)}` : ''}{row.title
											? ` · ${row.title}`
											: ''}{row.makeup ? ' · 補算達標' : ''}
									</span>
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
							<td class="num">
								{#if parts}
									<span class="total">
										{#if row.title}<span class="tag tag-glory">{row.title}</span>{/if}
										{row.value}
									</span>
									<span class="sample breakdown">
										{#each BREAKDOWN as [key, short] (key)}
											<span class="part">
												<span class="sr">{STAT_LABELS[key]}</span><span aria-hidden="true">{short}</span><span>
													{parts[key]}
												</span>
											</span>
										{/each}
									</span>
								{:else}
									{board.kind === 'rate' ? formatMetricValue(board.key, row.value) : row.value}
									{#if board.kind === 'rate'}<span class="sample">{row.numerator}／{row.denominator}</span>{/if}
								{/if}
							</td>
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

	.threshold {
		margin-block: calc(-1 * var(--space-2)) var(--space-3);
	}
	.note {
		margin-block: var(--space-2) 0;
	}
	.threshold,
	.sample,
	.note {
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}
	.sample {
		display: block;
		white-space: nowrap;
	}

	.card {
		container-type: inline-size;
		padding-block: var(--space-2);
		padding-inline: var(--space-3);
	}

	/* 表格本身的樣式是 app.css 的 .rank-table，這裡只放排行榜自己的差異。
	   比率榜的項目名最長七個字（每局接發球到位），數值欄表頭要能換行 */
	th.num {
		white-space: normal;
	}

	/* 總得分榜：數值下方一行放攻、攔、發三個分項，寫法比照比率榜的分子／分母。
	   名次表是 fixed layout，欄寬取自表頭；表頭與分項同為 text-sm、600，
	   所以數值欄的寬度直接用分項那一行的字寬來算：三組「一個字＋0.25em＋數字」，數字共七位
	   （攻三位、攔與發各兩位，歷年最大是 498、89、41），加兩個間距與左右內距。
	   字與數字之間用 gap 而不是空白字元，空白的寬度各字型不同，算不準。
	   多欄版面時這張卡佔兩欄（排行榜頁的 .wide），卡片才夠寬放這一行 */
	.card.scoring {
		padding-inline: var(--space-3);
	}
	/* 320px 的手機：內距再縮一級，三個字的姓名才不折行 */
	@media (max-width: 22.5rem) {
		.card.scoring {
			padding-inline: var(--space-2);
		}
	}
	.scoring .rank {
		inline-size: 2rem;
		padding-inline: 0;
	}
	.scoring :is(th, td):nth-child(2) {
		padding-inline: var(--space-1);
	}
	.scoring .num {
		padding-inline: var(--space-1);
	}
	.scoring th.num {
		inline-size: calc(3.75em + 7ch + 2 * var(--space-2) + 2 * var(--space-1));
	}
	.scoring .player {
		gap: var(--space-1);
	}
	.scoring .name {
		grid-column: 1 / -1;
		white-space: normal;
		overflow-wrap: anywhere;
	}
	.total,
	.breakdown {
		display: flex;
		justify-content: flex-end;
		align-items: center;
		column-gap: var(--space-2);
	}
	.part {
		display: inline-flex;
		justify-content: flex-end;
		gap: 0.25em;
		min-inline-size: calc(1.25em + 2ch);
	}
	.part:first-child {
		min-inline-size: calc(1.25em + 3ch);
	}

	.sr {
		position: absolute;
		inline-size: 1px;
		block-size: 1px;
		overflow: hidden;
		clip-path: inset(50%);
		white-space: nowrap;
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

	/* 卡片內容寬不到 20rem 時，姓名那一行放了標籤就剩不到五個字寬：標籤移到位置那一行。
	   名次欄、球員欄內距與隊徽間距比照總得分榜縮小，最窄的卡（320px 手機、640px 兩欄）
	   那一行才放得下位置加四個字的「補算達標」 */
	@container (width < 20rem) {
		.rank {
			inline-size: 2rem;
			padding-inline: 0;
		}
		:is(th, td):nth-child(2) {
			padding-inline: var(--space-1);
		}
		.player {
			gap: var(--space-1);
		}
		.identity {
			grid-template-columns: auto minmax(0, 1fr);
		}
		.name {
			grid-column: 1 / -1;
		}
		.position {
			grid-column: 1;
			grid-row: 2;
		}
		.identity .tag {
			grid-column: 2;
			grid-row: 2;
			justify-self: start;
		}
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
