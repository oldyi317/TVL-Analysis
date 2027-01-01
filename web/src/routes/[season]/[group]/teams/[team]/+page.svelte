<script lang="ts">
	import { tick } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import TeamBadge from '#lib/components/TeamBadge.svelte';
	import ChartFrame from '#lib/components/ChartFrame.svelte';
	import DataNote from '#lib/components/DataNote.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import Icon from '#lib/components/Icon.svelte';
	import MatchLink from '#lib/components/MatchLink.svelte';
	import PlayerLink from '#lib/components/PlayerLink.svelte';
	import SplitTable from '#lib/components/SplitTable.svelte';
	import { foldedMatches, isPlayed, stageLabel, WIN_PROB_NOTE } from '#lib/match.js';
	import { detailLink, sectionLink } from '#lib/links.js';
	import { allTimeRange } from '#lib/teamOpponents.js';
	import { EXTENDED_SET_NOTE, GROUP_LABEL, seasons } from '#lib/site.js';
	import {
		metricLabel,
		metricsConclusion,
		metricsDotOption,
		metricsTable,
		OPPONENT_ERROR_NOTE,
		SCORE_SOURCES,
		scoringConclusion,
		scoringDotOption,
		scoringKeys,
		scoringLabel,
		scoringTable,
		sourcesBarOption,
		sourcesConclusion,
		sourcesHeight,
		sourcesTable,
		TEAM_METRIC_KEYS,
		teamTrendOption,
		trendConclusion,
		trendTable,
		type ScoringMode,
		type TeamMetricKey
	} from '#lib/teamAdvanced.js';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const CIRC = 2 * Math.PI * 34;

	const team = $derived(data.team);
	const backHref = $derived(sectionLink({ season: data.season.name, group: data.group }, 'teams'));

	const hasUnplayed = $derived(data.matches.some((m) => !isPlayed(m)));

	const comparison = $derived(data.comparison);
	const teamName = (id: number) => data.teamNames[id] ?? `球隊 ${id}`;
	const metricsOption = $derived(comparison ? metricsDotOption(comparison, teamName) : null);
	const sourcesOption = $derived(comparison ? sourcesBarOption(comparison, teamName) : null);
	let scoringMode = $state<ScoringMode>('per_set');
	const scoringOption = $derived(comparison ? scoringDotOption(comparison, scoringMode, teamName) : null);
	let trendMetric = $state<TeamMetricKey>('attack_success_rate');
	const trendOption = $derived(comparison ? teamTrendOption(comparison.team, trendMetric, teamName) : null);

	const uid = $props.id();
	const expanded = $derived(Boolean(page.state?.matchesExpanded));
	const folded = $derived(foldedMatches(data.matches));
	const visibleMatches = $derived(expanded ? data.matches : folded);
	const expandable = $derived(data.matches.length > folded.length);

	// 切換過展開的這份賽事不再播進場動畫；換頁會載入新的一份
	let toggled = $state.raw<readonly unknown[]>();
	const animateCards = $derived(toggled !== data.matches);

	let matchesHeading = $state<HTMLHeadingElement>();
	let matchList = $state<HTMLOListElement>();
	let toggleButton = $state<HTMLButtonElement>();

	function pickAnchor(): Element | undefined {
		const items = matchList ? Array.from(matchList.children) : [];
		const visible = items.find((el) => {
			const { top, bottom } = el.getBoundingClientRect();
			return bottom > 0 && top < window.innerHeight;
		});
		return visible ?? toggleButton;
	}

	async function toggleMatches() {
		const next = !expanded;
		toggled = data.matches;
		const anchor = next ? pickAnchor() : undefined;
		const beforeTop = anchor?.getBoundingClientRect().top ?? 0;
		await goto(location.href, {
			state: { matchesExpanded: next },
			shallow: true,
			replace: true
		});
		await tick();
		if (!next) return matchesHeading?.scrollIntoView({ block: 'start' });
		if (anchor) window.scrollBy(0, anchor.getBoundingClientRect().top - beforeTop);
	}

	const pair = (a: number | null, b: number | null) => (a === null || b === null ? '—' : `${a}–${b}`);

	function opponentHref(cupId: number, teamId: number): string {
		const season = seasons.find((s) => s.cup_id === cupId)!.name;
		return detailLink({ season, group: data.group }, 'teams', teamId);
	}

	function matchHref(gameId: number): string {
		return detailLink({ season: data.season.name, group: data.group }, 'matches', gameId);
	}
</script>

<SiteHead title="{team.name}｜{data.season.name} {GROUP_LABEL[data.group]} 球隊｜VStat 企排" />

<a class="back" href={backHref}>
	<Icon name="chevron-left" size={16} />
	球隊列表
</a>

<header class="rise">
	<TeamBadge team={data.seasonTeam} size="xl" label="{data.seasonTeam.name}隊徽" />
	<div class="title">
		<h1>{team.name}</h1>
		<p class="sub">{team.short_name === team.name ? '' : `${team.short_name}・`}{GROUP_LABEL[data.group]}</p>
		{#if data.formerNames.length > 0}
			<p class="former">
				曾用名：{data.formerNames.map((f) => `${f.name}（${f.seasons.join('、')}）`).join('；')}
			</p>
		{/if}
	</div>
</header>

<h2>戰績</h2>
{#if data.standing}
	<div class="stats rise" style:--i="1">
		<div class="rank card">
			<span class="label">名次</span>
			<span class="num">{data.standing.rank}</span>
		</div>
		<div class="stat-tile" style:--tile="var(--tile-1)">
			<span class="label">勝</span>
			<span class="value">{data.standing.wins}</span>
		</div>
		<div class="stat-tile" style:--tile="var(--tile-2)">
			<span class="label">敗</span>
			<span class="value">{data.standing.losses}</span>
		</div>
		<div class="stat-tile" style:--tile="var(--tile-3)">
			<span class="label">積分</span>
			<span class="value">{data.standing.points}</span>
		</div>
		{#if data.standing.win_pct !== null && data.standing.win_pct !== undefined}
			{@const pct = Math.round(data.standing.win_pct * 100)}
			<div class="donut card" role="group" aria-label="勝率">
				<svg viewBox="0 0 88 88" width="88" height="88" aria-hidden="true">
					<circle cx="44" cy="44" r="34" fill="none" stroke="var(--accent-tint)" stroke-width="10" />
					<circle
						class="arc"
						cx="44"
						cy="44"
						r="34"
						fill="none"
						stroke="var(--accent)"
						stroke-width="10"
						stroke-linecap="round"
						stroke-dasharray={CIRC}
						style:--target={CIRC * (1 - pct / 100)}
						style:--circ={CIRC}
						transform="rotate(-90 44 44)"
					/>
				</svg>
				<span class="pct"><b>{pct}%</b><span>勝率</span></span>
			</div>
		{/if}
	</div>
	<p class="extended">
		延長局 <b>{data.standing.extended_sets_won}</b> 勝 <b>{data.standing.extended_sets_lost}</b> 敗
	</p>
	<div class="note"><DataNote text={EXTENDED_SET_NOTE} /></div>
{:else}
	<EmptyState title="本季尚無戰績" />
{/if}

<h2>對各隊戰績</h2>
{#key data.opponents}
	<SplitTable
		name="對各隊戰績"
		season={data.season.name}
		seasonRows={data.opponents.season}
		allTimeRows={data.opponents.allTime}
		note="{allTimeRange(data.opponents.firstSeason, data.opponents.lastSeason)}；只計例行賽。"
	>
		{#snippet table(rows, label)}
			<table class="split-table versus" aria-label={label}>
				<thead>
					<tr>
						<th scope="col">對手</th>
						<th scope="col" class="num">場數</th>
						<th scope="col" class="num">勝–敗</th>
						<th scope="col" class="num">勝局–敗局</th>
						<th scope="col" class="num">得分–失分</th>
					</tr>
				</thead>
				<tbody>
					{#each rows as row (row.opponent.team_id)}
						<tr>
							<th scope="row">
								<a href={opponentHref(row.opponent.cup_id, row.opponent.team_id)}>{row.opponent.short_name}</a>
							</th>
							<td class="num">{row.games || '—'}</td>
							<td class="num">{pair(row.wins, row.losses)}</td>
							<td class="num">{pair(row.sets_won, row.sets_lost)}</td>
							<td class="num">{pair(row.points_for, row.points_against)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{/snippet}
	</SplitTable>
{/key}

<h2 class="matches-heading" bind:this={matchesHeading}>賽事</h2>
{#if data.matches.length === 0}
	<EmptyState title="尚無賽事" />
{:else}
	<ol class="cards" id="{uid}-matches" bind:this={matchList}>
		{#each visibleMatches as match, i (match.game_id)}
			<li class:rise={animateCards} style:--i={animateCards ? Math.min(i, 5) : undefined}>
				<MatchLink href={matchHref(match.game_id)} {match} stage={stageLabel(match.stage, match.week)} />
			</li>
		{/each}
	</ol>
	{#if expandable}
		<button
			type="button"
			class="matches-toggle"
			aria-expanded={expanded}
			aria-controls="{uid}-matches"
			bind:this={toggleButton}
			onclick={toggleMatches}
		>
			{expanded ? '收合' : `展開全部（${data.matches.length} 場）`}
		</button>
	{/if}
	{#if hasUnplayed}
		<div class="note"><DataNote text={WIN_PROB_NOTE} /></div>
	{/if}
{/if}

<h2>進階數據</h2>
<ChartFrame
	title="得分來源組成"
	games={comparison?.team.games ?? 0}
	conclusion={comparison ? sourcesConclusion(comparison) : null}
	option={sourcesOption}
	emptyTitle="本季尚無單場數據"
	note="本隊在最上面，其他隊半透明；每條是該隊整季得分的四種來源佔比。{OPPONENT_ERROR_NOTE}。"
	height={comparison ? sourcesHeight(comparison) : undefined}
>
	{#snippet table()}
		{#if comparison}
			<table aria-label="得分來源組成">
				<thead>
					<tr>
						<th scope="col">球隊</th>
						{#each SCORE_SOURCES as source (source.key)}
							<th scope="col" class="num">{source.label}</th>
						{/each}
						<th scope="col" class="num">比分總分</th>
					</tr>
				</thead>
				<tbody>
					{#each sourcesTable(comparison, teamName) as row (row.team_id)}
						<tr>
							<th scope="row">
								{row.name}{#if row.isTeam}<span class="self">（本隊）</span>{/if}
							</th>
							{#each row.cells as cell (cell.key)}
								<td class="num">{cell.points}<span class="rank">{cell.share}</span></td>
							{/each}
							<td class="num">{row.total}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{/if}
	{/snippet}
</ChartFrame>
<ChartFrame
	title="每局與場均得分對照組內各隊"
	games={comparison?.team.games ?? 0}
	conclusion={comparison ? scoringConclusion(comparison, scoringMode) : null}
	option={scoringOption}
	emptyTitle="本季尚無單場數據"
	note="每列由左到右是組內最低到最高；大而實心的點是本隊，小而半透明的點是組內其他隊。場均會受一場打幾局影響，跨隊比以每局為準。{OPPONENT_ERROR_NOTE}。"
	height="17rem"
>
	{#snippet controls()}
		{#if comparison}
			<div class="segments" role="group" aria-label="得分量基準">
				<button
					type="button"
					aria-pressed={scoringMode === 'per_set' ? 'true' : 'false'}
					onclick={() => (scoringMode = 'per_set')}
				>
					每局
				</button>
				<button
					type="button"
					aria-pressed={scoringMode === 'per_game' ? 'true' : 'false'}
					onclick={() => (scoringMode = 'per_game')}
				>
					場均
				</button>
			</div>
		{/if}
	{/snippet}
	{#snippet table()}
		{#if comparison}
			<table aria-label="每局與場均得分對照組內各隊">
				<thead>
					<tr>
						<th scope="col">球隊</th>
						{#each scoringKeys(scoringMode) as key (key)}
							<th scope="col" class="num">{scoringLabel(key)}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each scoringTable(comparison, scoringMode, teamName) as row (row.team_id)}
						<tr>
							<th scope="row">
								{row.name}{#if row.isTeam}<span class="self">（本隊）</span>{/if}
							</th>
							{#each row.cells as cell (cell.key)}
								<td class="num">{cell.value}<span class="rank">{cell.rank}</span></td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		{/if}
	{/snippet}
</ChartFrame>
<ChartFrame
	title="球隊指標對照組內各隊"
	games={comparison?.team.games ?? 0}
	conclusion={comparison ? metricsConclusion(comparison) : null}
	option={metricsOption}
	emptyTitle="本季尚無單場數據"
	note="每列一項球隊指標，由左到右是組內最低到最高；大而實心的點是本隊，小而半透明的點是組內其他隊。"
	height="20rem"
>
	{#snippet table()}
		{#if comparison}
			<table aria-label="球隊指標對照組內各隊">
				<thead>
					<tr>
						<th scope="col">球隊</th>
						{#each TEAM_METRIC_KEYS as key (key)}
							<th scope="col" class="num">{metricLabel(key)}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each metricsTable(comparison, teamName) as row (row.team_id)}
						<tr>
							<th scope="row">
								{row.name}{#if row.isTeam}<span class="self">（本隊）</span>{/if}
							</th>
							{#each row.cells as cell (cell.key)}
								<td class="num">{cell.value}<span class="rank">{cell.rank}</span></td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		{/if}
	{/snippet}
</ChartFrame>

<ChartFrame
	title="球隊逐場趨勢"
	games={comparison?.team.games ?? 0}
	conclusion={comparison ? trendConclusion(comparison.team, trendMetric) : null}
	option={trendOption}
	emptyTitle="本季尚無單場數據"
	note="依日期排列本隊每場的球隊指標，不含黃金決勝局；某場該項分母為 0 時不畫點。"
>
	{#snippet controls()}
		{#if comparison}
			<div class="metrics" role="group" aria-label="選擇逐場趨勢指標">
				{#each TEAM_METRIC_KEYS as key (key)}
					<button
						type="button"
						class="chip"
						aria-pressed={trendMetric === key ? 'true' : 'false'}
						onclick={() => (trendMetric = key)}
					>
						{metricLabel(key)}
					</button>
				{/each}
			</div>
		{/if}
	{/snippet}
	{#snippet table()}
		{#if comparison}
			<table aria-label="球隊逐場趨勢">
				<thead>
					<tr>
						<th scope="col">日期</th>
						<th scope="col">對手</th>
						{#each TEAM_METRIC_KEYS as key (key)}
							<th scope="col" class="num">{metricLabel(key)}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each trendTable(comparison.team, teamName) as row (row.game_id)}
						<tr>
							<th scope="row">{row.date}</th>
							<td>{row.opponent}</td>
							{#each row.cells as cell (cell.key)}
								<td class="num">{cell.value}</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		{/if}
	{/snippet}
</ChartFrame>

<h2>{data.roster?.kind === 'season' ? '賽季報名名單' : '週登錄'}</h2>
{#if data.roster}
	<div class="card">
		<p class="week">
			{data.roster.week_label ?? '官網公布的整季報名名單，尚無週登錄資料'}{data.roster.week_start_date
				? `（${data.roster.week_start_date}）`
				: ''}
		</p>
		<ul class="players">
			{#each data.roster.players as player (player.player_id)}
				<li>
					<PlayerLink season={data.season.name} group={data.group} player={{ ...player, team: data.seasonTeam }} />
				</li>
			{/each}
		</ul>
	</div>
{:else}
	<EmptyState title="這一季沒有週登錄資料" hint="有登錄資料後就會出現" />
{/if}

<style>
	/* 表格骨架在 app.css 的 .split-table；這裡只有對手欄 */
	.versus tbody th {
		white-space: normal;
	}

	.versus a {
		display: flex;
		align-items: center;
		min-inline-size: 3em;
		min-block-size: var(--tap);
		font-weight: 700;
		text-wrap: balance;
	}

	.versus a:hover {
		color: var(--accent);
		text-decoration: underline;
	}

	.metrics {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-1);
		margin-block-end: var(--space-2);
	}

	.note {
		margin-block: var(--space-3) 0;
	}

	.extended {
		margin-block: var(--space-3) 0;
	}

	.back {
		display: none;
		align-items: center;
		gap: var(--space-1);
		min-block-size: var(--tap);
		color: var(--accent);
		font-weight: 600;
	}

	@media (min-width: 64rem) {
		.back {
			display: inline-flex;
		}
	}

	.back:hover {
		color: var(--accent-strong);
		text-decoration: underline;
	}

	.back :global(svg) {
		flex: none;
	}

	header {
		display: flex;
		align-items: center;
		gap: var(--space-4);
		margin-block: var(--space-2) var(--space-4);
	}

	.title {
		min-inline-size: 0;
	}

	h1 {
		margin: 0;
	}

	.sub,
	.former {
		margin: var(--space-1) 0 0;
		color: var(--text-muted);
	}

	.former {
		font-size: var(--text-sm);
		font-weight: 600;
	}

	h2 {
		margin-block: var(--space-6) var(--space-3);
	}

	.matches-heading {
		scroll-margin-block-start: calc(var(--shell-top) + var(--space-4));
	}

	.matches-toggle {
		display: flex;
		align-items: center;
		justify-content: center;
		inline-size: 100%;
		min-block-size: var(--tap);
		margin-block-start: var(--space-3);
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

	.matches-toggle:hover {
		color: var(--accent-strong);
		text-decoration: underline;
		text-underline-offset: 0.2em;
	}

	.stats {
		display: grid;
		grid-template-columns: repeat(6, minmax(0, 1fr));
		gap: var(--space-3);
	}

	.rank,
	.donut {
		grid-column: span 3;
	}

	.rank {
		order: 1;
	}

	.donut {
		order: 2;
	}

	.stat-tile {
		grid-column: span 2;
		order: 3;
	}

	.rank {
		display: grid;
		align-content: center;
		gap: var(--space-1);
		padding: var(--space-3);
	}

	.rank .label {
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	.rank .num {
		font-size: var(--num-lg);
		font-weight: 800;
	}

	.stat-tile {
		padding: var(--space-3);
	}

	.stat-tile .label {
		font-size: var(--text-sm);
		font-weight: 700;
		opacity: 0.9;
	}

	.stat-tile .value {
		font-size: var(--num-md);
		font-weight: 800;
		line-height: 1.1;
	}

	.donut {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: var(--space-3);
		padding: var(--space-3);
	}

	.donut svg {
		flex: none;
		inline-size: 4rem;
		block-size: 4rem;
	}

	.arc {
		stroke-dashoffset: var(--target);
		animation: fill 600ms ease-out both;
	}

	@keyframes fill {
		from {
			stroke-dashoffset: var(--circ);
		}
		to {
			stroke-dashoffset: var(--target);
		}
	}

	.pct {
		display: grid;
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.pct b {
		color: var(--text);
		font-size: var(--num-md);
		font-weight: 800;
		line-height: 1.2;
	}

	.cards,
	.players {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: var(--space-3);
	}

	.players {
		grid-template-columns: repeat(2, minmax(0, 1fr));
	}

	.week {
		margin: 0 0 var(--space-3);
		color: var(--text-muted);
	}

	@media (min-width: 40rem) {
		.stat-tile {
			padding: var(--space-4);
		}

		.stat-tile .value {
			font-size: var(--num-lg);
		}
	}

	@media (min-width: 64rem) {
		.stats {
			grid-template-columns: 7rem repeat(3, minmax(0, 1fr)) 11rem;
		}

		.rank,
		.donut,
		.stat-tile {
			grid-column: auto;
			order: 0;
		}

		.cards {
			grid-template-columns: repeat(2, minmax(0, 1fr));
			gap: var(--space-4);
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.arc {
			animation: none;
		}
	}
</style>
