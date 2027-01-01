<script lang="ts">
	import BoxScoreTable from '#lib/components/BoxScoreTable.svelte';
	import ChartFrame from '#lib/components/ChartFrame.svelte';
	import DataNote from '#lib/components/DataNote.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import Icon from '#lib/components/Icon.svelte';
	import MatchCard from '#lib/components/MatchCard.svelte';
	import MatchTopPerformers from '#lib/components/MatchTopPerformers.svelte';
	import PostgameComparison from '#lib/components/PostgameComparison.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import type { BoxRow } from '#lib/boxScore.js';
	import { resolveMatchCard } from '#lib/currentScores.js';
	import { createCurrentScores } from '#lib/currentScores.svelte.js';
	import { headToHeadText, isPlayed, stageLabel, WIN_PROB_NOTE } from '#lib/match.js';
	import { sectionLink } from '#lib/links.js';
	import { GROUP_LABEL } from '#lib/site.js';
	import { pregameBarOption, pregameConclusion, pregameTable } from '#lib/teamAdvanced.js';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const match = $derived(data.match);
	const played = $derived(isPlayed(match));
	const currentScores = createCurrentScores(() => ({ group: data.group, matches: [data.match] }));
	const currentScore = $derived(currentScores.of(match.game_id));
	const showWinProbNote = $derived(resolveMatchCard(match, currentScore).showWinProb);
	const PREGAME_TITLE = '兩隊球隊指標對照';
	const homeTotal = $derived(match.sets.reduce((sum, [h]) => sum + h, 0));
	const awayTotal = $derived(match.sets.reduce((sum, [, a]) => sum + a, 0));
	const names = $derived({ home: match.home.short_name, away: match.away.short_name });
	const pregame = $derived(data.pregame?.comparison ?? null);
	const pregameOption = $derived(
		pregame ? pregameBarOption(pregame, names, { home: match.home.color, away: match.away.color }) : null
	);
	const backHref = $derived(
		sectionLink({ season: data.season.name, group: data.group }, 'matches', { date: match.date })
	);
</script>

{#snippet sideTables(sides: { home: BoxRow[]; away: BoxRow[] }, suffix: string)}
	<h3>{match.home.short_name}</h3>
	<div class="card table-card"><BoxScoreTable rows={sides.home} label="{match.home.short_name} {suffix}" /></div>
	<h3>{match.away.short_name}</h3>
	<div class="card table-card"><BoxScoreTable rows={sides.away} label="{match.away.short_name} {suffix}" /></div>
{/snippet}

<SiteHead
	title="{match.home.short_name} 對 {match.away.short_name} {match.date}｜{data.season.name} {GROUP_LABEL[
		data.group
	]} 賽事｜VStat 企排"
/>

<a class="back" href={backHref}>
	<Icon name="chevron-left" size={18} />
	賽事列表
</a>

<h1>{match.home.short_name} 對 {match.away.short_name}</h1>

<MatchCard {match} stage={stageLabel(match.stage, match.week)} showSets={false} {currentScore} />

{#if data.pregame}
	{#if showWinProbNote}
		<div class="note"><DataNote text={WIN_PROB_NOTE} /></div>
	{/if}

	<h2>賽前對戰比較</h2>
	<ChartFrame
		title={PREGAME_TITLE}
		games={pregame
			? [
					{ name: names.home, games: pregame.home.games },
					{ name: names.away, games: pregame.away.games }
				]
			: 0}
		conclusion={pregame ? pregameConclusion(pregame, names.home, names.away) : null}
		option={pregameOption}
		emptyTitle="至少一隊本季尚無單場數據"
		note="截至目前的本季數據。每列一項球隊指標，左邊是{names.home}、右邊是{names.away}，長條以組內最高為滿格。"
		height="20rem"
	>
		{#snippet table()}
			{#if pregame}
				<table aria-label={PREGAME_TITLE}>
					<thead>
						<tr>
							<th scope="col">指標</th>
							<th scope="col" class="num">{names.home}</th>
							<th scope="col" class="num">{names.away}</th>
						</tr>
					</thead>
					<tbody>
						{#each pregameTable(pregame) as row (row.key)}
							<tr>
								<th scope="row">{row.label}</th>
								<td class="num">{row.home.value}<span class="rank">{row.home.rank}</span></td>
								<td class="num">{row.away.value}<span class="rank">{row.away.rank}</span></td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		{/snippet}
	</ChartFrame>
	<p class="record">{headToHeadText(data.pregame.record, names.home, names.away)}</p>
{/if}

{#if played}
	<h2>逐局比分</h2>
	<div class="card table-card">
		<table class="sets-table">
			<thead>
				<tr>
					<th scope="col">局</th>
					<th scope="col">{match.home.short_name}</th>
					<th scope="col">{match.away.short_name}</th>
				</tr>
			</thead>
			<tbody>
				{#each match.sets as [h, a], i (i)}
					<tr>
						<th scope="row">第 {i + 1} 局</th>
						<td class:strong={h > a}>{h}</td>
						<td class:strong={a > h}>{a}</td>
					</tr>
				{/each}
				<tr class="total">
					<th scope="row">合計</th>
					<td>{homeTotal}</td>
					<td>{awayTotal}</td>
				</tr>
				{#if match.golden_set}
					<tr class="golden">
						<th scope="row"><span class="tag">黃金決勝局</span></th>
						<td class:strong={match.golden_set[0] > match.golden_set[1]}>{match.golden_set[0]}</td>
						<td class:strong={match.golden_set[1] > match.golden_set[0]}>{match.golden_set[1]}</td>
					</tr>
				{/if}
			</tbody>
		</table>
	</div>
	{#if match.golden_set}
		<p class="basis">黃金決勝局是總決賽加打的單局，不計入局數與戰績</p>
	{/if}

	{#if data.postgame}
		<h2>賽後對戰比較</h2>
		<PostgameComparison comparison={data.postgame} homeName={names.home} awayName={names.away} />
	{/if}

	{#if data.topPerformers.length > 0}
		<h2>單場前三名</h2>
		<MatchTopPerformers boards={data.topPerformers} season={data.season.name} group={data.group} />
	{/if}

	<h2>單場數據</h2>
	{#if data.boxScore}
		{@render sideTables(data.boxScore, '單場數據')}
		<p class="basis">接發、防守、舉球欄為「到位／次數」</p>
		{#if data.boxScore.golden_set}
			<h2>黃金決勝局數據</h2>
			{@render sideTables(data.boxScore.golden_set, '黃金決勝局數據')}
		{/if}
	{:else}
		<EmptyState title="這場沒有單場數據" hint="資料來源沒有提供這場的技術統計" />
	{/if}
{:else}
	<EmptyState title="這場還沒開打" hint="開打後會有逐局比分" />
{/if}

<style>
	.note {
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

	h1 {
		margin-block: 0 var(--space-4);
	}

	h2 {
		margin-block: var(--space-6) var(--space-3);
	}

	h3 {
		margin-block: var(--space-4) var(--space-2);
	}

	.table-card {
		padding-block: var(--space-2);
		overflow-x: auto;
	}

	.sets-table {
		inline-size: 100%;
		border-collapse: collapse;
	}

	th,
	td {
		block-size: 3rem;
		padding: 0 var(--space-2);
		border-block-start: 1px solid var(--line);
		text-align: end;
	}

	thead th {
		border-block-start: 0;
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}

	th[scope='row'] {
		text-align: start;
		font-size: var(--text-md);
		font-weight: 600;
		color: var(--text-muted);
	}

	td {
		font-size: var(--text-md);
		font-weight: 600;
		color: var(--text-muted);
	}

	td.strong {
		font-size: var(--num-md);
		font-weight: var(--weight-num);
		color: var(--text);
	}

	.total td {
		color: var(--text);
		font-weight: 700;
	}

	.record {
		margin: 0;
		font-weight: 600;
	}

	.basis {
		margin: var(--space-3) 0 0;
		font-size: var(--text-sm);
		color: var(--text-muted);
	}
</style>
