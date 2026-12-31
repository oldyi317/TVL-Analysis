<script lang="ts">
	import DataNote from '#lib/components/DataNote.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import MatchLink from '#lib/components/MatchLink.svelte';
	import PushPrompt from '#lib/components/PushPrompt.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import StandingsTable from '#lib/components/StandingsTable.svelte';
	import { resolveHomeMatch } from '#lib/currentScores.js';
	import { createCurrentScores } from '#lib/currentScores.svelte.js';
	import { detailLink, sectionLink } from '#lib/links.js';
	import { stageLabel, WIN_PROB_NOTE } from '#lib/match.js';
	import { createVenueModel } from '#lib/venue-map-prototype/model.svelte.js';
	import PrototypeBar from '#lib/venue-map-prototype/PrototypeBar.svelte';
	import { ROUND2 } from '#lib/venue-map-prototype/round2-registry.js';
	import type { ProtoSlot } from '#lib/venue-map-prototype/round2.js';
	import VariantA from '#lib/venue-map-prototype/VariantA.svelte';
	import VariantB from '#lib/venue-map-prototype/VariantB.svelte';
	import VariantC from '#lib/venue-map-prototype/VariantC.svelte';
	import { GROUP_LABEL } from '#lib/site.js';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const params = $derived({ season: data.season.name, group: data.group });
	const currentScores = createCurrentScores(() => ({ group: data.group, matches: data.unplayed }));
	const homeMatch = $derived(resolveHomeMatch(data.unplayed, currentScores.of));
	const matchHref = (game: number) => detailLink(params, 'matches', game);

	// 拋棄式原型（issue #470）：只有 VITE_VENUE_PROTO=1 的建置看得到
	const proto =
		import.meta.env.VITE_VENUE_PROTO === '1'
			? createVenueModel(() => ({ cupId: data.season.cup_id, group: data.group }))
			: null;
	// 第二輪（D–I）：每一版在 round2-registry.ts 宣告自己放哪一格
	const round2 = $derived(proto?.ready ? ROUND2[proto.variant] : undefined);
</script>

{#snippet round2Slot(slot: ProtoSlot, wrapper: string)}
	{#if proto && round2 && (round2.slot === slot || (slot === 'bottom' && round2.slot === 'next' && !homeMatch))}
		{@const Entry = round2.component}
		<div class={wrapper}>
			{#key `${data.season.name}/${data.group}/${proto.variant}`}
				<Entry model={proto} season={data.season.name} />
			{/key}
		</div>
	{/if}
{/snippet}

<SiteHead title="{data.season.name} {GROUP_LABEL[data.group]}｜VStat 企排" />

<h1>{data.season.name} {GROUP_LABEL[data.group]}</h1>

<PushPrompt />

{@render round2Slot('top', 'proto-top')}

<div class="home" class:empty-latest={!data.latest}>
	<section class="latest" aria-labelledby="h-latest">
		<div class="section-head">
			<h2 id="h-latest">最新比分</h2>
			{#if data.latest}
				<a href={sectionLink(params, 'matches')}>全部賽事</a>
			{/if}
		</div>
		{#if data.latest}
			<ol class="cards">
				{#each data.latest.matches as match, i (match.game_id)}
					<li class="rise" style="--i:{Math.min(i + 1, 6)}">
						<MatchLink href={matchHref(match.game_id)} {match} stage={stageLabel(match.stage, match.week)} />
					</li>
				{/each}
			</ol>
		{:else}
			<EmptyState title="尚無賽事" hint="賽事排定後就會出現" />
		{/if}
	</section>

	<section class="standings" aria-labelledby="h-standings">
		<div class="section-head">
			<h2 id="h-standings">戰績</h2>
			{#if data.rows.length > 0}
				<a href={sectionLink(params, 'standings')}>完整戰績</a>
			{/if}
		</div>
		{#if data.rows.length === 0}
			<EmptyState title="尚無戰績" hint="這一季開打後就會出現" />
		{:else}
			<div class="rise" style="--i:{Math.min((data.latest?.matches.length ?? 0) + 1, 6)}">
				<StandingsTable rows={data.rows.slice(0, 4)} note={data.note ?? undefined} />
			</div>
		{/if}
		{#if import.meta.env.VITE_VENUE_PROTO === '1' && proto?.ready && proto.variant === 'A'}
			<div class="proto-a">
				{#key `${data.season.name}/${data.group}`}
					<VariantA model={proto} season={data.season.name} />
				{/key}
			</div>
		{/if}
		{@render round2Slot('standings', 'proto-a')}
	</section>

	{#if homeMatch}
		<section class="next" aria-labelledby="h-next">
			<div class="section-head">
				<h2 id="h-next">{homeMatch.heading}</h2>
			</div>
			<div class="rise" style="--i:{Math.min((data.latest?.matches.length ?? 0) + 2, 6)}">
				<MatchLink
					href={matchHref(homeMatch.match.game_id)}
					match={homeMatch.match}
					stage={stageLabel(homeMatch.match.stage, homeMatch.match.week)}
					size="lg"
					currentScore={currentScores.of(homeMatch.match.game_id)}
				/>
			</div>
			{#if homeMatch.showWinProb}
				<div class="note"><DataNote text={WIN_PROB_NOTE} /></div>
			{/if}
			{#if import.meta.env.VITE_VENUE_PROTO === '1' && proto?.ready && proto.variant === 'C'}
				<div class="note">
					{#key `${data.season.name}/${data.group}`}
						<VariantC model={proto} season={data.season.name} />
					{/key}
				</div>
			{/if}
			{@render round2Slot('next', 'note')}
		</section>
	{/if}

	{@render round2Slot('bottom', 'proto-wide')}

	{#if import.meta.env.VITE_VENUE_PROTO === '1' && proto?.ready}
		{#if proto.variant === 'B' || (proto.variant === 'C' && !homeMatch)}
			<div class="proto-wide">
				{#key `${data.season.name}/${data.group}`}
					{#if proto.variant === 'B'}
						<VariantB model={proto} season={data.season.name} />
					{:else}
						<VariantC model={proto} season={data.season.name} />
					{/if}
				{/key}
			</div>
		{/if}
	{/if}
</div>

{#if import.meta.env.VITE_VENUE_PROTO === '1' && proto?.ready}
	<PrototypeBar model={proto} />
{/if}

<style>
	h1 {
		margin-block: var(--space-4) var(--space-4);
	}

	.home {
		display: grid;
		gap: var(--space-6);
	}

	.cards {
		display: grid;
		gap: var(--space-3);
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.note {
		margin-block-start: var(--space-3);
	}

	.empty-latest .next {
		order: -1;
	}

	.empty-latest .latest {
		order: 1;
	}

	/* 原型 A：手機排在戰績標題之上（最新比分與戰績之間），桌機排在戰績下面 */
	.standings:has(> .proto-a) {
		display: flex;
		flex-direction: column;
	}

	.proto-a {
		order: -1;
		margin-block-end: var(--space-6);
	}

	.proto-top {
		margin-block-end: var(--space-6);
		min-width: 0;
	}

	.proto-wide {
		grid-column: 1 / -1;
		order: 2;
		min-width: 0;
	}

	@media (min-width: 64rem) {
		.home {
			grid-template-columns: minmax(0, 1fr) 22rem;
			grid-template-areas:
				'latest standings'
				'next standings';
			grid-template-rows: auto 1fr;
			align-items: start;
			column-gap: var(--space-6);
		}

		.empty-latest {
			grid-template-areas:
				'next standings'
				'latest standings';
		}

		.latest {
			grid-area: latest;
		}

		.standings {
			grid-area: standings;
		}

		.next {
			grid-area: next;
		}

		.proto-a {
			order: 0;
			margin-block: var(--space-6) 0;
		}
	}
</style>
