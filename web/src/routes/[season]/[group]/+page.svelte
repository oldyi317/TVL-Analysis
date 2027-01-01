<script lang="ts">
	import { onMount } from 'svelte';
	import DataNote from '#lib/components/DataNote.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import MatchLink from '#lib/components/MatchLink.svelte';
	import PushPrompt from '#lib/components/PushPrompt.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import StandingsTable from '#lib/components/StandingsTable.svelte';
	import VenueWeeks from '#lib/components/VenueWeeks.svelte';
	import { resolveHomeMatch } from '#lib/currentScores.js';
	import { createCurrentScores } from '#lib/currentScores.svelte.js';
	import { formatTaipeiDate } from '#lib/datetime.js';
	import { detailLink, sectionLink } from '#lib/links.js';
	import { stageLabel, WIN_PROB_NOTE } from '#lib/match.js';
	import { GROUP_LABEL } from '#lib/site.js';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	let today = $state(formatTaipeiDate(__BUILD_TIME__));
	onMount(() => {
		const now = formatTaipeiDate(new Date());
		if (now !== today) today = now;
	});

	const params = $derived({ season: data.season.name, group: data.group });
	const currentScores = createCurrentScores(() => ({ group: data.group, matches: data.unplayed }));
	const homeMatch = $derived(resolveHomeMatch(data.unplayed, currentScores.of));
	const matchHref = (game: number) => detailLink(params, 'matches', game);
</script>

<SiteHead title="{data.season.name} {GROUP_LABEL[data.group]}｜VStat 企排" />

<h1>{data.season.name} {GROUP_LABEL[data.group]}</h1>

<PushPrompt />

<div class="home" class:empty-latest={!data.latest} class:no-next={!homeMatch}>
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
		</section>
	{/if}

	{#key `${data.season.name}/${data.group}`}
		<VenueWeeks
			matches={data.matches}
			venues={data.venues}
			{today}
			season={data.season.name}
			group={data.group}
		/>
	{/key}
</div>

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

	@media (min-width: 64rem) {
		.home {
			grid-template-columns: minmax(0, 1fr) 22rem;
			grid-template-areas:
				'latest standings'
				'next standings'
				'venues standings';
			grid-template-rows: auto auto 1fr;
			align-items: start;
			column-gap: var(--space-6);
		}

		.empty-latest {
			grid-template-areas:
				'next standings'
				'latest standings'
				'venues standings';
		}

		.no-next,
		.empty-latest.no-next {
			grid-template-areas:
				'latest standings'
				'venues standings';
			grid-template-rows: auto 1fr;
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

		.home > :global(.venues) {
			grid-area: venues;
		}
	}
</style>
