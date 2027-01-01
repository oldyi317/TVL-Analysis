<script lang="ts">
	import { tick } from 'svelte';
	import type { VenueEntry } from '#lib/data/types.js';
	import { detailLink } from '#lib/links.js';
	import type { Group } from '#lib/site.js';
	import outline from '#lib/taiwanOutline.json';
	import {
		buildVenueWeeks,
		formatVenueMatch,
		type MapDot,
		type SeasonVenueGroup,
		type UnmappedWeekDetail,
		type VenueWeekMatch,
		type WeekSelection
	} from '#lib/venueWeeks.js';
	import Icon from './Icon.svelte';
	import VenueMap from './VenueMap.svelte';

	let {
		matches,
		venues,
		today,
		season,
		group
	}: {
		matches: readonly VenueWeekMatch[];
		venues: readonly VenueEntry[];
		today: string;
		season: string;
		group: Group;
	} = $props();

	const uid = $props.id();
	const headingId = `${uid}-heading`;

	// 初始為 null，讓 today 在瀏覽器掛載更新時自然切換到訪客當天的焦點週
	let manualSelected = $state<WeekSelection | null>(null);
	let moved = $state(false);
	let expanded = $state(false);
	let pickedVenue = $state<string | null>(null);
	let pickedCluster = $state<string[] | null>(null);
	let clearBtn = $state<HTMLButtonElement>();

	const view = $derived(
		buildVenueWeeks({
			matches,
			venues,
			today,
			selected: manualSelected,
			expanded,
			pickedVenue,
			pickedCluster,
			frame: outline
		})
	);

	function selectWeek(week: WeekSelection) {
		manualSelected = week;
		moved = true;
		pickedVenue = null;
		pickedCluster = null;
	}

	function returnToFocus() {
		manualSelected = null;
		moved = true;
		pickedVenue = null;
		pickedCluster = null;
	}

	function toggleExpand() {
		expanded = !expanded;
	}

	function pickVenue(name: string) {
		pickedVenue = name;
		pickedCluster = null;
	}

	async function pickClusterVenue(name: string) {
		pickVenue(name);
		await tick();
		clearBtn?.focus();
	}

	function pickDot(dot: MapDot) {
		if (dot.kind === 'cluster') {
			pickedCluster = [...dot.venueNames];
			pickedVenue = null;
		} else {
			pickedVenue = dot.venueNames[0];
			pickedCluster = null;
		}
	}

	function clearPicked() {
		pickedVenue = null;
		pickedCluster = null;
	}
</script>

{#snippet matchList(list: readonly VenueWeekMatch[])}
	<ul class="match-links">
		{#each list as m (m.game_id)}
			<li>
				<a href={detailLink({ season, group }, 'matches', m.game_id)}>
					{formatVenueMatch(m)}
				</a>
			</li>
		{/each}
	</ul>
{/snippet}

{#snippet weekAccordion(
	label: string,
	matchCount: number,
	datesText: string,
	list: readonly VenueWeekMatch[],
	open: boolean,
	isSelected: boolean
)}
	<details class="week-details" {open}>
		<summary>
			<span class="summary-main">
				<span>{label}</span>
				{#if isSelected}
					<span class="tag tag-pending">所選週</span>
				{/if}
			</span>
			<span class="summary-side">
				<span class="wk-meta">{matchCount} 場 · {datesText}</span>
				<Icon name="chevron-down" size={16} />
			</span>
		</summary>
		<div class="week-details-body">
			{@render matchList(list)}
		</div>
	</details>
{/snippet}

{#snippet venueBlock(groupItem: SeasonVenueGroup<VenueWeekMatch>, selectedWeek: number | null)}
	<div class="detail-group">
		<div class="detail-head">
			<div class="detail-title">
				<h3>{groupItem.venue.name}</h3>
				<p class="venue-meta">
					{groupItem.venue.county} · 本季 {groupItem.weeks.length} 週 {groupItem.matchCount} 場
				</p>
			</div>
			<a class="chip map-link" href={groupItem.mapUrl} target="_blank" rel="noopener">
				<Icon name="map-pin" size={16} />
				<span>在地圖 App 開啟</span>
				<Icon name="arrow-up-right" size={14} />
			</a>
		</div>
		{#each groupItem.weeks as wk (wk.week ?? 'none')}
			{@const isSelectedWeek = wk.week !== null && wk.week === selectedWeek}
			{@render weekAccordion(
				wk.label,
				wk.matchCount,
				wk.datesText,
				wk.matches,
				isSelectedWeek || groupItem.weeks.length === 1,
				isSelectedWeek
			)}
		{/each}
	</div>
{/snippet}

{#snippet unmappedBlock(item: UnmappedWeekDetail<VenueWeekMatch>)}
	<div class="detail-group">
		<div class="detail-title">
			<h3>{item.name}</h3>
			<p class="unmapped-note">地圖上還沒有這個場館</p>
		</div>
		{@render weekAccordion(item.label, item.matches.length, item.datesText, item.matches, true, false)}
	</div>
{/snippet}

{#if view.visible}
	<section class="venues" aria-labelledby={headingId}>
		<div class="section-head">
			<h2 id={headingId}>各週比賽場館</h2>
			{#if view.showReturnToFocus}
				<button type="button" class="reset-btn" onclick={returnToFocus}>回到焦點週</button>
			{/if}
		</div>

		<div class="card venue-card">
			<div class="venue-top">
				<div class="week-col">
					<div class="week-list" role="group" aria-label="比賽週清單">
						<button
							type="button"
							class="week-row all-row"
							aria-pressed={view.selected === 'all'}
							onclick={() => selectWeek('all')}
						>
							<span class="week-label">整季</span>
						</button>
						{#each view.visibleWeeks as row (row.week)}
							<button
								type="button"
								class="week-row"
								aria-pressed={row.isSelected}
								onclick={() => selectWeek(row.week)}
							>
								<span class="week-main">
									<span class="week-label">{row.label}</span>
									{#if row.isFocus}
										<span class="tag tag-pending">焦點週</span>
									{/if}
									<span class="week-dates">{row.datesText}</span>
								</span>
								<span class="week-venue">
									<span class="venue-label">{row.venueLabel}</span>
									{#if row.county}
										<span class="venue-county">{row.county}</span>
									{/if}
								</span>
							</button>
						{/each}
					</div>

					{#if view.canExpand}
						<button
							type="button"
							class="expand-btn"
							aria-expanded={view.expanded}
							onclick={toggleExpand}
						>
							{view.expanded ? '只看前後週' : `全部 ${view.totalWeeks} 週`}
						</button>
					{/if}
				</div>

				<div class="map-col">
					<VenueMap {outline} dots={view.dots} camera={view.camera} animate={moved} onpick={pickDot} />
				</div>
			</div>

			<div class="detail-panel" aria-live="polite">
				{#if view.detail.kind === 'cluster'}
					<div class="cluster-picker">
						<p class="cluster-lead">這裡有 {view.detail.venues.length} 個場館，選一個：</p>
						<ul class="cluster-choices">
							{#each view.detail.venues as g (g.venue.name)}
								<li>
									<button
										type="button"
										class="chip cluster-pick"
										onclick={() => pickClusterVenue(g.venue.name)}
									>
										<span>{g.venue.name}</span>
										<span class="cluster-county">{g.venue.county}</span>
									</button>
								</li>
							{/each}
						</ul>
					</div>
				{:else if view.detail.kind === 'picked'}
					<div class="picked-bar">
						<span>已選場館</span>
						<button type="button" class="clear-btn" bind:this={clearBtn} onclick={clearPicked}>
							清除選取
						</button>
					</div>
					{@render venueBlock(view.detail.venue, null)}
				{:else if view.detail.kind === 'week'}
					{#each view.detail.venues as groupItem (groupItem.venue.name)}
						{@render venueBlock(groupItem, view.detail.week)}
					{/each}
					{#each view.detail.unmapped as item (`${item.kind}:${item.name}`)}
						{@render unmappedBlock(item)}
					{/each}
				{:else if view.detail.kind === 'unmapped'}
					{#each view.detail.items as item (`${item.kind}:${item.name}`)}
						{@render unmappedBlock(item)}
					{/each}
				{:else}
					<p class="prompt-text">
						點選上方任一比賽週或地圖上的圓點，或展開下方場館與賽事清單，查看各館賽事與地圖連結。
					</p>
				{/if}
			</div>

			<details class="text-list">
				<summary>
					<span>場館與賽事清單（{view.venueGroups.length} 館）</span>
					<Icon name="chevron-down" size={16} />
				</summary>
				<div class="dir-body">
					{#each view.venueGroups as v (v.venue.name)}
						<div class="dir-group">
							<div class="dir-head">
								<button
									type="button"
									class="chip dir-pick"
									aria-pressed={pickedVenue === v.venue.name}
									onclick={() => pickVenue(v.venue.name)}
								>
									{v.venue.name}
								</button>
								<span class="dir-county">
									{v.venue.county} · 本季 {v.weeks.length} 週 {v.matchCount} 場
								</span>
								<a class="dir-map" href={v.mapUrl} target="_blank" rel="noopener">
									在地圖 App 開啟
								</a>
							</div>
							{#each v.weeks as wk (wk.week ?? 'none')}
								<div class="dir-week">
									<p class="dir-week-label">{wk.label} · {wk.matchCount} 場 · {wk.datesText}</p>
									{@render matchList(wk.matches)}
								</div>
							{/each}
						</div>
					{/each}
					{#each view.otherGroups as other (`${other.kind}:${other.name}`)}
						<div class="dir-group">
							<div class="dir-head">
								<h3 class="dir-other">{other.name}</h3>
							</div>
							{#each other.weeks as wk (wk.week ?? 'none')}
								<div class="dir-week">
									<p class="dir-week-label">{wk.label} · {wk.matchCount} 場 · {wk.datesText}</p>
									{@render matchList(wk.matches)}
								</div>
							{/each}
						</div>
					{/each}
				</div>
			</details>
		</div>
	</section>
{/if}

<style>
	.venues {
		min-inline-size: 0;
	}

	.section-head {
		align-items: center;
	}

	.reset-btn,
	.clear-btn {
		display: inline-flex;
		align-items: center;
		min-block-size: var(--tap);
		padding: 0;
		border: 0;
		background: transparent;
		color: var(--accent);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
		transition: color 160ms ease-out;
	}

	.reset-btn:hover,
	.clear-btn:hover {
		color: var(--accent-strong);
		text-decoration: underline;
		text-underline-offset: 0.2em;
	}

	.venue-card {
		display: grid;
		gap: var(--space-4);
		min-inline-size: 0;
	}

	.venue-top {
		display: grid;
		grid-template-columns: minmax(0, 1fr) 8.25rem;
		gap: var(--space-3);
		align-items: start;
		min-inline-size: 0;
	}

	@media (min-width: 48rem) {
		.venue-top {
			grid-template-columns: minmax(0, 1fr) 12.5rem;
		}
	}

	.week-col {
		display: grid;
		gap: var(--space-3);
		min-inline-size: 0;
	}

	.map-col {
		align-self: start;
		position: sticky;
		inset-block-start: calc(var(--shell-top) + var(--space-4));
		min-inline-size: 0;
	}

	.week-list {
		display: grid;
		gap: var(--space-2);
		min-inline-size: 0;
	}

	.week-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-1) var(--space-3);
		inline-size: 100%;
		min-inline-size: 0;
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		border: 1px solid transparent;
		border-radius: var(--radius-md);
		background: var(--surface-2);
		color: var(--text);
		font: inherit;
		text-align: start;
		cursor: pointer;
		transition:
			border-color 160ms ease-out,
			background-color 160ms ease-out;
	}

	.week-row:hover {
		background: var(--accent-tint);
	}

	.week-row[aria-pressed='true'] {
		border-color: var(--accent);
		background: var(--accent-tint);
	}

	.week-row[aria-pressed='true'] .tag-pending {
		background: var(--surface);
	}

	.week-main,
	.week-venue {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-2);
		min-inline-size: 0;
	}

	.week-label {
		font-size: var(--text-md);
		font-weight: 700;
	}

	.venue-label {
		font-size: var(--text-md);
		font-weight: 600;
		overflow-wrap: anywhere;
	}

	.week-dates,
	.venue-county {
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	.expand-btn {
		display: flex;
		align-items: center;
		justify-content: center;
		inline-size: 100%;
		min-block-size: var(--tap);
		padding-inline: var(--space-3);
		border: 0;
		border-block-start: 1px solid var(--line);
		background: transparent;
		color: var(--accent);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
		transition: color 160ms ease-out;
	}

	.expand-btn:hover {
		color: var(--accent-strong);
		text-decoration: underline;
		text-underline-offset: 0.2em;
	}

	.detail-panel {
		display: grid;
		gap: var(--space-4);
		min-inline-size: 0;
		padding-block-start: var(--space-4);
		border-block-start: 1px solid var(--line);
	}

	.cluster-picker {
		display: grid;
		gap: var(--space-3);
		min-inline-size: 0;
	}

	.cluster-lead {
		margin: 0;
		font-size: var(--text-md);
		font-weight: 600;
	}

	.cluster-choices {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-2);
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.cluster-pick {
		flex-wrap: wrap;
		gap: var(--space-1) var(--space-2);
		padding-block: var(--space-2);
		background: var(--surface-2);
		color: var(--text);
		font-size: var(--text-md);
		font-weight: 700;
		text-align: start;
	}

	.cluster-pick:hover {
		background: var(--accent-tint);
	}

	.cluster-county {
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}

	.picked-bar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2) var(--space-3);
		padding: var(--space-1) var(--space-3);
		border-radius: var(--radius-md);
		background: var(--surface-2);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.detail-group {
		display: grid;
		gap: var(--space-3);
		min-inline-size: 0;
	}

	.detail-head {
		display: flex;
		flex-wrap: wrap;
		align-items: flex-start;
		justify-content: space-between;
		gap: var(--space-2) var(--space-3);
		min-inline-size: 0;
	}

	.detail-title {
		display: grid;
		gap: var(--space-1);
		min-inline-size: 0;
	}

	.detail-title h3 {
		font-size: var(--text-md);
		font-weight: 700;
		overflow-wrap: anywhere;
	}

	.venue-meta {
		margin: 0;
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	.unmapped-note {
		margin: 0;
		padding: var(--space-2) var(--space-3);
		border-radius: var(--radius-md);
		background: var(--warn-tint);
		color: var(--warn-ink);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	.map-link {
		gap: var(--space-1);
		background: var(--accent-tint);
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
		white-space: nowrap;
	}

	.map-link:hover {
		color: var(--accent-strong);
	}

	.week-details {
		border-radius: var(--radius-md);
		background: var(--surface-2);
		min-inline-size: 0;
	}

	.week-details summary,
	.text-list summary {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2) var(--space-3);
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		font-size: var(--text-md);
		font-weight: 700;
		cursor: pointer;
		list-style: none;
	}

	.week-details summary::-webkit-details-marker,
	.text-list summary::-webkit-details-marker {
		display: none;
	}

	details[open] > summary :global(svg) {
		transform: rotate(180deg);
	}

	.summary-main,
	.summary-side {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-2);
		min-inline-size: 0;
	}

	.wk-meta {
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}

	.week-details-body {
		padding: 0 var(--space-3) var(--space-2);
		border-block-start: 1px solid var(--line);
	}

	.match-links {
		display: grid;
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.match-links li + li {
		border-block-start: 1px solid var(--line);
	}

	.match-links a {
		display: flex;
		align-items: center;
		min-block-size: var(--tap);
		padding-block: var(--space-1);
		color: var(--text);
		font-size: var(--text-md);
		overflow-wrap: anywhere;
		transition: color 160ms ease-out;
	}

	.match-links a:hover {
		color: var(--accent);
		text-decoration: underline;
		text-underline-offset: 0.2em;
	}

	.prompt-text {
		margin: 0;
		font-size: var(--text-md);
		color: var(--text-muted);
	}

	.text-list {
		min-inline-size: 0;
		border-block-start: 1px solid var(--line);
		padding-block-start: var(--space-2);
	}

	.text-list summary {
		padding-inline: 0;
		color: var(--text);
	}

	.dir-body {
		display: grid;
		gap: var(--space-4);
		padding-block-start: var(--space-2);
		min-inline-size: 0;
	}

	.dir-group {
		display: grid;
		gap: var(--space-2);
		padding: var(--space-3);
		border-radius: var(--radius-md);
		background: var(--surface-2);
		min-inline-size: 0;
	}

	.dir-head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-1) var(--space-3);
		min-inline-size: 0;
	}

	.dir-pick {
		font-size: var(--text-md);
		font-weight: 700;
		text-align: start;
	}

	.dir-pick:not([aria-pressed='true']) {
		background: var(--surface);
		color: var(--text);
	}

	.dir-pick:not([aria-pressed='true']):hover {
		background: var(--accent-tint);
	}

	.dir-county {
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	.dir-map {
		display: inline-flex;
		align-items: center;
		min-block-size: var(--tap);
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.dir-map:hover {
		color: var(--accent-strong);
		text-decoration: underline;
		text-underline-offset: 0.2em;
	}

	.dir-other {
		font-size: var(--text-md);
		font-weight: 700;
		overflow-wrap: anywhere;
	}

	.dir-week {
		display: grid;
		gap: var(--space-1);
		min-inline-size: 0;
	}

	.dir-week-label {
		margin: 0;
		font-size: var(--text-sm);
		font-weight: 600;
		color: var(--text-muted);
	}
</style>
