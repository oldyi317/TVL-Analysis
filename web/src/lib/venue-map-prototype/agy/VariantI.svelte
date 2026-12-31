<script lang="ts">
	import Outline from '../Outline.svelte';
	import { fit, type DotState, type SeasonVenue, type VenueModel } from '../model.svelte.js';
	import { unmatchedForSelection, venueAriaLabel, weekDatesText } from './helpers.js';
	import VenueSchedule from './VenueSchedule.svelte';
	import VenueTextList from './VenueTextList.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	const VB_W = 362;
	const VB_H = 669;
	const CLUSTER_GAP = 16;

	type MapDot = {
		key: string;
		x: number;
		y: number;
		state: DotState;
		venues: SeasonVenue[];
	};

	let mapWidth = $state(0);
	let weeksExpanded = $state(false);
	let pickedClusterNos = $state<number[]>([]);
	let pickedNo = $state<number | null>(null);

	const mapHeight = $derived(mapWidth ? (mapWidth * VB_H) / VB_W : 0);
	const place = $derived(fit(model.outline, mapWidth, mapHeight));

	function venueForWeek(week: number): SeasonVenue | undefined {
		return model.venues.find((v) => v.weeks.includes(week));
	}

	function unmatchedVenueForWeek(week: number): string | null {
		const m = model.unmatched.find((item) => item.week === week);
		return m ? m.venue : null;
	}

	// 收合時只列 3 週：以目前選取週（若選「整季」則以焦點週）為中心，前後各一週
	const anchorWeek = $derived(model.selected === 'all' ? model.focusWeek : model.selected);
	const visibleWeeks = $derived.by(() => {
		if (weeksExpanded || model.weeks.length <= 3) return model.weeks;
		const idx = anchorWeek !== null ? model.weeks.indexOf(anchorWeek) : -1;
		if (idx === -1) return model.weeks.slice(0, 3);
		const start = Math.max(0, Math.min(idx - 1, model.weeks.length - 3));
		return model.weeks.slice(start, start + 3);
	});

	function clusterPool(venues: readonly SeasonVenue[], state: DotState): MapDot[] {
		const out: { pts: { v: SeasonVenue; x: number; y: number }[]; x: number; y: number }[] = [];
		for (const v of venues) {
			const p = place(v);
			const near = out.find((c) =>
				c.pts.some((m) => Math.hypot(m.x - p.x, m.y - p.y) < CLUSTER_GAP)
			);
			if (near) {
				near.pts.push({ v, x: p.x, y: p.y });
				near.x = near.pts.reduce((s, m) => s + m.x, 0) / near.pts.length;
				near.y = near.pts.reduce((s, m) => s + m.y, 0) / near.pts.length;
			} else {
				out.push({ pts: [{ v, x: p.x, y: p.y }], x: p.x, y: p.y });
			}
		}
		return out.map((c) => ({
			key: `${state}-${c.pts.map((m) => m.v.no).join('-')}`,
			x: c.x,
			y: c.y,
			state,
			venues: c.pts.map((m) => m.v)
		}));
	}

	const dots = $derived.by((): MapDot[] => {
		if (!mapWidth) return [];
		if (model.selected === 'all') {
			return clusterPool(model.venues, 'normal');
		}
		const focusList = model.venues.filter((v) => model.stateOf(v) === 'focus');
		const dimList = model.venues.filter((v) => model.stateOf(v) !== 'focus');
		const dimDots = clusterPool(dimList, 'dim');
		const focusDots: MapDot[] = focusList.map((v) => {
			const p = place(v);
			return { key: `focus-${v.no}`, x: p.x, y: p.y, state: 'focus', venues: [v] };
		});
		return [...dimDots, ...focusDots];
	});

	const focusVenues = $derived(model.venues.filter((v) => model.stateOf(v) === 'focus'));
	const clusterVenues = $derived(model.venues.filter((v) => pickedClusterNos.includes(v.no)));
	const pickedVenue = $derived(model.venues.find((v) => v.no === pickedNo) ?? null);
	const detailVenue = $derived(
		pickedVenue ?? (clusterVenues.length ? null : focusVenues.length === 1 ? focusVenues[0] : null)
	);
	const missing = $derived(unmatchedForSelection(model));

	function selectWeek(value: number | 'all') {
		model.selected = value;
		pickedClusterNos = [];
		pickedNo = null;
	}

	function pickDot(dot: MapDot) {
		if (dot.venues.length > 1) {
			const nextNos = dot.venues.map((v) => v.no);
			const same =
				pickedClusterNos.length === nextNos.length &&
				nextNos.every((no, idx) => pickedClusterNos[idx] === no);
			if (same && pickedNo === null) {
				pickedClusterNos = [];
			} else {
				pickedClusterNos = nextNos;
				pickedNo = null;
			}
			return;
		}
		const only = dot.venues[0];
		pickedClusterNos = [];
		pickedNo = pickedNo === only.no ? null : only.no;
	}

	function clearSelection() {
		pickedClusterNos = [];
		pickedNo = null;
	}

	function dotAriaLabel(dot: MapDot): string {
		if (dot.venues.length === 1) {
			return venueAriaLabel(dot.venues[0], model);
		}
		return `${dot.venues.length} 個場館：${dot.venues.map((v) => v.name).join('、')}`;
	}

	function labelSide(
		d: MapDot,
		allDots: readonly MapDot[]
	): 'right' | 'left' | 'bottom' | 'bottom-start' {
		if (!mapWidth) return 'right';
		const fracX = d.x / mapWidth;
		const hasRightNeighbor = allDots.some(
			(o) =>
				o.key !== d.key &&
				o.x > d.x &&
				o.x - d.x < mapWidth * 0.22 &&
				Math.abs(o.y - d.y) < mapHeight * 0.08
		);
		if (fracX >= 0.56) return 'left';
		if (fracX < 0.34) return hasRightNeighbor ? 'bottom-start' : 'right';
		return hasRightNeighbor ? 'bottom' : 'right';
	}
</script>

{#if model.venues.length > 0}
	<section aria-labelledby="h-venues-i" data-venue-proto="I">
		<div class="section-head">
			<h2 id="h-venues-i">各週比賽場館</h2>
			{#if model.focusWeek !== null && model.selected !== model.focusWeek}
				<button
					type="button"
					class="reset-btn"
					onclick={() => selectWeek(model.focusWeek!)}
				>
					回本週（第 {model.focusWeek} 週）
				</button>
			{/if}
		</div>

		<div class="card">
			<div class="split">
				<div class="timeline-col">
					<div class="timeline" role="group" aria-label="比賽週次與場館列表">
						<button
							type="button"
							class="tl-row"
							aria-pressed={model.selected === 'all'}
							onclick={() => selectWeek('all')}
						>
							<span class="tl-wk">整季</span>
							<span class="tl-venue">全部 {model.venues.length} 座場館</span>
						</button>

						{#each visibleWeeks as week (week)}
							{@const v = venueForWeek(week)}
							{@const raw = v ? null : unmatchedVenueForWeek(week)}
							{@const games = model.matches.filter((m) => m.week === week)}
							<button
								type="button"
								class="tl-row"
								aria-pressed={model.selected === week}
								onclick={() => selectWeek(week)}
							>
								<span class="tl-wk">
									<span>{model.weekLabel(week)}</span>
									{#if week === model.focusWeek}
										<span class="tag tag-pending">焦點</span>
									{/if}
								</span>
								<span class="tl-venue">
									{#if v}
										{v.short}・{v.county}
									{:else if raw}
										{raw}
									{:else}
										場館未定
									{/if}
									<span class="tl-dates">（{weekDatesText(games)}）</span>
								</span>
							</button>
						{/each}
					</div>

					{#if model.weeks.length > 3}
						<button
							type="button"
							class="expand-btn"
							aria-expanded={weeksExpanded}
							onclick={() => (weeksExpanded = !weeksExpanded)}
						>
							{weeksExpanded ? '只看前後週' : `全部 ${model.weeks.length} 週`}
						</button>
					{/if}
				</div>

				<div class="map-col">
					<div
						class="map-stage"
						bind:clientWidth={mapWidth}
						style="aspect-ratio:{VB_W} / {VB_H}"
					>
						<Outline outline={model.outline} border={model.border} />
						{#each dots as d (d.key)}
							{@const isActive =
								(d.venues.length === 1 && detailVenue?.no === d.venues[0].no) ||
								(d.venues.length > 1 &&
									pickedClusterNos.length === d.venues.length &&
									d.venues.every((v, idx) => pickedClusterNos[idx] === v.no))}
							{@const singleFocus = d.state === 'focus' && d.venues.length === 1}
							{@const singlePicked = d.venues.length === 1 && pickedNo === d.venues[0].no}
							{@const showLabel = singleFocus || singlePicked}
							{@const side = labelSide(d, dots)}
							<button
								type="button"
								class="pin {d.state} side-{side}"
								class:many={d.venues.length > 1}
								class:picked={isActive}
								style="left:{d.x}px;top:{d.y}px"
								aria-label={dotAriaLabel(d)}
								aria-pressed={isActive}
								onclick={() => pickDot(d)}
							>
								<span class="dot">{d.venues.length > 1 ? d.venues.length : ''}</span>
								{#if showLabel}
									<span class="pin-label">{d.venues[0].short}</span>
								{/if}
							</button>
						{/each}
					</div>
				</div>
			</div>

			<div class="inline-detail" aria-live="polite">
				{#if clusterVenues.length > 0}
					<div class="cluster-box">
						<div class="picked-bar">
							<span class="picked-tag">這個位置有 {clusterVenues.length} 個場館：</span>
							<button type="button" class="clear-btn" onclick={clearSelection}>
								清除選取
							</button>
						</div>
						<div class="cluster-choices">
							{#each clusterVenues as v (v.no)}
								<button
									type="button"
									class="cluster-choice"
									aria-pressed={pickedNo === v.no}
									onclick={() => (pickedNo = v.no)}
								>
									<strong>{v.name}</strong>
									<span class="choice-county">{v.county}</span>
								</button>
							{/each}
						</div>
					</div>
				{/if}

				{#if detailVenue}
					{#if pickedVenue && clusterVenues.length === 0}
						<div class="picked-bar">
							<span class="picked-tag">已從地圖選取</span>
							<button type="button" class="clear-btn" onclick={clearSelection}>
								清除選取
							</button>
						</div>
					{/if}
					<VenueSchedule venue={detailVenue} {model} {season} />
				{:else if clusterVenues.length === 0}
					{#if missing.length > 0}
						<p class="unmatched-note">
							本週場館：{[...new Set(missing.map((m) => m.venue))].join('、')}
						</p>
					{:else}
						<p class="prompt-note">點左側任一週次，或點右側台灣地圖上的圓點，查看該場館的賽事與地圖連結。</p>
					{/if}
				{/if}
			</div>

			<VenueTextList {model} {season} />
		</div>
	</section>
{/if}

<style>
	.card {
		display: grid;
		gap: var(--space-3);
	}

	.reset-btn {
		min-block-size: var(--tap);
		padding: 0 var(--space-2);
		border: 0;
		background: transparent;
		color: var(--accent);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
	}

	.reset-btn:hover {
		color: var(--accent-strong);
		text-decoration: underline;
	}

	.split {
		display: grid;
		grid-template-columns: minmax(0, 1fr) 8.25rem;
		gap: var(--space-3);
		align-items: start;
	}

	.timeline-col {
		display: grid;
		gap: var(--space-2);
		min-width: 0;
	}

	.timeline {
		display: grid;
		gap: var(--space-1);
		padding: var(--space-2);
		background: var(--surface-2);
		border-radius: var(--radius-md);
	}

	.tl-row {
		display: grid;
		gap: 2px;
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
		background: var(--surface);
		color: var(--text);
		font: inherit;
		text-align: start;
		cursor: pointer;
	}

	.tl-row:hover {
		background: var(--accent-tint);
	}

	.tl-row[aria-pressed='true'] {
		border-color: var(--accent);
		background: var(--accent-tint);
	}

	.tl-wk {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-2);
		font-weight: 700;
		font-size: var(--text-sm);
	}

	.tl-row[aria-pressed='true'] .tl-wk {
		color: var(--accent);
	}

	.tl-venue {
		font-size: var(--text-sm);
		color: var(--text);
		line-height: 1.35;
	}

	.tl-dates {
		color: var(--text-muted);
	}

	.expand-btn {
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
		background: var(--surface);
		color: var(--accent);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
	}

	.expand-btn:hover {
		background: var(--accent-tint);
		border-color: var(--accent);
	}

	.map-col {
		min-width: 0;
		align-self: start;
	}

	.map-stage {
		position: relative;
		width: 100%;
	}

	.pin {
		position: absolute;
		width: var(--tap);
		height: var(--tap);
		transform: translate(-50%, -50%);
		display: grid;
		place-items: center;
		padding: 0;
		border: 0;
		border-radius: var(--radius-full);
		background: transparent;
		cursor: pointer;
		z-index: 1;
	}

	.dot {
		display: grid;
		place-items: center;
		width: 0.75rem;
		height: 0.75rem;
		border-radius: var(--radius-full);
		background: var(--accent);
		border: 2px solid var(--surface);
		box-sizing: content-box;
		color: var(--on-accent);
		font-size: var(--text-sm);
		font-weight: 700;
		line-height: 1;
	}

	.many .dot {
		width: 1.25rem;
		height: 1.25rem;
	}

	.pin.focus {
		z-index: 4;
	}

	.pin.focus .dot {
		width: 0.95rem;
		height: 0.95rem;
		box-shadow: 0 0 0 5px color-mix(in srgb, var(--accent) 32%, transparent);
	}

	.pin.dim {
		z-index: 0;
	}

	.pin.dim .dot {
		background: var(--surface);
		border-color: var(--text-muted);
		color: var(--text-muted);
	}

	.pin.dim:not(.many) .dot {
		width: 0.5rem;
		height: 0.5rem;
		border-width: 1.5px;
	}

	.pin.picked {
		z-index: 5;
	}

	.pin.picked .dot {
		outline: 2px solid var(--text);
		outline-offset: 2px;
	}

	.pin-label {
		position: absolute;
		left: calc(50% + 0.6rem);
		top: 50%;
		transform: translateY(-50%);
		white-space: nowrap;
		padding: 1px 6px;
		border-radius: var(--radius-sm);
		background: color-mix(in srgb, var(--surface) 92%, transparent);
		border: 1px solid var(--line);
		color: var(--text);
		font-size: var(--text-sm);
		font-weight: 700;
		pointer-events: none;
	}

	.pin.side-left .pin-label {
		left: auto;
		right: calc(50% + 0.6rem);
	}

	.pin.side-bottom .pin-label {
		left: 50%;
		top: calc(50% + 0.6rem);
		transform: translateX(-50%);
	}

	.pin.side-bottom-start .pin-label {
		left: 0.25rem;
		top: calc(50% + 0.6rem);
		transform: none;
	}

	.inline-detail {
		border-block-start: 1px solid var(--line);
		padding-block-start: var(--space-3);
		display: grid;
		gap: var(--space-3);
	}

	.cluster-box {
		display: grid;
		gap: var(--space-2);
	}

	.cluster-choices {
		display: grid;
		gap: var(--space-2);
	}

	.cluster-choice {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2);
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
		background: var(--surface);
		color: var(--text);
		font: inherit;
		text-align: start;
		cursor: pointer;
	}

	.cluster-choice:hover {
		background: var(--accent-tint);
	}

	.cluster-choice[aria-pressed='true'] {
		border-color: var(--accent);
		background: var(--accent-tint);
	}

	.choice-county {
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	.picked-bar {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--space-2);
	}

	.picked-tag {
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.clear-btn {
		min-block-size: var(--tap);
		padding: 0 var(--space-2);
		border: 0;
		background: transparent;
		color: var(--text-muted);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 600;
		cursor: pointer;
	}

	.clear-btn:hover {
		color: var(--text);
		text-decoration: underline;
	}

	.prompt-note {
		margin: 0;
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.unmatched-note {
		margin: 0;
		padding: var(--space-2) var(--space-3);
		border-radius: var(--radius-md);
		background: var(--warn-tint);
		color: var(--warn-ink);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	@media (min-width: 48rem) {
		.split {
			grid-template-columns: minmax(0, 1fr) 12.5rem;
			gap: var(--space-5);
		}
	}
</style>
