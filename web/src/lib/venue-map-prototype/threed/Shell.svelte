<script lang="ts">
	// 由 agy/VariantI.svelte 複製，只改地圖那一塊（issue #471）
	import { onMount, tick } from 'svelte';
	import { page } from '$app/state';
	import { type SeasonVenue, type VenueModel } from '../model.svelte.js';
	import { unmatchedForSelection, weekDatesText } from '../agy/helpers.js';
	import VenueSchedule from '../agy/VenueSchedule.svelte';
	import VenueTextList from '../agy/VenueTextList.svelte';
	import CssMap from './CssMap.svelte';
	import type { MapDot, Picking } from './dots.js';
	import FlatMap from './FlatMap.svelte';
	import GlMap from './GlMap.svelte';
	import { hasWebGL2 } from './load.js';
	import { createMeter } from './meter.svelte.js';
	import Readout from './Readout.svelte';

	let {
		model,
		season,
		code
	}: { model: VenueModel; season: string; code: 'J' | 'K' | 'L' | 'M' } = $props();

	const BIG_HEIGHT = 340;
	// svelte-ignore state_referenced_locally
	const isGl = code === 'K' || code === 'L';
	// svelte-ignore state_referenced_locally
	const isBig = code === 'L' || code === 'M';

	const meter = createMeter();
	let weeksExpanded = $state(false);
	let pickedClusterNos = $state<number[]>([]);
	let pickedNo = $state<number | null>(null);
	let open = $state(false);
	let checked = $state(false);
	let fail = $state('');
	let osReduced = $state(false);
	const rmParam = $derived(page.url.searchParams.get('rm') === '1');
	const reduced = $derived(osReduced || rmParam);
	const reducedText = $derived(
		reduced ? `開（${[osReduced && '系統設定', rmParam && '?rm=1'].filter(Boolean).join('、')}）` : '關'
	);
	const nowebgl = $derived(page.url.searchParams.get('nowebgl') === '1');

	function failed(reason: string) {
		fail = reason;
		open = false;
		meter.mode = `退回平面（${reason}）`;
	}

	// meter.start() 要比地圖元件掛上早
	meter.start();

	onMount(() => {
		const query = window.matchMedia('(prefers-reduced-motion: reduce)');
		const sync = () => (osReduced = query.matches);
		sync();
		query.addEventListener('change', sync);
		if (isGl && nowebgl) failed('?nowebgl=1');
		else if (isGl && !hasWebGL2()) failed('拿不到 WebGL 2');
		else if (isBig) meter.mode = isGl ? '尚未展開（WebGL 2 可用）' : '尚未展開';
		checked = true;
		return () => query.removeEventListener('change', sync);
	});

	async function expand() {
		meter.start();
		open = true;
		await tick();
	}

	async function runTen() {
		if (isBig && !open) {
			const drawn = meter.whenDrawn();
			await expand();
			await drawn;
		}
		const weeks = model.weeks;
		const from = model.selected === 'all' ? -1 : weeks.indexOf(model.selected);
		await meter.tenWeeks((i) => selectWeek(weeks[(from + 1 + i) % weeks.length]));
	}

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

	const picking: Picking = $derived({
		clusterNos: pickedClusterNos,
		no: pickedNo,
		detailNo: detailVenue?.no ?? null,
		pick: pickDot
	});
</script>

{#if model.venues.length > 0}
	<section aria-labelledby="h-venues-3d" data-venue-proto={code}>
		<div class="section-head">
			<h2 id="h-venues-3d">各週比賽場館</h2>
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
					{#if code === 'J'}
						<CssMap {model} {picking} {meter} {reduced} />
					{:else if code === 'K' && checked && !fail}
						<GlMap {model} {picking} {meter} {reduced} onfail={failed} />
					{:else}
						<FlatMap {model} {picking} />
						{#if isBig && checked && !fail}
							<button
								type="button"
								class="expand-btn open-3d"
								aria-expanded={open}
								onclick={() => (open ? (open = false) : expand())}
							>
								立體地圖
							</button>
						{/if}
					{/if}
				</div>
			</div>

			{#if open}
				<div class="big">
					{#if code === 'L'}
						<GlMap {model} {picking} {meter} {reduced} height={BIG_HEIGHT} onfail={failed} />
					{:else}
						<CssMap {model} {picking} {meter} {reduced} height={BIG_HEIGHT} />
					{/if}
					<button type="button" class="expand-btn" onclick={() => (open = false)}>收起</button>
				</div>
			{/if}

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
		<Readout
			{meter}
			reduced={reducedText}
			disabled={!!fail || model.weeks.length === 0}
			onrun={runTen}
		/>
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

	.open-3d {
		width: 100%;
		margin-block-start: var(--space-2);
		padding-inline: var(--space-1);
	}

	.big {
		display: grid;
		gap: var(--space-2);
		background: var(--surface-2);
		border-radius: var(--radius-md);
		padding: var(--space-2);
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
