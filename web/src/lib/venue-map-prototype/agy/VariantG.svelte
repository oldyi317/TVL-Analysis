<script lang="ts">
	import Icon from '#lib/components/Icon.svelte';
	import Outline from '../Outline.svelte';
	import type { SeasonVenue, VenueModel } from '../model.svelte.js';
	import { separatePoints, unmatchedForSelection, venueAriaLabel } from './helpers.js';
	import VenueSchedule from './VenueSchedule.svelte';
	import VenueTextList from './VenueTextList.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	type RegionKey = 'all' | 'north' | 'central' | 'south';
	const REGIONS: Record<
		RegionKey,
		{ label: string; vb: { x: number; y: number; w: number; h: number }; sep: number }
	> = {
		all: { label: '全台', vb: { x: 0, y: 0, w: 362, h: 669 }, sep: 0 },
		north: { label: '北部', vb: { x: 148, y: 4, w: 214, h: 160 }, sep: 18 },
		central: { label: '中部', vb: { x: 24, y: 130, w: 170, h: 250 }, sep: 18 },
		south: { label: '南部', vb: { x: 0, y: 340, w: 175, h: 240 }, sep: 18 }
	};

	let region = $state<RegionKey>('all');
	let weekDrawerOpen = $state(false);
	let pickedNo = $state<number | null>(null);

	const activeRegion = $derived(REGIONS[region]);
	const vb = $derived(activeRegion.vb);

	function inRegion(v: SeasonVenue, key: RegionKey): boolean {
		if (key === 'all') return true;
		const r = REGIONS[key].vb;
		return v.x >= r.x && v.x <= r.x + r.w && v.y >= r.y && v.y <= r.y + r.h;
	}

	function regionOfVenue(v: SeasonVenue): RegionKey {
		if (v.y < 164) return 'north';
		if (v.y < 380) return 'central';
		return 'south';
	}

	const visibleDots = $derived.by(() => {
		const inBox = model.venues.filter((v) => inRegion(v, region));
		if (activeRegion.sep <= 0) {
			return inBox.map((v) => ({ ...v, px: v.x, py: v.y, shifted: false }));
		}
		return separatePoints(inBox, activeRegion.sep, {
			minX: vb.x + 14,
			maxX: vb.x + vb.w - 14,
			minY: vb.y + 14,
			maxY: vb.y + vb.h - 14
		});
	});

	const focusVenues = $derived(model.venues.filter((v) => model.stateOf(v) === 'focus'));
	const activeVenue = $derived(
		model.venues.find((v) => v.no === pickedNo) ?? focusVenues[0] ?? model.venues[0] ?? null
	);
	const focusOutside = $derived(
		region !== 'all' && focusVenues.length > 0 && !focusVenues.some((v) => inRegion(v, region))
	);
	const missing = $derived(unmatchedForSelection(model));

	function selectWeek(value: number | 'all') {
		model.selected = value;
		pickedNo = null;
		weekDrawerOpen = false;
	}

	function pickVenue(v: SeasonVenue) {
		pickedNo = v.no;
	}

	function labelSide(
		d: (typeof visibleDots)[number],
		dots: typeof visibleDots
	): 'right' | 'left' | 'bottom' | 'top' | 'bottom-start' | 'top-start' {
		const fracX = (d.px - vb.x) / vb.w;
		const fracY = (d.py - vb.y) / vb.h;
		const nearBottom = fracY > 0.8;
		const hasRightNeighbor = dots.some(
			(o) =>
				o.no !== d.no &&
				o.px > d.px &&
				o.px - d.px < vb.w * 0.22 &&
				Math.abs(o.py - d.py) < vb.h * 0.08
		);
		if (fracX >= 0.68) return 'left';
		if (fracX < 0.34) {
			if (!hasRightNeighbor) return 'right';
			return nearBottom ? 'top-start' : 'bottom-start';
		}
		return nearBottom ? 'top' : 'bottom';
	}
</script>

{#if model.venues.length > 0}
	<section aria-labelledby="h-venues-g" data-venue-proto="G">
		<div class="section-head">
			<h2 id="h-venues-g">本季場館巡迴</h2>
			<button
				type="button"
				class="week-trigger chip"
				aria-expanded={weekDrawerOpen}
				onclick={() => (weekDrawerOpen = !weekDrawerOpen)}
			>
				<span>{model.selected === 'all' ? '整季' : model.weekLabel(model.selected)}</span>
				<Icon name="chevron-down" size={16} />
			</button>
		</div>

		<div class="card">
			{#if weekDrawerOpen}
				<div class="week-grid panel" role="group" aria-label="選擇比賽週">
					<button
						type="button"
						class="chip"
						aria-pressed={model.selected === 'all'}
						onclick={() => selectWeek('all')}
					>
						整季
					</button>
					{#each model.weeks as week (week)}
						<button
							type="button"
							class="chip"
							aria-pressed={model.selected === week}
							onclick={() => selectWeek(week)}
						>
							{model.weekLabel(week)}
						</button>
					{/each}
				</div>
			{/if}

			<div class="workspace">
				<div class="map-col">
					<div
						class="map-stage"
						style="aspect-ratio:{vb.w} / {vb.h}"
					>
						{#if region === 'all'}
							<Outline outline={model.outline} border={model.border} />
						{:else}
							<svg
								viewBox="{vb.x} {vb.y} {vb.w} {vb.h}"
								aria-hidden="true"
								class="zoom-svg b{model.border}"
							>
								<path class="land" d={model.outline.land} />
								<path class="borders" d={model.outline.borders} />
								{#each visibleDots as d (d.no)}
									{#if d.shifted}
										<line class="leader" x1={d.x} y1={d.y} x2={d.px} y2={d.py} />
									{/if}
								{/each}
							</svg>
						{/if}

						{#each visibleDots as d (d.no)}
							{@const st = model.stateOf(d)}
							{@const isPicked = activeVenue?.no === d.no}
							{@const showLabel = st === 'focus' || isPicked}
							{@const side = labelSide(d, visibleDots)}
							<button
								type="button"
								class="pin {st} side-{side}"
								class:picked={isPicked}
								style="left:{((d.px - vb.x) / vb.w) * 100}%;top:{((d.py - vb.y) / vb.h) * 100}%"
								aria-label={venueAriaLabel(d, model)}
								aria-pressed={isPicked}
								onclick={() => pickVenue(d)}
							>
								<span class="dot"></span>
								{#if showLabel}
									<span class="pin-label">{d.short}</span>
								{/if}
							</button>
						{/each}
					</div>
				</div>

				<div class="side-col">
					<div class="seg" role="group" aria-label="地圖區域縮放">
						{#each Object.entries(REGIONS) as [key, info] (key)}
							<button
								type="button"
								class="seg-btn"
								aria-pressed={region === key}
								onclick={() => (region = key as RegionKey)}
							>
								{info.label}
							</button>
						{/each}
					</div>

					{#if focusOutside && focusVenues[0]}
						{@const fv = focusVenues[0]}
						<button
							type="button"
							class="jump-note"
							onclick={() => (region = regionOfVenue(fv))}
						>
							本週在{fv.county}（{fv.short}），點此切過去看
						</button>
					{/if}

					{#if activeVenue}
						<div class="quick-summary panel">
							<p class="eyebrow">
								{#if model.stateOf(activeVenue) === 'focus'}
									所選週次場館
								{:else}
									點選場館
								{/if}
							</p>
							<h3>{activeVenue.name}</h3>
							<p class="meta">{activeVenue.county}・{activeVenue.weeks.length} 週 {activeVenue.matches.length} 場</p>
							<a class="map-link" href={activeVenue.mapUrl} target="_blank" rel="noopener">
								<Icon name="map-pin" size={16} />
								<span>在地圖 App 開啟</span>
							</a>
						</div>
					{/if}

					<div class="desktop-schedule">
						{#if activeVenue}
							<VenueSchedule venue={activeVenue} {model} {season} />
						{/if}
					</div>
				</div>
			</div>

			<div class="mobile-schedule">
				{#if activeVenue}
					<VenueSchedule venue={activeVenue} {model} {season} hideHeader={true} />
				{/if}
			</div>

			{#if missing.length > 0}
				<p class="unmatched-note">
					本週未定／未對應場館：{[...new Set(missing.map((m) => m.venue))].join('、')}
				</p>
			{/if}

			<VenueTextList {model} {season} />
		</div>
	</section>
{/if}

<style>
	.card {
		display: grid;
		gap: var(--space-3);
	}

	.week-trigger {
		gap: var(--space-1);
		background: var(--accent-tint);
		color: var(--accent);
		font-weight: 700;
	}

	.week-grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(5.5rem, 1fr));
		gap: var(--space-2);
		padding: var(--space-3);
	}

	.week-grid .chip {
		justify-content: center;
		font-size: var(--text-sm);
		padding-inline: var(--space-2);
	}

	.workspace {
		display: grid;
		grid-template-columns: minmax(0, 9.25rem) minmax(0, 1fr);
		gap: var(--space-3);
		align-items: start;
	}

	.map-col {
		min-width: 0;
	}

	.map-stage {
		position: relative;
		width: 100%;
		overflow: visible;
	}

	.zoom-svg {
		display: block;
		width: 100%;
		height: 100%;
		fill: none;
		stroke-linejoin: round;
	}

	.zoom-svg path {
		vector-effect: non-scaling-stroke;
	}

	.zoom-svg .land {
		fill: var(--surface-2);
		stroke: var(--text-muted);
		stroke-width: 1px;
	}

	.zoom-svg .borders {
		stroke: var(--line);
		stroke-width: 0.75px;
	}

	.zoom-svg.b2 .borders {
		stroke-width: 1.75px;
	}

	.zoom-svg.b3 .borders {
		stroke: var(--text-muted);
		stroke-dasharray: 3 3;
	}

	.zoom-svg .leader {
		stroke: var(--text-muted);
		stroke-width: 1px;
		stroke-dasharray: 2 2;
		vector-effect: non-scaling-stroke;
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
		width: 0.75rem;
		height: 0.75rem;
		border-radius: var(--radius-full);
		background: var(--accent);
		border: 2px solid var(--surface);
		box-sizing: content-box;
	}

	.pin.focus {
		z-index: 3;
	}

	.pin.focus .dot {
		width: 0.95rem;
		height: 0.95rem;
		box-shadow: 0 0 0 4px color-mix(in srgb, var(--accent) 32%, transparent);
	}

	.pin.dim {
		z-index: 0;
	}

	.pin.dim .dot {
		background: var(--surface);
		border-color: var(--text-muted);
	}

	.pin.picked {
		z-index: 4;
	}

	.pin.picked .dot {
		outline: 2px solid var(--text);
		outline-offset: 2px;
	}

	.pin-label {
		position: absolute;
		left: calc(50% + 0.65rem);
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
		right: calc(50% + 0.65rem);
	}

	.pin.side-bottom .pin-label,
	.pin.side-top .pin-label {
		left: 50%;
		transform: translateX(-50%);
	}

	.pin.side-bottom .pin-label,
	.pin.side-bottom-start .pin-label {
		top: calc(50% + 0.65rem);
	}

	.pin.side-top .pin-label,
	.pin.side-top-start .pin-label {
		top: auto;
		bottom: calc(50% + 0.65rem);
	}

	.pin.side-bottom-start .pin-label,
	.pin.side-top-start .pin-label {
		left: 0.25rem;
		transform: none;
	}

	.pin.dim .pin-label {
		color: var(--text-muted);
		font-weight: 600;
	}

	.side-col {
		display: grid;
		gap: var(--space-3);
		min-width: 0;
	}

	.seg {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: var(--space-1);
		padding: var(--space-1);
		background: var(--surface-2);
		border-radius: var(--radius-md);
	}

	.seg-btn {
		min-block-size: var(--tap);
		padding: 0 var(--space-2);
		border: 0;
		border-radius: var(--radius-sm);
		background: transparent;
		color: var(--text-muted);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		cursor: pointer;
	}

	.seg-btn[aria-pressed='true'] {
		background: var(--surface);
		color: var(--accent);
		box-shadow: var(--shadow-card);
		border: 1px solid var(--card-edge);
	}

	.jump-note {
		min-block-size: var(--tap);
		padding: var(--space-2) var(--space-3);
		border: 1px solid var(--accent);
		border-radius: var(--radius-md);
		background: var(--accent-tint);
		color: var(--accent);
		font: inherit;
		font-size: var(--text-sm);
		font-weight: 700;
		text-align: start;
		cursor: pointer;
	}

	.quick-summary {
		display: grid;
		gap: var(--space-1);
		padding: var(--space-3);
	}

	.eyebrow {
		margin: 0;
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.quick-summary h3 {
		margin: 0;
		font-size: var(--text-md);
		font-weight: 700;
	}

	.meta {
		margin: 0;
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.map-link {
		display: inline-flex;
		align-items: center;
		gap: var(--space-1);
		min-block-size: var(--tap);
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.map-link:hover {
		color: var(--accent-strong);
		text-decoration: underline;
	}

	.desktop-schedule {
		display: none;
	}

	.mobile-schedule {
		border-block-start: 1px solid var(--line);
		padding-block-start: var(--space-3);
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
		.workspace {
			grid-template-columns: 15rem minmax(0, 1fr);
			gap: var(--space-5);
		}

		.seg {
			grid-template-columns: repeat(4, minmax(0, 1fr));
			border-radius: var(--radius-full);
		}

		.seg-btn {
			border-radius: var(--radius-full);
		}

		.quick-summary {
			display: none;
		}

		.desktop-schedule {
			display: block;
		}

		.mobile-schedule {
			display: none;
		}
	}
</style>
