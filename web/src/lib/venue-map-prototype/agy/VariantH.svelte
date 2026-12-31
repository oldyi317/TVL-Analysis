<script lang="ts">
	import Icon from '#lib/components/Icon.svelte';
	import type { SeasonVenue, VenueModel } from '../model.svelte.js';
	import { separatePoints, unmatchedForSelection, venueAriaLabel } from './helpers.js';
	import VenueSchedule from './VenueSchedule.svelte';
	import VenueTextList from './VenueTextList.svelte';

	let { model, season }: { model: VenueModel; season: string } = $props();

	const VB_W = 495;
	const VB_H = 669;

	type InsetSpec = {
		id: string;
		title: string;
		src: { x: number; y: number; w: number; h: number };
		dest: { x: number; y: number; w: number; h: number };
		anchorFrom: [number, number];
		anchorTo: [number, number];
	};

	const INSET_NORTH: InsetSpec = {
		id: 'north',
		title: '北北桃放大',
		src: { x: 212, y: 26, w: 78, h: 60 },
		dest: { x: 342, y: 175, w: 146, h: 112 },
		anchorFrom: [290, 86],
		anchorTo: [342, 175]
	};

	const INSET_CENTRAL: InsetSpec = {
		id: 'central',
		title: '中彰雲放大',
		src: { x: 42, y: 210, w: 116, h: 140 },
		dest: { x: 310, y: 365, w: 178, h: 215 },
		anchorFrom: [158, 350],
		anchorTo: [310, 365]
	};

	function inBox(v: SeasonVenue, box: InsetSpec['src']): boolean {
		return v.x >= box.x && v.x <= box.x + box.w && v.y >= box.y && v.y <= box.y + box.h;
	}

	function projectInset(v: SeasonVenue, spec: InsetSpec) {
		const s = Math.min(spec.dest.w / spec.src.w, spec.dest.h / spec.src.h);
		const ox = spec.dest.x + (spec.dest.w - spec.src.w * s) / 2;
		const oy = spec.dest.y + (spec.dest.h - spec.src.h * s) / 2;
		return {
			...v,
			x: ox + (v.x - spec.src.x) * s,
			y: oy + (v.y - spec.src.y) * s,
			scale: s,
			ox,
			oy
		};
	}

	const northRaw = $derived(model.venues.filter((v) => inBox(v, INSET_NORTH.src)));
	const centralRaw = $derived(model.venues.filter((v) => inBox(v, INSET_CENTRAL.src)));
	const mainRaw = $derived(
		model.venues.filter((v) => !inBox(v, INSET_NORTH.src) && !inBox(v, INSET_CENTRAL.src))
	);

	const northDots = $derived(
		separatePoints(
			northRaw.map((v) => projectInset(v, INSET_NORTH)),
			24,
			{
				minX: INSET_NORTH.dest.x + 14,
				maxX: INSET_NORTH.dest.x + INSET_NORTH.dest.w - 14,
				minY: INSET_NORTH.dest.y + 24,
				maxY: INSET_NORTH.dest.y + INSET_NORTH.dest.h - 14
			}
		)
	);

	const centralDots = $derived(
		separatePoints(
			centralRaw.map((v) => projectInset(v, INSET_CENTRAL)),
			24,
			{
				minX: INSET_CENTRAL.dest.x + 14,
				maxX: INSET_CENTRAL.dest.x + INSET_CENTRAL.dest.w - 14,
				minY: INSET_CENTRAL.dest.y + 24,
				maxY: INSET_CENTRAL.dest.y + INSET_CENTRAL.dest.h - 14
			}
		)
	);

	const mainDots = $derived(
		mainRaw.map((v) => ({ ...v, px: v.x, py: v.y, shifted: false }))
	);

	const allDots = $derived([...mainDots, ...northDots, ...centralDots]);

	// 週次依該週首場比賽月份分群
	const monthGroups = $derived.by(() => {
		const groups: { key: string; label: string; weeks: number[] }[] = [];
		for (const week of model.weeks) {
			const first = model.matches.find((m) => m.week === week);
			const key = first ? first.date.slice(0, 7) : 'other';
			const label = first ? `${Number(first.date.split('-')[1])} 月` : '其他';
			const last = groups.at(-1);
			if (last && last.key === key) last.weeks.push(week);
			else groups.push({ key, label, weeks: [week] });
		}
		return groups;
	});

	let sheetVenueNo = $state<number | null>(null);
	let dialogEl = $state<HTMLDialogElement>();
	let returnFocusEl: HTMLElement | null = null;

	const sheetVenue = $derived(model.venues.find((v) => v.no === sheetVenueNo) ?? null);
	const missing = $derived(unmatchedForSelection(model));

	function openSheet(venueNo: number, trigger?: EventTarget | null) {
		returnFocusEl = trigger instanceof HTMLElement ? trigger : null;
		sheetVenueNo = venueNo;
		if (dialogEl && !dialogEl.open) {
			dialogEl.showModal();
		}
	}

	function closeSheet() {
		if (dialogEl?.open) dialogEl.close();
		sheetVenueNo = null;
		returnFocusEl?.focus();
		returnFocusEl = null;
	}

	function insetTransform(spec: InsetSpec): string {
		const s = Math.min(spec.dest.w / spec.src.w, spec.dest.h / spec.src.h);
		const ox = spec.dest.x + (spec.dest.w - spec.src.w * s) / 2;
		const oy = spec.dest.y + (spec.dest.h - spec.src.h * s) / 2;
		return `translate(${ox}, ${oy}) scale(${s}) translate(${-spec.src.x}, ${-spec.src.y})`;
	}

	function labelSide(
		d: (typeof allDots)[number],
		dots: typeof allDots
	): 'right' | 'left' | 'bottom' | 'bottom-start' {
		const fracX = d.px / VB_W;
		const hasRightNeighbor = dots.some(
			(o) =>
				o.no !== d.no &&
				o.px > d.px &&
				o.px - d.px < 65 &&
				Math.abs(o.py - d.py) < 22
		);
		if (fracX >= 0.62) return 'left';
		if (fracX < 0.34) return hasRightNeighbor ? 'bottom-start' : 'right';
		return hasRightNeighbor ? 'bottom' : 'right';
	}
</script>

{#if model.venues.length > 0}
	<section aria-labelledby="h-venues-h" data-venue-proto="H">
		<div class="section-head">
			<h2 id="h-venues-h">本季場館分佈</h2>
			<span class="hint">點圓點開啟場館抽屜</span>
		</div>

		<div class="card">
			<div class="month-bar" role="group" aria-label="比賽週（依月份分群）">
				<button
					type="button"
					class="chip all-btn"
					aria-pressed={model.selected === 'all'}
					onclick={() => (model.selected = 'all')}
				>
					整季
				</button>
				{#each monthGroups as mg (mg.key)}
					<div class="month-group">
						<span class="month-tag">{mg.label}</span>
						{#each mg.weeks as week (week)}
							<button
								type="button"
								class="chip wk-btn"
								aria-pressed={model.selected === week}
								onclick={() => (model.selected = week)}
							>
								{model.weekLabel(week)}
							</button>
						{/each}
					</div>
				{/each}
			</div>

			<div class="layout">
				<div class="map-wrap">
					<div class="map-stage" style="aspect-ratio:{VB_W} / {VB_H}">
						<svg
							viewBox="0 0 {VB_W} {VB_H}"
							aria-hidden="true"
							class="canvas b{model.border}"
						>
							<defs>
								<clipPath id="clip-h-north">
									<rect
										x={INSET_NORTH.dest.x}
										y={INSET_NORTH.dest.y}
										width={INSET_NORTH.dest.w}
										height={INSET_NORTH.dest.h}
										rx="10"
									/>
								</clipPath>
								<clipPath id="clip-h-central">
									<rect
										x={INSET_CENTRAL.dest.x}
										y={INSET_CENTRAL.dest.y}
										width={INSET_CENTRAL.dest.w}
										height={INSET_CENTRAL.dest.h}
										rx="10"
									/>
								</clipPath>
							</defs>

							<!-- 本島主圖 -->
							<path class="land" d={model.outline.land} />
							<path class="borders" d={model.outline.borders} />

							<!-- 北北桃放大子圖 -->
							{#if northRaw.length > 0}
								<rect
									class="src-frame"
									x={INSET_NORTH.src.x}
									y={INSET_NORTH.src.y}
									width={INSET_NORTH.src.w}
									height={INSET_NORTH.src.h}
									rx="4"
								/>
								<line
									class="connector"
									x1={INSET_NORTH.anchorFrom[0]}
									y1={INSET_NORTH.anchorFrom[1]}
									x2={INSET_NORTH.anchorTo[0]}
									y2={INSET_NORTH.anchorTo[1]}
								/>
								<rect
									class="inset-bg"
									x={INSET_NORTH.dest.x}
									y={INSET_NORTH.dest.y}
									width={INSET_NORTH.dest.w}
									height={INSET_NORTH.dest.h}
									rx="10"
								/>
								<g clip-path="url(#clip-h-north)">
									<g transform={insetTransform(INSET_NORTH)}>
										<path class="land" d={model.outline.land} />
										<path class="borders" d={model.outline.borders} />
									</g>
								</g>
								<rect
									class="inset-border"
									x={INSET_NORTH.dest.x}
									y={INSET_NORTH.dest.y}
									width={INSET_NORTH.dest.w}
									height={INSET_NORTH.dest.h}
									rx="10"
								/>
								<text
									class="inset-title"
									x={INSET_NORTH.dest.x + 8}
									y={INSET_NORTH.dest.y + 16}
								>
									{INSET_NORTH.title}
								</text>
							{/if}

							<!-- 中彰雲放大子圖 -->
							{#if centralRaw.length > 0}
								<rect
									class="src-frame"
									x={INSET_CENTRAL.src.x}
									y={INSET_CENTRAL.src.y}
									width={INSET_CENTRAL.src.w}
									height={INSET_CENTRAL.src.h}
									rx="4"
								/>
								<line
									class="connector"
									x1={INSET_CENTRAL.anchorFrom[0]}
									y1={INSET_CENTRAL.anchorFrom[1]}
									x2={INSET_CENTRAL.anchorTo[0]}
									y2={INSET_CENTRAL.anchorTo[1]}
								/>
								<rect
									class="inset-bg"
									x={INSET_CENTRAL.dest.x}
									y={INSET_CENTRAL.dest.y}
									width={INSET_CENTRAL.dest.w}
									height={INSET_CENTRAL.dest.h}
									rx="10"
								/>
								<g clip-path="url(#clip-h-central)">
									<g transform={insetTransform(INSET_CENTRAL)}>
										<path class="land" d={model.outline.land} />
										<path class="borders" d={model.outline.borders} />
									</g>
								</g>
								<rect
									class="inset-border"
									x={INSET_CENTRAL.dest.x}
									y={INSET_CENTRAL.dest.y}
									width={INSET_CENTRAL.dest.w}
									height={INSET_CENTRAL.dest.h}
									rx="10"
								/>
								<text
									class="inset-title"
									x={INSET_CENTRAL.dest.x + 8}
									y={INSET_CENTRAL.dest.y + 16}
								>
									{INSET_CENTRAL.title}
								</text>
							{/if}

							<!-- 微調偏移指示線 -->
							{#each [...northDots, ...centralDots] as d (d.no)}
								{#if d.shifted}
									<line class="pin-leader" x1={d.x} y1={d.y} x2={d.px} y2={d.py} />
								{/if}
							{/each}
						</svg>

						{#each allDots as d (d.no)}
							{@const st = model.stateOf(d)}
							{@const isPicked = sheetVenueNo === d.no}
							{@const showLabel = st === 'focus' || isPicked}
							{@const side = labelSide(d, allDots)}
							<button
								type="button"
								class="pin {st} side-{side}"
								class:picked={isPicked}
								style="left:{(d.px / VB_W) * 100}%;top:{(d.py / VB_H) * 100}%"
								aria-label={venueAriaLabel(d, model)}
								aria-haspopup="dialog"
								onclick={(e) => openSheet(d.no, e.currentTarget)}
							>
								<span class="dot"></span>
								{#if showLabel}
									<span class="pin-label">{d.short}</span>
								{/if}
							</button>
						{/each}
					</div>
				</div>

				<div class="desktop-index">
					<h3>場館索引（點選看賽事）</h3>
					<ul class="index-list">
						{#each model.venues as v (v.no)}
							{@const st = model.stateOf(v)}
							<li>
								<button
									type="button"
									class="index-row {st}"
									aria-haspopup="dialog"
									onclick={(e) => openSheet(v.no, e.currentTarget)}
								>
									<span class="row-main">
										<strong>{v.name}</strong>
										<span class="row-meta">{v.county}・{v.weeks.length} 週 {v.matches.length} 場</span>
									</span>
									{#if st === 'focus'}<span class="tag tag-pending">焦點</span>{/if}
								</button>
							</li>
						{/each}
					</ul>
				</div>
			</div>

			{#if missing.length > 0}
				<p class="unmatched-note">
					本週未定／未對應場館：{[...new Set(missing.map((m) => m.venue))].join('、')}
				</p>
			{/if}

			<VenueTextList {model} {season} />
		</div>

		<dialog
			bind:this={dialogEl}
			class="sheet-dialog"
			aria-label={sheetVenue ? sheetVenue.name : '場館詳情'}
			onclick={(e) => {
				if (e.target === dialogEl) closeSheet();
			}}
			oncancel={(e) => {
				e.preventDefault();
				closeSheet();
			}}
		>
			{#if sheetVenue}
				<div class="sheet-card">
					<div class="sheet-bar">
						<span class="sheet-eyebrow">場館賽事</span>
						<button
							type="button"
							class="close-btn"
							aria-label="關閉場館詳情"
							onclick={closeSheet}
						>
							<Icon name="close" size={20} />
						</button>
					</div>
					<VenueSchedule venue={sheetVenue} {model} {season} />
				</div>
			{/if}
		</dialog>
	</section>
{/if}

<style>
	.hint {
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 600;
	}

	.card {
		display: grid;
		gap: var(--space-4);
	}

	.month-bar {
		display: flex;
		flex-wrap: nowrap;
		align-items: center;
		gap: var(--space-2);
		overflow-x: auto;
		padding-block: 2px;
	}

	.all-btn {
		flex: none;
		min-inline-size: var(--tap);
		justify-content: center;
	}

	.month-group {
		flex: none;
		display: inline-flex;
		align-items: center;
		gap: var(--space-1);
		padding: 2px var(--space-2);
		background: var(--surface-2);
		border-radius: var(--radius-full);
	}

	.month-tag {
		color: var(--text-muted);
		font-size: var(--text-sm);
		font-weight: 700;
		padding-inline: var(--space-1);
		white-space: nowrap;
	}

	.wk-btn {
		min-block-size: var(--tap);
		min-inline-size: var(--tap);
		justify-content: center;
		font-size: var(--text-sm);
	}

	.layout {
		display: grid;
		gap: var(--space-4);
	}

	.map-wrap {
		min-width: 0;
		max-inline-size: 32rem;
		inline-size: 100%;
		margin-inline: auto;
	}

	.map-stage {
		position: relative;
		width: 100%;
	}

	.canvas {
		display: block;
		width: 100%;
		height: 100%;
		fill: none;
		stroke-linejoin: round;
	}

	.canvas path,
	.canvas rect,
	.canvas line {
		vector-effect: non-scaling-stroke;
	}

	.land {
		fill: var(--surface-2);
		stroke: var(--text-muted);
		stroke-width: 1px;
	}

	.borders {
		stroke: var(--line);
		stroke-width: 0.75px;
	}

	.b2 .borders {
		stroke-width: 1.75px;
	}

	.b3 .borders {
		stroke: var(--text-muted);
		stroke-dasharray: 3 3;
	}

	.src-frame {
		stroke: var(--accent);
		stroke-width: 1.25px;
		stroke-dasharray: 4 3;
		fill: color-mix(in srgb, var(--accent) 8%, transparent);
	}

	.connector {
		stroke: var(--accent);
		stroke-width: 1px;
		stroke-dasharray: 3 3;
	}

	.inset-bg {
		fill: var(--surface);
	}

	.inset-border {
		stroke: var(--line);
		stroke-width: 1.25px;
	}

	.inset-title {
		fill: var(--text);
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 3px;
		font-size: 13px;
		font-weight: 700;
		font-family: var(--font);
	}

	.pin-leader {
		stroke: var(--text-muted);
		stroke-width: 1px;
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
		width: 1rem;
		height: 1rem;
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

	.pin.side-bottom .pin-label {
		left: 50%;
		top: calc(50% + 0.65rem);
		transform: translateX(-50%);
	}

	.pin.side-bottom-start .pin-label {
		left: 0.25rem;
		top: calc(50% + 0.65rem);
		transform: none;
	}

	.desktop-index {
		display: none;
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

	/* 原生底部抽屜 */
	.sheet-dialog {
		margin: 0;
		padding: 0;
		border: 0;
		width: 100%;
		max-width: 100%;
		height: 100%;
		max-height: 100%;
		background: var(--scrim);
		color: var(--text);
		display: none;
	}

	.sheet-dialog[open] {
		display: flex;
		align-items: flex-end;
		justify-content: center;
	}

	.sheet-dialog::backdrop {
		background: transparent;
	}

	.sheet-card {
		width: 100%;
		max-width: 36rem;
		max-height: 82dvh;
		overflow-y: auto;
		background: var(--surface);
		border-radius: var(--radius-lg) var(--radius-lg) 0 0;
		border-top: 1px solid var(--card-edge);
		box-shadow: var(--shadow-pop);
		padding: var(--space-3) var(--space-4) calc(var(--space-5) + var(--safe-bottom));
		display: grid;
		gap: var(--space-3);
	}

	.sheet-bar {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}

	.sheet-eyebrow {
		color: var(--accent);
		font-size: var(--text-sm);
		font-weight: 700;
	}

	.close-btn {
		display: grid;
		place-items: center;
		width: var(--tap);
		height: var(--tap);
		border: 0;
		border-radius: var(--radius-full);
		background: transparent;
		color: var(--text-muted);
		cursor: pointer;
	}

	.close-btn:hover {
		background: var(--surface-2);
		color: var(--text);
	}

	@media (min-width: 48rem) {
		.sheet-dialog[open] {
			align-items: center;
			padding: var(--space-4);
		}

		.sheet-card {
			border-radius: var(--radius-lg);
			border: 1px solid var(--card-edge);
			padding: var(--space-4) var(--space-5);
		}
	}

	@media (min-width: 64rem) {
		.layout {
			grid-template-columns: minmax(0, 29rem) minmax(0, 1fr);
			gap: var(--space-6);
			align-items: start;
		}

		.month-bar {
			flex-wrap: wrap;
		}

		.desktop-index {
			display: grid;
			gap: var(--space-2);
		}

		.desktop-index h3 {
			margin: 0;
			font-size: var(--text-md);
			color: var(--text-muted);
		}

		.index-list {
			margin: 0;
			padding: 0;
			list-style: none;
			display: grid;
			gap: var(--space-1);
		}

		.index-row {
			width: 100%;
			min-block-size: var(--tap);
			padding: var(--space-2) var(--space-3);
			border: 1px solid var(--line);
			border-radius: var(--radius-md);
			background: var(--surface);
			color: var(--text);
			font: inherit;
			display: flex;
			align-items: center;
			justify-content: space-between;
			gap: var(--space-2);
			text-align: start;
			cursor: pointer;
		}

		.index-row:hover {
			background: var(--accent-tint);
		}

		.index-row.focus {
			border-color: var(--accent);
			background: var(--accent-tint);
		}

		.index-row.dim strong {
			color: var(--text-muted);
			font-weight: 600;
		}

		.row-main {
			display: grid;
		}

		.row-meta {
			color: var(--text-muted);
			font-size: var(--text-sm);
		}
	}
</style>
