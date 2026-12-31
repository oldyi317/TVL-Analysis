<script lang="ts">
	import { detailLink } from '#lib/links.js';
	import Outline from './Outline.svelte';
	import VenueDot from './VenueDot.svelte';
	import { fit, shortDate, type VenueModel } from './model.svelte.js';

	let { model, season }: { model: VenueModel; season: string } = $props();

	const HEIGHT = 520;
	const MINI = 96;
	const GAP = 44;
	let width = $state(0);
	let openNo = $state<number | null>(null);
	let popW = $state(0);
	let popH = $state(0);

	const place = $derived(fit(model.outline, width, HEIGHT));
	const miniWidth = $derived(
		(MINI * model.outline.projection.width) / model.outline.projection.height
	);
	const miniPlace = $derived(fit(model.outline, miniWidth, MINI));

	// 太近的點互相推開，原位用細引線連回去
	const spread = $derived.by(() => {
		const points = model.venues.map((venue) => {
			const at = place(venue);
			return { venue, at, x: at.x, y: at.y };
		});
		for (let round = 0; round < 120; round++) {
			for (let i = 0; i < points.length; i++) {
				for (let j = i + 1; j < points.length; j++) {
					const a = points[i];
					const b = points[j];
					const dx = b.x - a.x || 0.1;
					const dy = b.y - a.y || 0.1;
					const d = Math.hypot(dx, dy);
					if (d >= GAP) continue;
					const push = (GAP - d) / 2 / d;
					a.x -= dx * push;
					a.y -= dy * push;
					b.x += dx * push;
					b.y += dy * push;
				}
			}
			for (const p of points) {
				p.x = Math.min(Math.max(p.x, 22), width - 22);
				p.y = Math.min(Math.max(p.y, 14), HEIGHT - 14);
			}
		}
		return points;
	});

	// 名稱依序試右、左、下、上，挑第一個不壓到別的點或名稱、也不超出框的位置
	const labels = $derived.by(() => {
		const boxes = spread.map((p) => ({ l: p.x - 10, r: p.x + 10, t: p.y - 10, b: p.y + 10 }));
		const sides = new Map<number, { side: 'left' | 'right' | 'top' | 'bottom'; text: string }>();
		for (const p of spread) {
			if (model.selected !== 'all' && model.stateOf(p.venue) !== 'focus') continue;
			const w = p.venue.short.length * 14 + 8;
			const around = (
				[
					['right', p.x + 12, p.y - 10],
					['left', p.x - 12 - w, p.y - 10],
					['bottom', p.x - w / 2, p.y + 10],
					['top', p.x - w / 2, p.y - 30]
				] as const
			).map(([side, l, t]) => ({ side, l, r: l + w, t, b: t + 20 }));
			const overlap = (c: (typeof around)[number]) =>
				boxes.reduce(
					(sum, o) =>
						sum + Math.max(0, Math.min(c.r, o.r) - Math.max(c.l, o.l)) * Math.max(0, Math.min(c.b, o.b) - Math.max(c.t, o.t)),
					(Math.max(0, -c.l) + Math.max(0, c.r - width)) * 1000
				);
			const best = around.reduce((a, b) => (overlap(b) < overlap(a) ? b : a));
			boxes.push(best);
			sides.set(p.venue.no, { side: best.side, text: p.venue.short });
		}
		return sides;
	});

	const open = $derived(spread.find((p) => p.venue.no === openNo));
	const popLeft = $derived(open ? Math.min(Math.max(open.x - popW / 2, 0), width - popW) : 0);
	const popTop = $derived(
		open ? (open.y + 18 + popH > HEIGHT ? Math.max(open.y - 18 - popH, 0) : open.y + 18) : 0
	);
	const openGames = $derived(
		open
			? open.venue.matches.filter((m) => model.selected === 'all' || m.week === model.selected)
			: []
	);

	const weekIndex = $derived(
		model.selected === 'all' ? -1 : model.weeks.indexOf(model.selected)
	);
	// 整季時按箭頭：從焦點週（沒有就第一週或最後一週）開始
	function step(delta: number) {
		openNo = null;
		if (weekIndex === -1) {
			model.selected = model.focusWeek ?? model.weeks[delta > 0 ? 0 : model.weeks.length - 1];
			return;
		}
		const next = model.weeks[weekIndex + delta];
		if (next !== undefined) model.selected = next;
	}

	const summary = $derived.by(() => {
		const week = model.focusWeek;
		if (week === null) return `本季在 ${model.venues.length} 個場館比賽`;
		const places = model.venues
			.filter((v) => v.weeks.includes(week))
			.map((v) => `${v.name}（${v.county}）`);
		const raw = model.unmatched.filter((m) => m.week === week).map((m) => m.venue);
		return `第 ${week} 週在${[...places, ...new Set(raw)].join('、')}`;
	});
	const rows = $derived(
		model.venues.filter((v) => model.selected === 'all' || v.weeks.includes(model.selected))
	);
</script>

{#if model.venues.length}
	<details class="card" data-venue-proto="C">
		<summary>
			<span class="mini" style="width:{miniWidth}px;height:{MINI}px">
				<Outline outline={model.outline} border={model.border} />
				{#each model.venues as v (v.no)}
					{@const p = miniPlace(v)}
					<i class:on={model.focusWeek !== null && v.weeks.includes(model.focusWeek)} style="left:{p.x}px;top:{p.y}px"></i>
				{/each}
			</span>
			<span class="text">
				<span class="sentence">{summary}</span>
				<span class="muted more">看場館地圖</span>
			</span>
		</summary>

		<div class="stepper" role="group" aria-label="比賽週">
			<button type="button" class="chip" aria-label="上一週" disabled={weekIndex === 0} onclick={() => step(-1)}>‹</button>
			<span aria-live="polite">{model.selected === 'all' ? '整季' : model.weekLabel(model.selected)}</span>
			<button type="button" class="chip" aria-label="下一週" disabled={weekIndex === model.weeks.length - 1} onclick={() => step(1)}>›</button>
			<button type="button" class="chip" aria-pressed={model.selected === 'all'} onclick={() => { model.selected = 'all'; openNo = null; }}>整季</button>
		</div>

		<div class="map" bind:clientWidth={width} style="height:{HEIGHT}px">
			<Outline outline={model.outline} border={model.border} />
			{#if width}
				<svg class="leaders" viewBox="0 0 {width} {HEIGHT}" aria-hidden="true">
					{#each spread as p (p.venue.no)}
						{#if Math.hypot(p.x - p.at.x, p.y - p.at.y) > 4}
							<line x1={p.at.x} y1={p.at.y} x2={p.x} y2={p.y} />
							<circle cx={p.at.x} cy={p.at.y} r="2" />
						{/if}
					{/each}
				</svg>
				{#each spread as p (p.venue.no)}
					{@const state = model.stateOf(p.venue)}
					<VenueDot
						x={p.x}
						y={p.y}
						{state}
						name={p.venue.name}
						label={labels.get(p.venue.no)?.text}
						side={labels.get(p.venue.no)?.side}
						active={openNo === p.venue.no}
						onclick={() => (openNo = openNo === p.venue.no ? null : p.venue.no)}
					/>
				{/each}
			{/if}
			{#if open}
				<div class="pop" style="left:{popLeft}px;top:{popTop}px" bind:offsetWidth={popW} bind:offsetHeight={popH}>
					<div class="pophead">
						<strong>{open.venue.name}</strong>
						<button type="button" aria-label="關閉" onclick={() => (openNo = null)}>×</button>
					</div>
					<p class="muted">{open.venue.county}</p>
					<ul>
						{#each openGames as m (m.game_id)}
							<li><a href={detailLink({ season, group: m.home.group }, 'matches', m.game_id)}>{shortDate(m.date)}　{m.home.short_name} 對 {m.away.short_name}</a></li>
						{/each}
						{#if !openGames.length}<li class="muted">這一週沒有在這裡比賽</li>{/if}
					</ul>
					<a href={open.venue.mapUrl} target="_blank" rel="noopener">在地圖 App 開啟</a>
				</div>
			{/if}
		</div>

		<table>
			<caption>{model.selected === 'all' ? '整季' : model.weekLabel(model.selected)}的場館</caption>
			<thead><tr><th scope="col">場館</th><th scope="col">縣市</th><th scope="col">週次</th></tr></thead>
			<tbody>
				{#each rows as v (v.no)}
					<tr>
						<th scope="row"><a href={v.mapUrl} target="_blank" rel="noopener" aria-label="{v.name}，在地圖 App 開啟">{v.name}</a></th>
						<td>{v.county}</td>
						<td>{v.weeks.join('、')}</td>
					</tr>
				{/each}
				{#each model.unmatched.filter((m) => model.selected === 'all' || m.week === model.selected) as m (m.game_id)}
					<tr><th scope="row">{m.venue}</th><td></td><td>{m.week}</td></tr>
				{/each}
			</tbody>
		</table>
	</details>
{/if}

<style>
	details {
		padding: var(--space-3);
	}

	summary {
		display: flex;
		align-items: center;
		gap: var(--space-3);
		cursor: pointer;
		list-style: none;
	}

	summary::-webkit-details-marker {
		display: none;
	}

	.mini,
	.map {
		position: relative;
		display: block;
	}

	.mini {
		flex: none;
	}

	i {
		position: absolute;
		width: 5px;
		height: 5px;
		margin: -2.5px;
		border-radius: var(--radius-full);
		background: var(--text-muted);
	}

	i.on {
		width: 10px;
		height: 10px;
		margin: -5px;
		background: var(--accent);
	}

	.text {
		display: grid;
		gap: var(--space-1);
	}

	.sentence {
		font-weight: 700;
	}

	.more {
		color: var(--accent);
	}

	.muted {
		color: var(--text-muted);
		font-size: var(--text-sm);
	}

	.more.muted {
		color: var(--accent);
	}

	.stepper {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: var(--space-2);
		margin-block: var(--space-3);
		font-weight: 700;
	}

	.stepper span {
		min-width: 6rem;
		text-align: center;
	}

	.stepper .chip {
		min-width: var(--tap);
		justify-content: center;
	}

	.leaders {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		stroke: var(--text);
		stroke-width: 1;
		fill: var(--text);
		pointer-events: none;
	}

	.pop {
		position: absolute;
		z-index: 5;
		width: min(15rem, 100%);
		max-height: 18rem;
		overflow-y: auto;
		padding: var(--space-2) var(--space-3);
		background: var(--surface);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
		box-shadow: var(--shadow-pop);
	}

	.pophead {
		display: flex;
		align-items: start;
		justify-content: space-between;
	}

	.pophead button {
		flex: none;
		width: var(--tap);
		height: var(--tap);
		border: 0;
		background: none;
		color: var(--text);
		font-size: var(--text-xl);
		cursor: pointer;
	}

	p,
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.pop a {
		display: flex;
		align-items: center;
		min-height: var(--tap);
	}

	table {
		width: 100%;
		margin-block-start: var(--space-3);
		border-collapse: collapse;
		font-size: var(--text-sm);
	}

	caption {
		text-align: start;
		font-weight: 700;
	}

	th,
	td {
		padding: var(--space-2) var(--space-1);
		border-block-end: 1px solid var(--line);
		text-align: start;
		vertical-align: top;
	}

	th a {
		display: block;
		min-height: var(--tap);
	}
</style>
