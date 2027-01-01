<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { afterNavigate, goto } from '$app/navigation';
	import { page } from '$app/state';
	import ChartFrame from '#lib/components/ChartFrame.svelte';
	import EmptyState from '#lib/components/EmptyState.svelte';
	import LeaderBoard from '#lib/components/LeaderBoard.svelte';
	import SeasonChampions from '#lib/components/SeasonChampions.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import {
		emptyText,
		filterBoard,
		filterVolumeRate,
		formatThroughDate,
		parsePositionParam,
		POSITION_FILTERS,
		VOLUME_RATE_TECHNIQUES,
		volumeRateNote,
		volumeRateOption,
		type PositionCode,
		type VolumeRateKey
	} from '#lib/leaders.js';
	import { GROUP_LABEL } from '#lib/site.js';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
	let kind = $state<'count' | 'rate'>('count');
	let position = $state<PositionCode | null>(null);
	const visibleBoards = $derived(
		data.boards.filter((board) => board.kind === kind).map((board) => filterBoard(board, position))
	);
	const segmentLabel = $derived(kind === 'count' ? '計數榜' : '比率榜');
	let technique = $state<VolumeRateKey>('attack_success_rate');
	const rawVolumeRate = $derived(data.volumeRates.find((v) => v.key === technique));
	const volumeRate = $derived(rawVolumeRate ? filterVolumeRate(rawVolumeRate, position) : undefined);
	const volumeBoard = $derived(data.boards.find((board) => board.key === technique));

	afterNavigate(() => {
		position = parsePositionParam(new URL(location.href).searchParams.get('pos'));
	});

	function select(next: 'count' | 'rate') {
		kind = next;
		current = data.boards.find((board) => board.kind === next)?.key;
	}

	function selectPosition(next: PositionCode | null) {
		position = next;
		const url = new URL(location.href);
		if (next === null) url.searchParams.delete('pos');
		else url.searchParams.set('pos', next);
		void goto(url, { state: page.state, shallow: true, replace: true });
	}

	onMount(() => {
		let active = true;
		const followHash = async () => {
			const board = data.boards.find((board) => window.location.hash === `#b-${board.key}`);
			if (!board) return;
			kind = board.kind;
			current = board.key;
			await tick();
			if (active) document.getElementById(`b-${board.key}`)?.scrollIntoView({ block: 'start' });
		};
		void followHash();
		window.addEventListener('hashchange', followHash);
		return () => {
			active = false;
			window.removeEventListener('hashchange', followHash);
		};
	});

	let current = $state<string>();
	let itemNav = $state<HTMLElement>();
	let sections = $state<HTMLElement[]>([]);
	$effect(() => {
		const key = current ?? visibleBoards[0]?.key;
		const el = key ? itemNav?.querySelector<HTMLElement>(`[href="#b-${key}"]`) : null;
		if (!itemNav || !el) return;
		const navRect = itemNav.getBoundingClientRect();
		const elRect = el.getBoundingClientRect();
		const left = elRect.left - navRect.left + itemNav.scrollLeft;
		const right = left + elRect.width;
		const pad = 16;
		if (left - pad < itemNav.scrollLeft) {
			itemNav.scrollLeft = Math.max(0, left - pad);
		} else if (right + pad > itemNav.scrollLeft + itemNav.clientWidth) {
			itemNav.scrollLeft = Math.ceil(right + pad - itemNav.clientWidth);
		}
	});
	function track() {
		// 分段更換卡片時，bind:this 會短暫清空舊節點，待新卡綁定後再追蹤。
		if (!sections[0]?.isConnected) return;
		if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 1) {
			current = visibleBoards.at(-1)?.key;
			return;
		}
		const threshold = parseFloat(getComputedStyle(sections[0]).scrollMarginBlockStart) + 1;
		// 同列多卡以第一張為預設；若讀者已點同列項目，保留該選擇。
		let rowTop = -Infinity;
		let active: number[] = [];
		sections.slice(0, visibleBoards.length).forEach((section, i) => {
			if (!section?.isConnected) return;
			const top = section.getBoundingClientRect().top;
			if (top > threshold) return;
			if (top > rowTop + 1) {
				rowTop = top;
				active = [i];
			} else if (Math.abs(top - rowTop) <= 1) active.push(i);
		});
		if (!active.some((i) => visibleBoards[i]?.key === current)) {
			current = visibleBoards[active[0] ?? 0]?.key;
		}
	}
	$effect(() => {
		let frame = 0;
		const onScroll = () => {
			if (frame) return;
			frame = requestAnimationFrame(() => {
				track();
				frame = 0;
			});
		};
		track();
		window.addEventListener('scroll', onScroll, { passive: true });
		window.addEventListener('resize', onScroll);
		return () => {
			window.removeEventListener('scroll', onScroll);
			window.removeEventListener('resize', onScroll);
			cancelAnimationFrame(frame);
		};
	});
</script>

<SiteHead title="{data.season.name} {GROUP_LABEL[data.group]} 排行榜｜VStat 企排" />

<h1>{data.season.name} {GROUP_LABEL[data.group]} 排行榜</h1>

{#if data.boards.length === 0}
	<EmptyState title="本季尚無單場數據" hint="單場數據匯入後就會出現" />
{:else}
	{#if data.summary?.through_date}
		<p class="scope">
			例行賽統計至 {formatThroughDate(data.summary.through_date)} · 共 {data.summary.games} 場 · 不含黃金決勝局
		</p>
	{/if}
	<SeasonChampions boards={data.boards} season={data.season.name} group={data.group} />
	<div class="segments" role="group" aria-label="榜單類型">
		<button type="button" aria-pressed={kind === 'count'} onclick={() => select('count')}>計數榜</button>
		<button type="button" aria-pressed={kind === 'rate'} onclick={() => select('rate')}>比率榜</button>
	</div>
	<div class="positions" role="group" aria-label="位置">
		{#each POSITION_FILTERS as pos (pos.code ?? 'all')}
			<button
				type="button"
				class="chip"
				aria-pressed={position === pos.code ? 'true' : 'false'}
				onclick={() => selectPosition(pos.code)}
			>
				{pos.label}
			</button>
		{/each}
	</div>
	<nav class="items" aria-label="{segmentLabel}項目" bind:this={itemNav}>
		{#each visibleBoards as board (board.key)}
			<a
				class="chip"
				href="#b-{board.key}"
				aria-current={(current ?? visibleBoards[0]?.key) === board.key ? 'location' : undefined}
				onclick={() => (current = board.key)}
			>
				{board.label}
			</a>
		{/each}
	</nav>
	<div class="boards">
		{#each visibleBoards as board, i (board.key)}
			<div class="board-anchor" class:wide={board.key === 'total_points'} bind:this={sections[i]}>
				<LeaderBoard {board} season={data.season.name} group={data.group} empty={emptyText(board, position)} />
			</div>
		{/each}
	</div>
	{#if volumeRate}
		<ChartFrame
			title="量率散點"
			heading="h2"
			label="量率散點：{volumeRate.technique}"
			games={data.summary?.games ?? 0}
			conclusion={null}
			option={volumeRateOption(volumeRate)}
			emptyTitle={emptyText(volumeBoard ?? { kind: 'rate', position: null }, position)}
			note={volumeRateNote(volumeRate, volumeBoard?.threshold ?? null, position)}
			height="22rem"
		>
			{#snippet controls()}
				<div class="techniques" role="group" aria-label="選擇量率散點技術">
					{#each VOLUME_RATE_TECHNIQUES as t (t.key)}
						<button
							type="button"
							class="chip"
							aria-pressed={technique === t.key ? 'true' : 'false'}
							onclick={() => (technique = t.key)}
						>
							{t.label}
						</button>
					{/each}
				</div>
			{/snippet}
			{#snippet table()}
				<table aria-label="量率散點：{volumeRate.technique}">
					<thead>
						<tr>
							<th scope="col">球員</th>
							<th scope="col">球隊</th>
							<th scope="col" class="num">{volumeRate.countLabel}</th>
							<th scope="col" class="num">{volumeRate.rateLabel}</th>
						</tr>
					</thead>
					<tbody>
						{#each volumeRate.points as p (p.player_id)}
							<tr>
								<th scope="row">{p.name}</th>
								<td><span class="team-dot" style="--team-chart:{p.color}" aria-hidden="true"></span>{p.team}</td>
								<td class="num">{p.count}</td>
								<td class="num">{p.rate}%</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/snippet}
		</ChartFrame>
	{/if}
{/if}

<style>
	h1 {
		margin-block: var(--space-2) var(--space-1);
	}

	.scope {
		margin: 0 0 var(--space-5);
		font-size: var(--text-sm);
		color: var(--text-muted);
	}

	.segments {
		display: flex;
		gap: var(--space-1);
		padding: var(--space-1);
		margin-block-end: var(--space-3);
		background: var(--surface-2);
		border-radius: var(--radius-full);
	}
	.segments button {
		flex: 1;
		min-block-size: var(--tap);
		border: 0;
		border-radius: var(--radius-full);
		background: transparent;
		color: var(--text-muted);
		font: inherit;
		font-weight: 700;
		cursor: pointer;
	}
	.segments button:hover {
		color: var(--text);
	}
	.segments button[aria-pressed='true'] {
		background: var(--surface);
		color: var(--accent);
		box-shadow: var(--shadow-card);
		outline: 1px solid var(--card-edge);
		outline-offset: -1px;
	}
	.segments button:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}

	.items {
		position: sticky;
		inset-block-start: var(--shell-top);
		z-index: 1;
		display: flex;
		gap: var(--space-1);
		margin-inline: calc(-1 * var(--space-4));
		padding: var(--space-2) var(--space-4);
		margin-block-end: var(--space-4);
		overflow-x: auto;
		scrollbar-width: thin;
		scrollbar-color: var(--line) transparent;
		background: var(--bg);
	}
	@media (hover: none) {
		.items {
			scrollbar-width: none;
		}
		.items::-webkit-scrollbar {
			display: none;
		}
	}
	.items a {
		flex: none;
	}
	.board-anchor {
		min-inline-size: 0;
		scroll-margin-block-start: calc(var(--shell-top) + var(--tap) + 2 * var(--space-2) + var(--space-4));
	}

	.boards {
		display: grid;
		gap: var(--space-5);
		align-items: start;
		margin-block-end: var(--space-6);
	}

	.positions,
	.techniques {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-1);
		margin-block-end: var(--space-2);
	}

	.team-dot {
		display: inline-block;
		inline-size: 10px;
		block-size: 10px;
		margin-inline-end: var(--space-1);
		border-radius: 50%;
		background: var(--team-chart);
		vertical-align: middle;
	}

	@media (min-width: 40rem) {
		.boards {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
		.wide {
			grid-column: span 2;
		}
	}

	@media (min-width: 64rem) {
		.items {
			margin-inline: 0;
			padding-inline: 0;
		}
	}

	/* 側欄佔掉 17rem，內容欄到 90rem 才放得下三張卡 */
	@media (min-width: 90rem) {
		.boards {
			grid-template-columns: repeat(3, minmax(0, 1fr));
		}
	}
</style>
